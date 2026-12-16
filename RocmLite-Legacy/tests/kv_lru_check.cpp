// The paged-KV directory, executed. No device, no kernel, no HIP: `kv_lru.hpp` is a policy and
// a policy can be checked by counting.
//
// The reference below is written from the definition in the header -- "evict the least recently
// used key; break a tie by the lowest slot index; take a free slot at the lowest index" -- as an
// ordered list of (key, slot) from least to most recently used, i.e. the representation a
// `seed_lru` argument would use. The directory's own representation is a hash map plus a tick
// per slot. Two different representations agreeing on every access of a long random sequence is
// the property worth having; agreeing with itself is not.
//
//   g++ -std=c++17 -O2 -I compat/rocmlite tests/kv_lru_check.cpp -o /tmp/kv_lru_check
//   ROCMLITE_CHECK_NAMES=1 /tmp/kv_lru_check

#include "kv_lru.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using namespace rocmlite;

int        failures  = 0;
int        checks    = 0;
const bool wantNames = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

void check(const char* name, bool ok, double detail = 0.0)
{
    ++checks;
    if(wantNames)
        std::printf("CHECK %s\n", name);
    if(!ok)
    {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", name, detail);
    }
}

// ------------------------------------------------------------------ the reference directory

/// A list from least to most recently used. Deliberately the simplest possible formulation:
/// a hit moves the key to the back, a miss appends it (evicting the front when full), and a free
/// slot is the lowest index not occupied.
struct RefDir
{
    int                             slots = 0;
    std::vector<int>                lru;   // least -> most
    std::vector<int>                slot_key;
    int                             evictions = 0;

    explicit RefDir(int s) : slots(s), slot_key(static_cast<std::size_t>(s), -1) {}

    int lowest_free() const
    {
        for(int s = 0; s < slots; ++s)
            if(slot_key[static_cast<std::size_t>(s)] < 0)
                return s;
        return -1;
    }

    int slot_of(int key) const
    {
        for(int s = 0; s < slots; ++s)
            if(slot_key[static_cast<std::size_t>(s)] == key)
                return s;
        return -1;
    }

    KvAccess access(int key)
    {
        const int have = slot_of(key);
        if(have >= 0)
        {
            for(std::size_t i = 0; i < lru.size(); ++i)
                if(lru[i] == key)
                {
                    lru.erase(lru.begin() + static_cast<long>(i));
                    break;
                }
            lru.push_back(key);
            return KvAccess{have, true, -1};
        }

        const int free_slot = lowest_free();
        if(free_slot >= 0)
        {
            slot_key[static_cast<std::size_t>(free_slot)] = key;
            lru.push_back(key);
            return KvAccess{free_slot, false, -1};
        }
        if(slots == 0)
            return KvAccess{-1, false, -1};

        const int victim_key  = lru.front();
        lru.erase(lru.begin());
        const int victim_slot = slot_of(victim_key);
        slot_key[static_cast<std::size_t>(victim_slot)] = key;
        lru.push_back(key);
        ++evictions;
        return KvAccess{victim_slot, false, victim_key};
    }
};

// ----------------------------------------------------------------------------- 1. the arithmetic

void arithmetic()
{
    KvPageGeometry g;                              // 32 layers, 8 KV heads, 128 dims, fp16
    check("one token of K and V, every layer, is 128 KiB at fp16",
          kvTokenBytes(g) == 131072, static_cast<double>(kvTokenBytes(g)));
    check("a 16-token page is 2 MiB", kvPageBytes(g) == 2097152, static_cast<double>(kvPageBytes(g)));

    KvPageGeometry i8 = g;
    i8.bytes_per_elem  = 1;
    check("int8 halves the same page", kvPageBytes(i8) * 2 == kvPageBytes(g));

    check("8k of context is 1 GiB", kvTokenBytes(g) * 8192 == 1073741824LL,
          static_cast<double>(kvTokenBytes(g) * 8192));
    check("32k of context is 4 GiB", kvTokenBytes(g) * 32768 == 4294967296LL,
          static_cast<double>(kvTokenBytes(g) * 32768));

    // MHA is the same formula with kv_heads == heads: 32 heads of 128 dims.
    KvPageGeometry mha = g;
    mha.kv_heads       = 32;
    check("MHA at 32 heads is four times GQA at 8", kvTokenBytes(mha) == 4 * kvTokenBytes(g));

    // Rounding up: a context that is not a whole number of pages still occupies the last one.
    check("513 tokens at 16 per page is 33 pages", kvPagesForTokens(g, 513) == 33,
          static_cast<double>(kvPagesForTokens(g, 513)));
    check("512 tokens at 16 per page is exactly 32 pages", kvPagesForTokens(g, 512) == 32);
    check("zero tokens needs no pages", kvPagesForTokens(g, 0) == 0);

    // Slots from a budget, including the two answers that are easy to get wrong.
    check("a 1 GiB budget at 2 MiB per page is 512 slots", kvSlotsForBudget(g, 1LL << 30) == 512,
          static_cast<double>(kvSlotsForBudget(g, 1LL << 30)));
    check("a budget smaller than one page is zero slots, not one",
          kvSlotsForBudget(g, kvPageBytes(g) - 1) == 0);
    check("a budget of exactly one page is one slot", kvSlotsForBudget(g, kvPageBytes(g)) == 1);
    check("a budget of zero is zero slots", kvSlotsForBudget(g, 0) == 0);
}

// -------------------------------------------------------------------------- 2. the first accesses

void first_accesses()
{
    KvDirectory dir(4);
    check("an empty directory is empty", dir.resident() == 0 && dir.evictions() == 0);

    const KvAccess a = dir.access(7);
    check("the first access is a miss", !a.hit);
    check("the first access takes slot 0", a.slot == 0, a.slot);
    check("nothing is evicted by a first access", a.evicted_key == -1);
    check("the key is resident at slot 0", dir.has(7) && dir.slot_of(7) == 0);

    const KvAccess b = dir.access(7);
    check("the second access to the same key hits", b.hit && b.slot == 0);
    check("a hit evicts nothing", b.evicted_key == -1);
    check("one hit and one miss were counted", dir.hits() == 1 && dir.misses() == 1);

    dir.access(8);
    dir.access(9);
    dir.access(10);
    check("four keys fill four slots", dir.resident() == 4 && dir.evictions() == 0);
    check("no slot is left free", dir.key_in(0) == 7 && dir.key_in(3) == 10);

    // 7 is the least recently used: 7, then 8, 9, 10.
    const KvAccess evict = dir.access(11);
    check("a fifth key evicts the least recently used one", evict.evicted_key == 7, evict.evicted_key);
    check("it is not a hit", !evict.hit);
    check("it reuses the evicted key's slot", evict.slot == 0, evict.slot);
    check("the evicted key is gone", !dir.has(7));
    check("the new key is resident", dir.has(11) && dir.slot_of(11) == 0);
    check("the count agrees", dir.resident() == 4 && dir.evictions() == 1);

    // Recency, not age: touching 8 makes 9 the victim even though 9 arrived after 8.
    dir.access(8);
    const KvAccess evict2 = dir.access(12);
    check("a hit changes who is evicted next", evict2.evicted_key == 9, evict2.evicted_key);

    // Out-of-range keys are refused rather than stored under a negative slot.
    const KvAccess bad = dir.access(-3);
    check("a negative key is refused", bad.slot == -1 && !bad.hit);
    check("and changes nothing", dir.resident() == 4 && dir.misses() == 6, dir.misses());
}

// ---------------------------------------------------------------- 3. has() must not pin a page

void queries_do_not_touch_recency()
{
    KvDirectory dir(3);
    dir.access(1);
    dir.access(2);
    dir.access(3);  // 1 is now the victim if nothing else is touched

    check("has() answers without changing recency", dir.has(1) && dir.has(2) && !dir.has(4));
    check("asking twice is still a query", dir.has(1) && dir.has(1));
    check("slot_of() is a query too", dir.slot_of(1) == 0);
    check("key_in() is a query too", dir.key_in(0) == 1);

    const KvAccess e = dir.access(4);
    check("a probe left 1 as the victim, so it is evicted", e.evicted_key == 1, e.evicted_key);

    // The failure this guards against: if `has` updated recency, a prefetch probe would have
    // pinned 1 and 2 would have been evicted instead.
    check("the wrong victim would have been 2", e.evicted_key != 2);
    check("query counts are not accesses",
          dir.hits() == 0 && dir.misses() == 4, dir.misses());
}

// --------------------------------------------------------------------------- 4. seeding

void seeding()
{
    KvDirectory dir(3);
    check("a seed in least-to-most order is accepted", dir.seed({3, 4, 5}));
    check("a seed fills the slots it names", dir.resident() == 3);
    check("the first seeded key occupies slot 0", dir.slot_of(3) == 0);
    // In a full pool the *first* seeded key must be the victim: seeding encoded recency, not order
    // of arrival, and a seed that ignored its order would evict 5 here.
    const KvAccess after_seed = dir.access(6);
    check("the first seeded key is the least recently used", after_seed.evicted_key == 3,
          after_seed.evicted_key);
    check("a full pool evicts, it does not append", after_seed.slot == 0 && dir.resident() == 3);

    KvDirectory dup(4);
    check("a duplicate key in a seed is refused", !dup.seed({3, 3}));
    check("a refused seed leaves the directory empty", dup.resident() == 0);
    check("...and touches no slot", dup.key_in(0) == -1 && dup.key_in(1) == -1);

    KvDirectory over(2);
    check("a seed longer than the pool is refused", !over.seed({1, 2, 3}));
    check("and leaves nothing behind", over.resident() == 0);

    KvDirectory neg(2);
    check("a negative key in a seed is refused", !neg.seed({1, -2}));
}

// ------------------------------------------------------- 5. the property, over a random walk

void against_the_reference()
{
    std::mt19937 rng(20261216u);

    struct Case
    {
        const char* name;
        int         slots;
        int         keyspace;
        int         steps;
    };
    const Case cases[] = {
        {"tiny pool, tight keyspace", 2, 3, 400},
        {"working set fits exactly", 8, 8, 600},
        {"one page too many", 8, 9, 600},
        {"working set a quarter of the pool", 16, 4, 400},
        {"random over a wide keyspace", 16, 64, 2000},
        {"single slot", 1, 4, 200},
        {"scan of 64 pages through 8 slots", 8, 64, 512},
    };

    for(const Case& c : cases)
    {
        KvDirectory dir(c.slots);
        RefDir      ref(c.slots);
        int         mismatches = 0;
        int         slot_diff  = 0;
        for(int step = 0; step < c.steps; ++step)
        {
            const int key = static_cast<int>(rng() % static_cast<std::uint32_t>(c.keyspace));
            const KvAccess got = dir.access(key);
            const KvAccess want = ref.access(key);
            if(got.hit != want.hit || got.evicted_key != want.evicted_key)
                ++mismatches;
            if(got.slot != want.slot)
                ++slot_diff;
        }
        check(c.name, mismatches == 0, mismatches);
        check("...and the same slot, every time", slot_diff == 0, slot_diff);
    }

    // A working set that fits must never evict, whatever the order.
    {
        KvDirectory dir(16);
        bool        evicted = false;
        for(int step = 0; step < 500; ++step)
        {
            const int key = static_cast<int>(rng() % 16u);
            if(dir.access(key).evicted_key != -1)
                evicted = true;
        }
        check("a working set of 16 in 16 slots never evicts", !evicted);
        check("every key is resident at the end", dir.resident() == 16);
    }

    // A sequential scan of a keyspace larger than the pool is all misses after the first pass:
    // the useful negative, because it is what a naive prefetch of the whole context would do.
    {
        KvDirectory dir(8);
        int         misses = 0;
        for(int pass = 0; pass < 2; ++pass)
            for(int key = 0; key < 16; ++key)
                if(!dir.access(key).hit)
                    ++misses;
        check("a 16-page scan through 8 slots misses 32 times out of 32", misses == 32, misses);
    }

    // Determinism: the same sequence twice gives the same slots.
    {
        KvDirectory a(8), b(8);
        bool        same = true;
        for(int step = 0; step < 300; ++step)
        {
            const int key = static_cast<int>((step * 37 + 11) % 23);
            if(a.access(key).slot != b.access(key).slot)
                same = false;
        }
        check("two runs agree on every slot", same);
    }
}

// ----------------------------------------------------------------------------- 6. prefetch

void prefetch()
{
    KvDirectory dir(2);  // full, so the recency assertion below has something to evict
    dir.access(2);
    dir.access(3);

    const std::vector<int> plan = kvPrefetchPlan(dir, {2, 5, 3, 6, 5, 7}, 3);
    check("a plan skips resident keys", plan.size() >= 1 && plan[0] == 5,
          static_cast<double>(plan.size()));
    check("a plan keeps the caller's order", plan.size() == 3 && plan[1] == 6 && plan[2] == 7,
          static_cast<double>(plan.size()));
    check("a plan does not repeat a key", kvPrefetchPlan(dir, {9, 9, 9}, 3).size() == 1);
    check("a zero budget plans nothing", kvPrefetchPlan(dir, {9}, 0).empty());
    check("a plan over an empty list is empty", kvPrefetchPlan(dir, {}, 4).empty());

    // Prefetching must not itself change what gets evicted: planning is a query.
    check("planning left recency alone", dir.access(4).evicted_key == 2);
}

// ------------------------------------------------------------------- 7. the variants must fail

void mutations()
{
    // 1. A directory that never evicts: correct while the working set fits, wrong afterwards.
    //    The reference disagrees, which is the point -- a policy check that only ever tests
    //    fits-in-memory would pass this broken variant.
    std::vector<int> lru_ok;
    KvDirectory      dir(2);
    RefDir           ref(2);
    dir.access(1);
    dir.access(2);
    const KvAccess third = dir.access(3);   // 1 must be evicted
    ref.access(1);
    ref.access(2);
    check("the eviction the 'never evict' variant would skip is required", third.evicted_key == 1,
          third.evicted_key);

    // 2. A directory that evicts the most recently used instead of the least: the first two
    //    accesses look identical, the third does not.
    KvDirectory mru(2);
    mru.access(1);
    mru.access(2);
    check("evicting the most recent key would name 2, and does not",
          mru.access(3).evicted_key == 1);

    // 3. A directory that reuses the highest free slot instead of the lowest: the answers differ
    //    on the second miss, which is why the check asserts slots and not just keys.
    KvDirectory slots(4);
    slots.access(100);
    check("the second key takes slot 1, not slot 3", slots.access(101).slot == 1);
}

}  // namespace

int main()
{
    arithmetic();
    first_accesses();
    queries_do_not_touch_recency();
    seeding();
    against_the_reference();
    prefetch();
    mutations();

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
