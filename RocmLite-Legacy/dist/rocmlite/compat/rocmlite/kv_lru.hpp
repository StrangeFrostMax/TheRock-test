// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: a paged-KV directory with an eviction policy, decided on the host.
//
// ---------------------------------------------------------------------------------------
// Why this file exists, and what it deliberately is not
//
// `attention.hpp` already reads a paged KV cache through a block table (`AttentionParams`),
// and it assumes the pages are all resident: a page index out of range is a caller error, and
// the kernel has no opinion about what should be in memory. That is fine until the working set
// does not fit, which on these two cards is not a corner case:
//
//     4 KiB per (layer, token) at 8 KV heads x 128 dims x fp16
//     x 32 layers                     = 128 KiB per token of context
//        8k context                   ~ 1 GiB
//       32k context                   ~ 4 GiB
//
// A 3.5 GiB 4-bit 7B model plus 4 GiB of KV does not fit in 8 GiB, so *something* must be
// evicted and the current answer is "whatever the caller left out". This header makes that a
// decision with a name: an LRU directory over a fixed number of slots, returning (slot, hit,
// evicted) so the caller can move bytes -- the same contract as MiniMax's PureLRU, which is
// where the shape of this comes from (`create_lru`/`seed_lru`/`access_lru`, "the application
// owns the data and decides how to fill misses", `lru_view` for a read that does not update
// recency).
//
// What is NOT borrowed, and why: PureLRU's interesting half is the transport -- kernels that
// drive an NVMe queue pair and ring a doorbell. gfx803 has no PCIe atomics, neither card does
// peer-to-peer storage DMA, and taking over a controller from a laptop's filesystem is a data
// loss, not an optimisation. So the transport stays out and the *policy* comes in: it is a pure
// function of the access sequence, it needs no device, and `tests/kv_lru_check.cpp` executes it.
//
// Two rules this file follows, both borrowed from the same place:
//   * the directory never touches the data -- it hands back indices, the caller moves bytes;
//   * `has()` is a query, not a use. Asking "is this resident" must not make it look recently
//     used, or a prefetch probe quietly pins the wrong pages.

#ifndef ROCMLITE_KV_LRU_HPP
#define ROCMLITE_KV_LRU_HPP

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace rocmlite {

/// What one KV page holds, in bytes. Kept as arithmetic rather than a constant so a change of
/// model shape is a one-line edit and the tests can check the arithmetic against the definition.
struct KvPageGeometry
{
    int layers        = 32;  ///< number of layers whose K and V this page carries
    int kv_heads      = 8;   ///< KV heads per layer (GQA); MHA is kv_heads == heads
    int head_dim      = 128; ///< elements per head
    int page_tokens   = 16;  ///< tokens per page
    int bytes_per_elem = 2;  ///< 2 = fp16, 1 = int8, 1 with a separate scale array
};

/// Bytes of K **and** V for one token, every layer.
inline long long kvTokenBytes(const KvPageGeometry& g)
{
    return 2LL * g.layers * g.kv_heads * g.head_dim * g.bytes_per_elem;
}

/// Bytes of one page (K and V for `page_tokens` tokens).
inline long long kvPageBytes(const KvPageGeometry& g)
{
    return kvTokenBytes(g) * g.page_tokens;
}

/// How many pages a context needs, rounding up: a context that is not a whole number of pages
/// still occupies the last one.
inline long long kvPagesForTokens(const KvPageGeometry& g, long long tokens)
{
    if(tokens <= 0 || g.page_tokens <= 0)
        return 0;
    return (tokens + g.page_tokens - 1) / g.page_tokens;
}

/// Slots that fit a byte budget. Zero when the budget cannot hold a single page, which the
/// caller must treat as "this context does not fit here", not as "evict everything".
inline int kvSlotsForBudget(const KvPageGeometry& g, long long budget_bytes)
{
    const long long page = kvPageBytes(g);
    if(page <= 0 || budget_bytes < page)
        return 0;
    const long long slots = budget_bytes / page;
    return slots > std::numeric_limits<int>::max() ? std::numeric_limits<int>::max()
                                                   : static_cast<int>(slots);
}

/// The answer to one `access()`: where the key lives (or will live), whether it was there, and
/// which key lost its slot to make room -- `evicted_key` is -1 when nothing was evicted.
struct KvAccess
{
    int  slot        = -1;
    bool hit         = false;
    int  evicted_key = -1;
};

/// A fixed-size directory of KV pages under LRU replacement.
///
/// Deterministic by construction: a free slot is taken at the lowest index, and a tie in
/// recency is broken by the lowest slot index. Two runs of the same access sequence therefore
/// produce the same slots, which is what makes the reference in the test able to predict them
/// instead of merely agreeing that "some" victim was chosen.
class KvDirectory
{
public:
    explicit KvDirectory(int slots)
        : slots_(slots < 0 ? 0 : slots),
          slot_key_(static_cast<std::size_t>(slots < 0 ? 0 : slots), -1),
          slot_tick_(static_cast<std::size_t>(slots < 0 ? 0 : slots), 0)
    {}

    /// Describes pages already in memory, in order from least to most recently used -- the same
    /// convention as a `seed_lru`. Keys must be distinct and there must be no more of them than
    /// there are slots; a caller that breaks either is refused rather than silently truncated.
    /// Validate first, then occupy: a refused seed must leave the directory exactly as it was,
    /// because a half-applied seed is a cache that claims pages it does not have.
    bool seed(const std::vector<int>& keys_least_to_most)
    {
        if(static_cast<int>(keys_least_to_most.size()) > slots_)
            return false;
        for(std::size_t i = 0; i < keys_least_to_most.size(); ++i)
        {
            const int key = keys_least_to_most[i];
            if(key < 0 || slot_of_.count(key) != 0)
                return false;
            for(std::size_t j = 0; j < i; ++j)
                if(keys_least_to_most[j] == key)
                    return false;
        }
        for(int key : keys_least_to_most)
        {
            const int slot = lowest_free_slot();
            if(slot < 0)
                return false;
            occupy(slot, key, ++tick_);
        }
        return true;
    }

    /// Look a key up and make it the most recently used. On a miss with no free slot, the least
    /// recently used key is evicted; on a miss with every slot full and no resident key (only
    /// possible with zero slots) there is nothing to hand back and `slot` stays -1.
    KvAccess access(int key)
    {
        if(key < 0)
            return KvAccess{-1, false, -1};

        const auto it = slot_of_.find(key);
        if(it != slot_of_.end())
        {
            const int slot = it->second;
            slot_tick_[static_cast<std::size_t>(slot)] = ++tick_;
            ++hits_;
            return KvAccess{slot, true, -1};
        }

        ++misses_;
        const int free_slot = lowest_free_slot();
        if(free_slot >= 0)
        {
            occupy(free_slot, key, ++tick_);
            return KvAccess{free_slot, false, -1};
        }
        if(slots_ == 0)
            return KvAccess{-1, false, -1};

        const int victim_slot = least_recently_used_slot();
        const int victim_key  = slot_key_[static_cast<std::size_t>(victim_slot)];
        slot_of_.erase(victim_key);
        ++evictions_;
        occupy(victim_slot, key, ++tick_);
        return KvAccess{victim_slot, false, victim_key};
    }

    /// Is the key resident? A query: it does not touch recency, so a prefetch probe cannot pin a
    /// page it only asked about.
    bool has(int key) const { return slot_of_.count(key) != 0; }

    int slot_of(int key) const
    {
        const auto it = slot_of_.find(key);
        return it == slot_of_.end() ? -1 : it->second;
    }

    /// The key in a slot, or -1 when the slot is free.
    int key_in(int slot) const
    {
        if(slot < 0 || slot >= slots_)
            return -1;
        return slot_key_[static_cast<std::size_t>(slot)];
    }

    int resident() const { return static_cast<int>(slot_of_.size()); }
    int slots() const { return slots_; }
    int hits() const { return hits_; }
    int misses() const { return misses_; }
    int evictions() const { return evictions_; }

private:
    int lowest_free_slot() const
    {
        for(int slot = 0; slot < slots_; ++slot)
            if(slot_key_[static_cast<std::size_t>(slot)] < 0)
                return slot;
        return -1;
    }

    int least_recently_used_slot() const
    {
        int  best      = 0;
        auto best_tick = slot_tick_[0];
        for(int slot = 1; slot < slots_; ++slot)
        {
            const auto tick = slot_tick_[static_cast<std::size_t>(slot)];
            if(tick < best_tick)
            {
                best_tick = tick;
                best      = slot;
            }
        }
        return best;
    }

    void occupy(int slot, int key, std::uint64_t tick)
    {
        slot_key_[static_cast<std::size_t>(slot)]  = key;
        slot_tick_[static_cast<std::size_t>(slot)] = tick;
        slot_of_[key]                              = slot;
    }

    int                              slots_ = 0;
    std::vector<int>                 slot_key_;
    std::vector<std::uint64_t>       slot_tick_;
    std::unordered_map<int, int>     slot_of_;
    std::uint64_t                    tick_ = 0;
    int                              hits_ = 0, misses_ = 0, evictions_ = 0;
};

/// What a prefetch step should fetch next: the keys in `upcoming` that are not resident, in the
/// order given, capped at `budget`. Written as a free function because it is a decision, not
/// state -- and because the plan it produces is the thing a caller would have to justify.
inline std::vector<int> kvPrefetchPlan(const KvDirectory& dir, const std::vector<int>& upcoming, int budget)
{
    std::vector<int> plan;
    if(budget <= 0)
        return plan;
    for(int key : upcoming)
    {
        if(static_cast<int>(plan.size()) >= budget)
            break;
        if(key < 0 || dir.has(key))
            continue;
        bool already = false;
        for(int k : plan)
            if(k == key)
                already = true;
        if(!already)
            plan.push_back(key);
    }
    return plan;
}

} // namespace rocmlite

#endif // ROCMLITE_KV_LRU_HPP
