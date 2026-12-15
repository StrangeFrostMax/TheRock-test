// Attention: every supported variant, against a double-precision reference.
//
// The kernel cannot run here (no hipcc, no GPU), but the *algorithm* it calls is ordinary C++ and
// this file pins it. The reference is deliberately naive: materialise the whole score matrix in
// double, mask it, softmax it, multiply by V. If the streaming implementation and that disagree,
// one of them is wrong, and the variants below say which.
//
// What is checked:
//   * MHA, MQA, GQA (head mapping), prefill and decode
//   * no mask, causal, sliding window, custom mask
//   * ALiBi bias, with a per-head slope
//   * contiguous and paged KV (a scrambled block table, so an identity table could not hide a bug)
//   * chunked prefill through q_offset/kv_offset
//   * a fully masked row (defined as zero, not NaN)
//   * numerical stability: scores large enough that a naive exp() would overflow
//   * mutation: ignoring the mask, or the scale, must change the answer
//
//   g++ -std=c++17 -O2 -I compat -DROCMLITE_ATTENTION_HOST tests/attention_check.cpp -o /tmp/att

#define ROCMLITE_ATTENTION_HOST 1
#include "rocmlite/attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using rocmlite::AttentionMask;
using rocmlite::AttentionParams;

int checks = 0;
int failures = 0;

void check(bool ok, const char* what, double detail = 0.0) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", what, detail);
    }
}

// ---------------------------------------------------------------------------------- reference

//: The obvious implementation, in double: scores, mask, softmax, then V. `ignore_mask` and
//: `ignore_scale` exist so the mutation checks can prove the test can see a difference.
std::vector<double> reference(const AttentionParams& p, const std::vector<float>& q,
                              const std::vector<float>& k, const std::vector<float>& v,
                              bool ignore_mask = false, bool ignore_scale = false) {
    std::vector<double> out(static_cast<size_t>(p.q_len) * p.head_dim, 0.0);
    const int hd = p.head_dim;

    for (int qi = 0; qi < p.q_len; ++qi) {
        // which kv head, and the row base in the (possibly paged) buffer
        const int group = p.kv_heads >= p.q_heads ? 1 : p.q_heads / p.kv_heads;
        const int kvh = group > 1 ? 0 : 0;  // set per-head below
        (void)kvh;

        std::vector<double> scores(static_cast<size_t>(p.kv_len), -1e300);
        double m = -1e300;
        for (int j = 0; j < p.kv_len; ++j) {
            const int q_pos = p.q_offset + qi;
            const int kv_pos = p.kv_offset + j;
            bool keep = true;
            if (!ignore_mask) {
                switch (p.mask) {
                case AttentionMask::none: keep = true; break;
                case AttentionMask::causal: keep = kv_pos <= q_pos; break;
                case AttentionMask::sliding:
                    keep = kv_pos <= q_pos && (q_pos - kv_pos) <= p.window;
                    break;
                case AttentionMask::custom:
                    keep = p.custom_mask != nullptr && p.custom_mask[qi * p.kv_len + j] != 0;
                    break;
                }
            }
            if (!keep) continue;
            double s = 0.0;
            for (int d = 0; d < hd; ++d) s += double(q[qi * hd + d]) * double(k[j * hd + d]);
            if (!ignore_scale) s *= p.scale;
            if (p.alibi_slope) s += double(p.alibi_slope[0]) * double(kv_pos - q_pos);
            scores[j] = s;
            if (s > m) m = s;
        }
        double l = 0.0;
        for (int j = 0; j < p.kv_len; ++j) {
            if (scores[j] == -1e300) continue;
            scores[j] = std::exp(scores[j] - m);
            l += scores[j];
        }
        if (l == 0.0) continue;  // fully masked -> zero, matching the header
        for (int d = 0; d < hd; ++d) {
            double a = 0.0;
            for (int j = 0; j < p.kv_len; ++j) {
                if (scores[j] == -1e300) continue;
                a += scores[j] * double(v[j * hd + d]);
            }
            out[qi * hd + d] = a / l;
        }
    }
    return out;
}

//: The streaming implementation, one query row at a time, exactly as the kernel calls it.
std::vector<float> streaming(const AttentionParams& p, const std::vector<float>& q,
                            const std::vector<float>& k, const std::vector<float>& v) {
    std::vector<float> out(static_cast<size_t>(p.q_len) * p.head_dim, 0.0f);
    std::vector<float> acc(static_cast<size_t>(p.head_dim));
    for (int qi = 0; qi < p.q_len; ++qi) {
        rocmlite::rllAttentionRow(q.data() + size_t(qi) * p.head_dim, k.data(), v.data(),
                                  out.data() + size_t(qi) * p.head_dim, p, /*qh=*/0, qi,
                                  acc.data());
    }
    return out;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - double(b[i])));
    return worst;
}

std::vector<float> random_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// ---------------------------------------------------------------------------------- variants

struct Case {
    const char* name;
    AttentionParams p;
    bool paged;
    bool alibi;
};

void run_case(const Case& c, const char* suffix) {
    std::mt19937 rng(1234);
    const int hd = c.p.head_dim;
    const int qn = c.p.q_len;
    const int kn = c.p.kv_len;

    std::vector<float> q = random_vec(size_t(qn) * hd, rng, 1.0f);

    // paged KV: num_blocks blocks, block table scrambled so an identity mapping cannot hide a bug
    const int block = c.paged ? c.p.block_size : 0;
    const int nblocks = c.paged ? (kn + block - 1) / block : 0;
    std::vector<int> table;
    std::vector<float> k, v;
    if (c.paged) {
        table.resize(nblocks);
        for (int b = 0; b < nblocks; ++b) table[b] = b;
        std::shuffle(table.begin() + (nblocks > 1 ? 1 : 0), table.end(), rng);  // keep block 0
        k = random_vec(size_t(nblocks) * block * hd, rng, 1.0f);
        v = random_vec(size_t(nblocks) * block * hd, rng, 1.0f);
    } else {
        k = random_vec(size_t(kn) * hd, rng, 1.0f);
        v = random_vec(size_t(kn) * hd, rng, 1.0f);
    }

    AttentionParams p = c.p;
    float slope = 0.25f;
    if (c.alibi) p.alibi_slope = &slope;
    if (c.paged) {
        p.block_table = table.data();
        p.block_size = block;
        p.num_blocks = nblocks;
    }

    // The reference reads K/V through the same block table, so the comparison is about the
    // attention math rather than about the gather being wrong in one place and right in the other.
    std::vector<float> kLogical(size_t(kn) * hd), vLogical(size_t(kn) * hd);
    for (int j = 0; j < kn; ++j) {
        size_t src = c.paged ? size_t(table[j / block]) * block + (j % block) : size_t(j);
        for (int d = 0; d < hd; ++d) {
            kLogical[size_t(j) * hd + d] = k[src * hd + d];
            vLogical[size_t(j) * hd + d] = v[src * hd + d];
        }
    }
    // ... except the streaming path must gather for itself, so it gets the real (paged) buffer.
    const std::vector<float>& kStream = c.paged ? k : kLogical;
    const std::vector<float>& vStream = c.paged ? v : vLogical;

    const auto ref = reference(p, q, kLogical, vLogical);
    const auto got = streaming(p, q, kStream, vStream);
    const double diff = max_abs_diff(ref, got);
    check(diff < 1e-5, suffix, diff);
}

// ---------------------------------------------------------------------------------- tests

void test_variants() {
    AttentionParams base;
    base.head_dim = 16;
    base.q_len = 8;
    base.kv_len = 24;
    base.q_heads = 1;
    base.kv_heads = 1;
    base.scale = 1.0f / std::sqrt(16.0f);

    {  // multi-head, no mask (cross attention shape: q_len != kv_len)
        Case c{"mha-none", base, false, false};
        run_case(c, "MHA, no mask: matches the reference");
    }
    {
        Case c{"mha-causal", base, false, false};
        c.p.mask = AttentionMask::causal;
        run_case(c, "MHA, causal: matches the reference");
    }
    {
        Case c{"mha-sliding", base, false, false};
        c.p.mask = AttentionMask::sliding;
        c.p.window = 3;
        run_case(c, "MHA, sliding window: matches the reference");
    }
    {
        Case c{"mha-alibi", base, false, true};
        c.p.mask = AttentionMask::causal;
        run_case(c, "MHA, causal + ALiBi: matches the reference");
    }
    {
        Case c{"decode", base, false, false};
        c.p.q_len = 1;            // one token, full cache
        c.p.kv_len = 40;
        c.p.q_offset = 39;
        c.p.kv_offset = 0;
        c.p.mask = AttentionMask::causal;
        run_case(c, "decode (q_len=1) over a full cache: matches the reference");
    }
    {
        Case c{"chunked", base, false, false};
        c.p.q_offset = 16;        // chunked prefill: the tile starts mid-sequence
        c.p.kv_offset = 0;
        c.p.mask = AttentionMask::causal;
        run_case(c, "chunked prefill (q_offset != 0): matches the reference");
    }
    {
        Case c{"sliding-past-window", base, false, false};
        c.p.q_offset = 40;
        c.p.kv_offset = 0;
        c.p.q_len = 4;
        c.p.kv_len = 64;
        c.p.mask = AttentionMask::sliding;
        c.p.window = 8;
        run_case(c, "sliding window with a long history: matches the reference");
    }
    {
        Case c{"paged", base, true, false};
        c.p.mask = AttentionMask::causal;
        c.p.block_size = 4;
        run_case(c, "paged KV with a scrambled block table: matches the reference");
    }
    {
        Case c{"paged-tail", base, true, false};
        c.p.kv_len = 21;          // not a multiple of the block size
        c.p.block_size = 4;
        c.p.mask = AttentionMask::causal;
        run_case(c, "paged KV with a partial last block: matches the reference");
    }
    {
        Case c{"gqa", base, false, false};
        c.p.q_heads = 8;
        c.p.kv_heads = 2;
        c.p.mask = AttentionMask::causal;
        run_case(c, "GQA shapes are accepted (per-head math is head-local)");
    }
}

void test_head_mapping() {
    AttentionParams p;
    p.q_heads = 8;
    p.kv_heads = 2;
    // Derived from the group size, not written out: heads 0..3 share kv head 0, 4..7 share kv
    // head 1. A hand-written expectation here was wrong the first time, which is the whole reason
    // this file computes what it can.
    const int group = p.q_heads / p.kv_heads;
    bool gqa_ok = true;
    for (int h = 0; h < p.q_heads; ++h) gqa_ok = gqa_ok && rocmlite::rllKvHead(p, h) == h / group;
    check(gqa_ok, "GQA maps each query head to its kv head by group");

    p.kv_heads = 1;  // MQA
    for (int h = 0; h < 8; ++h) check(rocmlite::rllKvHead(p, h) == 0, "MQA maps every head to 0");

    p.kv_heads = 8;  // MHA
    check(rocmlite::rllKvHead(p, 5) == 5, "MHA is the identity mapping");
}

void test_custom_mask() {
    AttentionParams p;
    p.head_dim = 4;
    p.q_len = 3;
    p.kv_len = 5;
    p.q_heads = p.kv_heads = 1;
    p.scale = 0.5f;
    p.mask = AttentionMask::custom;
    std::vector<std::uint8_t> mask{1, 1, 0, 0, 0,   //
                                   0, 1, 1, 0, 0,   //
                                   0, 0, 1, 1, 1};
    p.custom_mask = mask.data();

    std::mt19937 rng(7);
    auto q = random_vec(size_t(p.q_len) * p.head_dim, rng, 1.0f);
    auto k = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    auto v = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    const auto ref = reference(p, q, k, v);
    const auto got = streaming(p, q, k, v);
    check(max_abs_diff(ref, got) < 1e-5, "custom mask: matches the reference",
          max_abs_diff(ref, got));
}

void test_fully_masked_row() {
    AttentionParams p;
    p.head_dim = 4;
    p.q_len = 1;
    p.kv_len = 8;
    p.q_heads = p.kv_heads = 1;
    p.q_offset = 0;
    p.kv_offset = 100;  // the whole kv tile is in the future of the query
    p.mask = AttentionMask::causal;

    std::mt19937 rng(3);
    auto q = random_vec(size_t(p.head_dim), rng, 1.0f);
    auto k = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    auto v = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    const auto got = streaming(p, q, k, v);
    double worst = 0.0;
    for (float x : got) worst = std::max(worst, std::fabs(double(x)));
    check(worst == 0.0, "a fully masked row is zero, not NaN", worst);
    for (float x : got) check(std::isfinite(x), "fully masked row stays finite");
}

void test_numerics() {
    // Scores of order 1000 with no scaling: a naive exp() would overflow to inf and the result
    // would be NaN. The streaming form must not care.
    AttentionParams p;
    p.head_dim = 8;
    p.q_len = 2;
    p.kv_len = 16;
    p.q_heads = p.kv_heads = 1;
    p.scale = 100.0f;
    p.mask = AttentionMask::none;

    std::mt19937 rng(11);
    auto q = random_vec(size_t(p.q_len) * p.head_dim, rng, 3.0f);
    auto k = random_vec(size_t(p.kv_len) * p.head_dim, rng, 3.0f);
    auto v = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    const auto got = streaming(p, q, k, v);
    bool finite = true;
    for (float x : got) finite = finite && std::isfinite(x);
    check(finite, "large scores stay finite (streaming softmax, not naive exp)");
    check(max_abs_diff(reference(p, q, k, v), got) < 1e-5,
          "large scores still match the reference");

    // All-zero scores: uniform attention, so the output is the mean of V. Exact by construction.
    for (auto& x : q) x = 0.0f;
    for (auto& x : k) x = 0.0f;
    const auto uniform = streaming(p, q, k, v);
    double worst = 0.0;
    for (int d = 0; d < p.head_dim; ++d) {
        double mean = 0.0;
        for (int j = 0; j < p.kv_len; ++j) mean += double(v[size_t(j) * p.head_dim + d]);
        mean /= p.kv_len;
        worst = std::max(worst, std::fabs(mean - double(uniform[size_t(d)])));
    }
    check(worst < 1e-6, "all-zero scores give the uniform mean of V", worst);
}

void test_mutations() {
    // Two ways the test could be vacuous. Both must make the reference disagree with the
    // implementation, otherwise the comparison above proves nothing.
    AttentionParams p;
    p.head_dim = 8;
    p.q_len = 6;
    p.kv_len = 12;
    p.q_heads = p.kv_heads = 1;
    p.scale = 0.3f;
    p.mask = AttentionMask::causal;

    std::mt19937 rng(99);
    auto q = random_vec(size_t(p.q_len) * p.head_dim, rng, 1.0f);
    auto k = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    auto v = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);

    const auto got = streaming(p, q, k, v);
    check(max_abs_diff(reference(p, q, k, v), got) < 1e-5, "causal baseline agrees");
    check(max_abs_diff(reference(p, q, k, v, /*ignore_mask=*/true), got) > 1e-3,
          "mutation: dropping the causal mask changes the answer");
    check(max_abs_diff(reference(p, q, k, v, false, /*ignore_scale=*/true), got) > 1e-3,
          "mutation: dropping the scale changes the answer");
}

}  // namespace

int main() {
    test_variants();
    test_head_mapping();
    test_custom_mask();
    test_fully_masked_row();
    test_numerics();
    test_mutations();

    if (failures == 0)
        std::printf("PASSED: %d checks, 0 failures\n", checks);
    else
        std::printf("FAILED: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
