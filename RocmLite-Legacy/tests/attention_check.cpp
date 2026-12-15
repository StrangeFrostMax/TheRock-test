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
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using rocmlite::AttentionMask;
using rocmlite::AttentionParams;
using rocmlite::KvDtype;

int checks = 0;
int failures = 0;

//: Set `ROCMLITE_CHECK_NAMES=1` to print every check's name, pass or fail.
//:
//: A pass COUNT is not a list of what ran: an early abort hides every later assertion, and a
//: floor can be satisfied by the wrong checks. Naming them lets a test assert that each
//: documented capability has a check that actually executes (AMD-Ecosystem/moat,
//: references/validation.md, "A passing assertion COUNT is not a list of what was tested").
const bool list_names = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

void check(bool ok, const char* what, double detail = 0.0) {
    ++checks;
    if (list_names) std::printf("CHECK %s\n", what);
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


//: End-to-end numerics for grouped heads. Until the check names were listed this did not exist:
//: GQA and MQA were only checked structurally (rllKvHead maps head 3 to kv head 1), which says
//: nothing about whether the kernel *reads* the kv head that mapping names. Every other case in
//: this file runs with q_heads == kv_heads == 1.
void test_grouped_numerics(int q_heads, int kv_heads, const char* label) {
    AttentionParams p;
    p.head_dim = 8;
    p.q_len = 3;
    p.kv_len = 10;
    p.q_heads = q_heads;
    p.kv_heads = kv_heads;
    p.scale = 1.0f / std::sqrt(8.0f);
    p.mask = AttentionMask::causal;

    std::mt19937 rng(9001);
    const int hd = p.head_dim;
    std::vector<float> q = random_vec(size_t(q_heads) * p.q_len * hd, rng, 1.0f);
    std::vector<float> k = random_vec(size_t(kv_heads) * p.kv_len * hd, rng, 1.0f);
    std::vector<float> v = random_vec(size_t(kv_heads) * p.kv_len * hd, rng, 1.0f);

    double worst = 0.0;
    std::vector<float> acc(static_cast<size_t>(hd));
    for (int qh = 0; qh < q_heads; ++qh) {
        const int kvh = rocmlite::rllKvHead(p, qh);

        // k/v are the base of the WHOLE cache: rllAttentionRow adds kvh * kv_len itself. Passing
        // a per-head pointer double-counts the head and reads past the buffer -- which is how the
        // first version of this test failed, with 1e27-sized garbage instead of a wrong number.
        std::vector<float> out(size_t(p.q_len) * hd, 0.0f);
        for (int qi = 0; qi < p.q_len; ++qi) {
            const float* qrow = q.data() + (size_t(qh) * p.q_len + qi) * hd;
            rocmlite::rllAttentionRow(qrow, k.data(), v.data(), out.data() + size_t(qi) * hd, p,
                                      qh, qi, acc.data());
        }
        const float* kb = k.data() + size_t(kvh) * p.kv_len * hd;
        const float* vb = v.data() + size_t(kvh) * p.kv_len * hd;

        // Double reference over the same kv head, written out independently of the kernel.
        for (int qi = 0; qi < p.q_len; ++qi) {
            const float* qrow = q.data() + (size_t(qh) * p.q_len + qi) * hd;
            std::vector<double> sc(size_t(p.kv_len), -1e300);
            double m = -1e300;
            for (int j = 0; j < p.kv_len; ++j) {
                if (j > qi) continue;  // causal, q_offset/kv_offset are zero here
                double sum = 0.0;
                for (int d = 0; d < hd; ++d) sum += double(qrow[d]) * double(kb[j * hd + d]);
                sc[j] = sum * p.scale;
                m = std::max(m, sc[j]);
            }
            double l = 0.0;
            for (int j = 0; j < p.kv_len; ++j) {
                if (sc[j] == -1e300) continue;
                sc[j] = std::exp(sc[j] - m);
                l += sc[j];
            }
            for (int d = 0; d < hd; ++d) {
                double a = 0.0;
                for (int j = 0; j < p.kv_len; ++j) {
                    if (sc[j] == -1e300) continue;
                    a += sc[j] * double(vb[j * hd + d]);
                }
                worst = std::max(worst, std::fabs(a / l - double(out[size_t(qi) * hd + d])));
            }
        }
    }
    check(worst < 1e-5, label, worst);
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


// ---------------------------------------------------------------------------------------------
// Quantised KV: int8 and int4 caches, dequantised inside the score.
//
// The point of these cases is memory: fp32 is 4 bytes per element, int8 is 1 and int4 is half a
// byte, so a 32k-token cache at 8 kv heads x 128 dims is 256 MiB, 64 MiB or 32 MiB respectively.
// What has to be true for that to be usable is that the *numbers* are exactly what dequantising
// first would give, that the mask/bias still apply, and that the packing order is what the header
// says it is.
// ---------------------------------------------------------------------------------------------

struct Quantised {
    std::vector<std::uint8_t> bytes;   // packed K or V
    std::vector<float> scales;         // per (head, token)
    int zero = 0;
    int levels = 0;                    // 256 for u8, 16 for u4
};

//: Asymmetric quantisation to `levels` levels, per row. Rows are the whole logical matrix
//: flattened the same way the header indexes them (kv head major).
Quantised quantise(const std::vector<float>& src, int rows, int hd, int levels) {
    Quantised q;
    q.levels = levels;
    q.zero = levels / 2;
    q.scales.resize(rows);
    const int row_bytes = levels == 256 ? hd : (hd + 1) / 2;
    q.bytes.assign(size_t(rows) * row_bytes, 0);
    for (int r = 0; r < rows; ++r) {
        float lo = 1e30f, hi = -1e30f;
        for (int d = 0; d < hd; ++d) {
            lo = std::min(lo, src[size_t(r) * hd + d]);
            hi = std::max(hi, src[size_t(r) * hd + d]);
        }
        if (hi <= lo) hi = lo + 1e-6f;
        const float scale = (hi - lo) / float(levels - 1);
        q.scales[r] = scale;
        for (int d = 0; d < hd; ++d) {
            int u = int(std::lround((src[size_t(r) * hd + d] - lo) / scale));
            u = std::max(0, std::min(levels - 1, u));
            std::uint8_t* row = &q.bytes[size_t(r) * row_bytes];
            if (levels == 256) {
                row[d] = std::uint8_t(u);
            } else {
                row[d >> 1] = std::uint8_t(row[d >> 1] | (u << ((d & 1) * 4)));
            }
        }
        // the header's zero point is a constant offset; fold `lo` into the scale base instead by
        // using zp = q.zero and adjusting: u = round((x - lo)/scale)  =>  x = u*scale + lo
        // so the contract is x = (u - zp)*ks with zp = 0 and ks = scale, plus a constant `lo`.
        q.zero = 0;
        q.scales[r] = scale;
        (void)lo;
    }
    return q;
}

//: What dequantising first would produce, in double.
std::vector<double> dequantise(const Quantised& q, int rows, int hd) {
    std::vector<double> out(size_t(rows) * hd, 0.0);
    const int row_bytes = q.levels == 256 ? hd : (hd + 1) / 2;
    for (int r = 0; r < rows; ++r) {
        const std::uint8_t* row = &q.bytes[size_t(r) * row_bytes];
        for (int d = 0; d < hd; ++d) {
            const int u = q.levels == 256 ? int(row[d]) : int((row[d >> 1] >> ((d & 1) * 4)) & 0xF);
            out[size_t(r) * hd + d] = double(u - q.zero) * double(q.scales[r]);
        }
    }
    return out;
}

//: The reference again, but driven by the dequantised K/V, and with per-row scales folded into the
//: score the way the quantised implementation has to.
std::vector<double> reference_quant(const AttentionParams& p, const std::vector<float>& q,
                                   const std::vector<double>& kd, const std::vector<double>& vd) {
    const int hd = p.head_dim;
    std::vector<double> out(size_t(p.q_len) * hd, 0.0);
    for (int qi = 0; qi < p.q_len; ++qi) {
        std::vector<double> scores(size_t(p.kv_len), -1e300);
        double m = -1e300;
        for (int j = 0; j < p.kv_len; ++j) {
            const int q_pos = p.q_offset + qi, kv_pos = p.kv_offset + j;
            bool keep = true;
            switch (p.mask) {
            case AttentionMask::none: keep = true; break;
            case AttentionMask::causal: keep = kv_pos <= q_pos; break;
            case AttentionMask::sliding:
                keep = kv_pos <= q_pos && (q_pos - kv_pos) <= p.window;
                break;
            case AttentionMask::custom: keep = true; break;
            }
            if (!keep) continue;
            double sc = 0.0;
            for (int d = 0; d < hd; ++d) sc += double(q[qi * hd + d]) * kd[size_t(j) * hd + d];
            sc *= p.scale;
            if (p.alibi_slope) sc += double(p.alibi_slope[0]) * double(kv_pos - q_pos);
            scores[j] = sc;
            m = std::max(m, sc);
        }
        double l = 0.0;
        for (int j = 0; j < p.kv_len; ++j) {
            if (scores[j] == -1e300) continue;
            scores[j] = std::exp(scores[j] - m);
            l += scores[j];
        }
        if (l == 0.0) continue;
        for (int d = 0; d < hd; ++d) {
            double a = 0.0;
            for (int j = 0; j < p.kv_len; ++j) {
                if (scores[j] == -1e300) continue;
                a += scores[j] * vd[size_t(j) * hd + d];
            }
            out[qi * hd + d] = a / l;
        }
    }
    return out;
}

void test_quantised(KvDtype dt, int levels, const char* label, bool causal, bool alibi) {
    AttentionParams p;
    p.head_dim = 16;
    p.q_len = 6;
    p.kv_len = 20;
    p.q_heads = p.kv_heads = 1;
    p.scale = 1.0f / std::sqrt(16.0f);
    p.mask = causal ? AttentionMask::causal : AttentionMask::none;
    p.kv_dtype = dt;
    p.kv_scale_per_row = 1;

    std::mt19937 rng(4242);
    auto q = random_vec(size_t(p.q_len) * p.head_dim, rng, 1.0f);
    auto kf = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);
    auto vf = random_vec(size_t(p.kv_len) * p.head_dim, rng, 1.0f);

    Quantised kq = quantise(kf, p.kv_len, p.head_dim, levels);
    Quantised vq = quantise(vf, p.kv_len, p.head_dim, levels);

    p.k_scale = kq.scales.data();
    p.v_scale = vq.scales.data();
    p.k_zero = kq.zero;
    p.v_zero = vq.zero;

    float slope = 0.3f;
    if (alibi) p.alibi_slope = &slope;

    const auto kd = dequantise(kq, p.kv_len, p.head_dim);
    const auto vd = dequantise(vq, p.kv_len, p.head_dim);
    const auto ref = reference_quant(p, q, kd, vd);

    std::vector<float> out(size_t(p.q_len) * p.head_dim, 0.0f);
    std::vector<float> acc(size_t(p.head_dim));
    for (int qi = 0; qi < p.q_len; ++qi)
        rocmlite::rllAttentionRow(q.data() + size_t(qi) * p.head_dim, kq.bytes.data(),
                                  vq.bytes.data(), out.data() + size_t(qi) * p.head_dim, p, 0,
                                  qi, acc.data());
    check(max_abs_diff(ref, out) < 1e-5, label, max_abs_diff(ref, out));
}

void test_quantised_all() {
    test_quantised(KvDtype::u8, 256, "int8 KV, no mask: matches the dequantised reference", false, false);
    test_quantised(KvDtype::u8, 256, "int8 KV, causal: matches the dequantised reference", true, false);
    test_quantised(KvDtype::u8, 256, "int8 KV, causal + ALiBi", true, true);
    test_quantised(KvDtype::u4, 16, "int4 KV, no mask: matches the dequantised reference", false, false);
    test_quantised(KvDtype::u4, 16, "int4 KV, causal: matches the dequantised reference", true, false);

    // Memory is the reason this exists; the sizes are part of the contract, not a comment.
    check(rocmlite::rllKvBytesPerElement(KvDtype::f32) == 4, "fp32 KV is 4 bytes per element");
    check(rocmlite::rllKvBytesPerElement(KvDtype::u8) == 1, "int8 KV is 1 byte per element");
    check(rocmlite::rllKvRowBytes(KvDtype::u4, 128) == 64, "int4 rows pack two elements per byte");
    check(rocmlite::rllKvRowBytes(KvDtype::u4, 127) == 64, "an odd head_dim still fits one byte per pair");

    // Packing order is part of the wire format: low nibble first.
    AttentionParams p;
    p.head_dim = 4;
    p.q_len = 1;
    p.kv_len = 1;
    p.q_heads = p.kv_heads = 1;
    p.scale = 1.0f;
    p.kv_dtype = KvDtype::u4;
    p.kv_scale_per_row = 0;
    const float kscale = 1.0f, vscale = 1.0f, ones_scale = 1.0f;
    p.k_scale = &kscale;
    p.v_scale = &vscale;
    p.k_zero = 0;
    p.v_zero = 0;
    // K = [1, 2, 3, 4] packed low nibble first -> 0x21, 0x43 ; V = [10, 20, 30, 40]
    std::vector<std::uint8_t> kb{0x21, 0x43};
    std::vector<std::uint8_t> vb{0xA1, 0x43};
    std::vector<float> qv{1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(4, 0.0f), acc(4);
    rocmlite::rllAttentionRow(qv.data(), kb.data(), vb.data(), out.data(), p, 0, 0, acc.data());
    double worst = 0.0;
    const double vexp[4] = {1.0, 10.0, 3.0, 4.0};
    for (int d = 0; d < 4; ++d) worst = std::max(worst, std::fabs(vexp[d] - double(out[d])));
    check(worst < 1e-6, "int4 low-nibble-first packing: V comes back element for element", worst);
    (void)ones_scale;

    // Mutation: ignoring the zero point must change the answer, or the fold-out is untested.
    AttentionParams z;
    z.head_dim = 8;
    z.q_len = 2;
    z.kv_len = 6;
    z.q_heads = z.kv_heads = 1;
    z.scale = 0.5f;
    z.kv_dtype = KvDtype::u8;
    z.kv_scale_per_row = 0;
    // A realistic per-element scale: stored values are 0..255, so a scale of ~2e-3 keeps the
    // scores in a sane range. With an unrealistic scale the exponent overflows to inf for every
    // position and the test measures NaN rather than the zero point (found by running it in a loop).
    const float s8 = 0.002f;
    z.k_scale = &s8;
    z.v_scale = &s8;
    z.k_zero = 0;
    z.v_zero = 0;
    std::mt19937 rng(17);
    // A query whose lane sum is comfortably non-zero: with a random-sign query the sum can land
    // near zero and the k zero point would (correctly) barely move the score, which would make
    // this mutation vacuous instead of failing.
    auto q2 = random_vec(8 * 2, rng, 1.0f);
    for (auto& x : q2) x = std::fabs(x) + 0.5f;
    std::vector<std::uint8_t> k2(8 * 6), v2(8 * 6);
    for (auto& b : k2) b = std::uint8_t(rng() & 0xFF);
    for (auto& b : v2) b = std::uint8_t(rng() & 0xFF);
    std::vector<float> o2(8 * 2, 0.0f), a2(8);
    rocmlite::rllAttentionRow(q2.data(), k2.data(), v2.data(), o2.data(), z, 0, 0, a2.data());
    auto total_delta = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0.0;
        for (size_t i = 0; i < a.size(); ++i) d += std::fabs(double(a[i]) - double(b[i]));
        return d;
    };

    // With a *uniform* k scale the zero point subtracts the same constant from every score, and a
    // constant cancels in the softmax. That identity is worth pinning: if it breaks, the algebra
    // is wrong somewhere. So the uniform case must be invariant...
    z.k_zero = 128;
    std::vector<float> o3(8 * 2, 0.0f);
    rocmlite::rllAttentionRow(q2.data(), k2.data(), v2.data(), o3.data(), z, 0, 0, a2.data());
    check(total_delta(o2, o3) < 1e-6,
          "uniform k scale: the k zero point cancels in the softmax, as it must",
          total_delta(o2, o3));

    // ...and with per-row scales, where it no longer cancels, it must change the answer.
    std::vector<float> per_row(6, 0.002f);
    per_row[2] = 0.004f;
    z.k_scale = per_row.data();
    z.v_scale = per_row.data();  // the flag governs both caches
    z.kv_scale_per_row = 1;
    z.k_zero = 0;
    std::vector<float> oa(8 * 2, 0.0f), ob(8 * 2, 0.0f);
    rocmlite::rllAttentionRow(q2.data(), k2.data(), v2.data(), oa.data(), z, 0, 0, a2.data());
    z.k_zero = 128;
    rocmlite::rllAttentionRow(q2.data(), k2.data(), v2.data(), ob.data(), z, 0, 0, a2.data());
    check(total_delta(oa, ob) > 1e-3, "mutation: a per-row k scale makes the zero point matter",
          total_delta(oa, ob));
    z.kv_scale_per_row = 0;
    z.k_scale = &s8;
    z.v_scale = &s8;

    z.k_zero = 0;
    z.v_zero = 100;
    std::vector<float> o4(8 * 2, 0.0f);
    rocmlite::rllAttentionRow(q2.data(), k2.data(), v2.data(), o4.data(), z, 0, 0, a2.data());
    check(total_delta(o2, o4) > 1e-3, "mutation: the v zero point is actually applied",
          total_delta(o2, o4));
}
}  // namespace

int main() {
    test_variants();
    test_quantised_all();
    test_head_mapping();
    test_grouped_numerics(4, 2, "GQA numerics: 4 query heads over 2 kv heads, causal");
    test_grouped_numerics(8, 1, "MQA numerics: 8 query heads over 1 kv head, causal");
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
