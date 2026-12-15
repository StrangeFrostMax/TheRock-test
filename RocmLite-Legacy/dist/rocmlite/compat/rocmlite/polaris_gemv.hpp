// A quantised matvec that runs on gfx803, built out of the primitives in `packed_int.hpp`.
//
// One wave per output row, `PG_WAVE` = 64 lanes, lane `l` taking blocks `l, l+64, ...`. The
// reduction at the end is an LDS tree rather than a wave shuffle, because this repository's wave
// audit refuses width-dependent constructs in device code -- see the reduction section below for
// what that costs and why it is the right trade here.
//
// Why a matvec, and why packing
// -----------------------------
// The 580 has 36 CUs of wave64 VALU and 256 GB/s. Decoding a token one at a time is *bandwidth*
// bound on this part, not FLOP bound: four-bit weights at 2:1 packing are the way to move fewer
// bytes than the model has values, and the arithmetic is not what decides whether it is fast. So
// the kernel here is a GEMV -- one wave per output row, one pass over the row -- and the packing
// exists to halve the traffic, not to overlap multiplies the way it does on a part with a dot.
//
// Two weight layouts, deliberately
// --------------------------------
//   * `piBlockQ4_0` -- ggml's `block_q4_0`, the format on disk. Its nibbles are interleaved: byte
//     `j` holds element `j` in the low nibble and element `j + 16` in the high nibble. Fine as a
//     memory layout, bad as an arithmetic one: four elements of one 32-bit word are not four
//     consecutive weights, so `pi_dot_i4x8_i8x8` (eight *consecutive* nibbles by eight
//     consecutive int8) cannot consume it without a per-word shuffle.
//   * `piBlockI4_32` -- the same 32 weights with element 0..7 in word 0, and so on. That is what
//     the primitive wants, and `piRepackQ4_0ToI4_32` does the conversion **once at load**, not
//     per token. After that a 32-element block dot is four `pi_dot_i4x8_i8x8` -- 32
//     `v_mad_i32_i24` and no unpacking in the inner loop.
//
// Both routes are implemented and asserted equal on random data, because two independent paths to
// the same number is how a mistake in either of them gets caught.
//
// The repack is not free and is not pretending to be: packing eight nibbles out of eight bytes is
// a shift/or chain, about two instructions per element. That is why it belongs at load: it is paid
// once per weight, against a per-token inner loop that would otherwise pay it every time.
//
// (An earlier revision justified the chain by saying gfx803 has no `v_perm_b32`. It does -- the
// instruction is VI-era, `V_PERM_B32 : VOP3_Real_vi` in LLVM's table, and clang exposes
// `__builtin_amdgcn_perm`. The chain is still right, for a different reason: a *byte* permute
// cannot gather *nibbles*, so every byte here would still need a shift and a mask. `v_perm_b32`
// is worth having for byte-level repacking and is listed as unused in `docs/isa-inventory.md`,
// not used as an excuse.)
//
// Exactness and where rounding happens
// ------------------------------------
// Weights are integers in [-8, 7] and activations are int8, so a 32-element block dot fits easily
// in an int: at most 32 * 8 * 127 = 32512. The integer accumulation is therefore exact, both here
// and on the device, and the host check asserts that against a 64-bit reference exactly. The only
// rounding is the per-block product of the two fp16 scales and the final float add, and the check
// asserts that against a double reference with a stated tolerance rather than assuming it away.
//
// What is and is not verified
// ---------------------------
// Every function below compiles as plain C++ and is checked on the host against independently
// written double- and 64-bit-integer references (`tests/polaris_gemv_check.cpp`). The one thing a
// host check cannot reach is `piWaveReduceLds`'s tree, which exists only under HIPCC: the per-lane
// accumulation it reduces *is* checked, and the tree itself is not counted as verified anywhere.
//
// Compiles as plain C++ on the host and as device code inside HIP.

#ifndef ROCMLITE_POLARIS_GEMV_HPP
#define ROCMLITE_POLARIS_GEMV_HPP

#include <cstdint>
#include <cstring>

#include "portable.hpp"

#include "packed_int.hpp"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define ROCMLITE_PG_DEVICE __device__ __forceinline__
#else
#define ROCMLITE_PG_DEVICE inline
#endif

namespace rocmlite {

/// gfx803 is wave64. Stated once, because the row-per-wave mapping and every reduction below
/// depend on it and nothing reads it from the runtime.
constexpr int PG_WAVE = 64;

/// Elements per quantisation block, for both layouts. Matches ggml's `QK4_0`/`QK8_0`.
constexpr int PG_QK = 32;

/// ggml `block_q4_0`: fp16 scale, then 16 bytes of interleaved nibbles (18 bytes).
struct piBlockQ4_0
{
    uint16_t d;
    uint8_t  qs[PG_QK / 2];
};

/// ggml `block_q8_0`: fp16 scale, then 32 signed bytes (34 bytes). Activations are quantised into
/// this layout, so the activation stays in registers as int8 and never becomes fp32.
struct piBlockQ8_0
{
    uint16_t d;
    int8_t   qs[PG_QK];
};

/// The 4-bit layout the primitive wants: eight consecutive weights per 32-bit word, low field
/// first, two's complement in four bits (`0xF` is -1, not 15) -- the same contract `packed_int.hpp`
/// states for every packed field it defines.
// `#pragma pack` rather than `__attribute__((packed))`: MSVC has the pragma and not the attribute,
// and the size is contractual -- a repacked block is 18 bytes or the traffic argument is wrong.
#if defined(_MSC_VER)
#pragma pack(push, 1)
#endif
struct piBlockI4_32
{
    uint16_t d;
    uint32_t qs[PG_QK / 8];
}
#if defined(_MSC_VER)
;
#pragma pack(pop)
#else
__attribute__((packed));
#endif

static_assert(sizeof(piBlockQ4_0) == 18, "block_q4_0 is 2 + 16 bytes");
static_assert(sizeof(piBlockQ8_0) == 34, "block_q8_0 is 2 + 32 bytes");
static_assert(sizeof(piBlockI4_32) == 18, "the repacked block stays 18 bytes: the same traffic");

/// A 32-bit load that does not care about alignment and does not alias-violate: the quantised
/// blocks are byte arrays from a file, so they are at whatever offset the format put them -- and
/// `piBlockI4_32` is packed to 18 bytes, so only every other block starts on a dword boundary.
/// gfx803 has no penalty for an unaligned dword load; the cost of padding the block to 20 bytes
/// instead would be 11% more traffic on the only thing this kernel is bound by.
ROCMLITE_PG_DEVICE uint32_t pgLoad32(const void* p)
{
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));   // one load on the device, no alias violation on either
    return v;
}

// --------------------------------------------------------------------------- fp16 scale

/// gfx803 has no `v_cvt_f32_f16` and no packed fp16, so the block scale is converted with shifts.
/// Exact for every value the format can hold, including subnormals, and the check asserts that
/// against a reference over the whole exponent range rather than over the range a quantiser
/// happens to produce.
ROCMLITE_PG_DEVICE float pgHalfToFloat(uint16_t h)
{
    const unsigned sign = static_cast<unsigned>((h >> 15) & 1u);
    const unsigned exp  = static_cast<unsigned>((h >> 10) & 0x1Fu);
    const unsigned mant = static_cast<unsigned>(h & 0x3FFu);
    float          v;
    if(exp == 0)
        v = static_cast<float>(mant) * 5.9604644775390625e-08f;   // subnormal: 2^-24 steps
    else if(exp == 0x1F)
        v = mant == 0 ? 1.0f / 0.0f : 0.0f / 0.0f;
    else
    {
        // 2^(exp-15) * (1 + mant/1024), assembled so nothing rounds before the last multiply.
        const float scale = static_cast<float>(1u << (exp - 1)) * 6.103515625e-05f;   // 2^-14
        v = scale * (1.0f + static_cast<float>(mant) / 1024.0f);
    }
    return sign ? -v : v;
}

/// Round-to-nearest-even, which is what a stored scale must be able to reproduce bit-exactly.
ROCMLITE_PG_DEVICE uint16_t pgFloatToHalf(float f)
{
    union
    {
        float    f;
        uint32_t u;
    } bits;
    bits.f = f;
    const uint32_t sign = (bits.u >> 16) & 0x8000u;
    const uint32_t bexp = (bits.u >> 23) & 0xFFu;
    const int32_t  exp  = static_cast<int32_t>(bexp) - 127;
    const uint32_t mant = bits.u & 0x7FFFFFu;
    if(bexp == 0xFFu)                                        // inf / nan
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if(exp > 15)                                             // overflow clamps, it does not wrap
        return static_cast<uint16_t>(sign | 0x7C00u);
    if(exp < -24)                                            // below the smallest subnormal
        return static_cast<uint16_t>(sign);
    if(exp < -14)
    {
        const uint32_t shift   = static_cast<uint32_t>(-14 - exp);
        const uint32_t full    = mant | 0x800000u;
        uint32_t       out     = full >> (13 + shift);
        const uint32_t rem     = full & ((1u << (13 + shift)) - 1u);
        const uint32_t halfway = 1u << (12 + shift);
        if(rem > halfway || (rem == halfway && (out & 1u)))
            ++out;
        return static_cast<uint16_t>(sign | out);
    }
    uint32_t out = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if(rem > 0x1000u || (rem == 0x1000u && (out & 1u)))
        ++out;                                               // may carry into the exponent: correct
    return static_cast<uint16_t>(sign | (out & 0x7FFFu));
}

// --------------------------------------------------------------------------- load / repack

/// Four nibbles (`v` masked with `0x0F0F0F0F`) to four *signed bytes*, one per byte of the dword.
///
/// Two things happen here, and both are the kind of thing that is wrong by a constant if done
/// from memory rather than from the format:
///
///   * `block_q4_0`'s nibble is *biased*: the pattern `n` stands for the value `n - 8`. In a
///     four-bit two's complement field that same value has the pattern `n ^ 8`, so the XOR is the
///     rebase, and it is its own inverse.
///   * the field has to become a *byte* of an int8, which means the four-bit sign has to be
///     extended to all eight bits: for a negative field the byte is `0xF0 | pattern`, for a
///     non-negative one it is the pattern alone. Done as an OR with a mask built from bit 3, so
///     that nothing carries across the byte boundary -- an add of `0xF8` per byte would, and every
///     field holding a value of 8 or more would borrow from its neighbour.
///
/// The bit that says "negative" is bit 3 of the *biased* nibble, which is clear. Read after the
/// XOR it would be set, so the mask has to be taken from `v`, not from `pattern`.
///
/// Four instructions per four elements on gfx803 (`v_xor`, `v_and`, `v_lshrrev`, `v_mul_u32`, or
/// `v_add_u32`/`v_lshlrev` in place of the multiply), and after it the bytes are ready for
/// `pi_dot_i8x4` with no further shift or mask.
ROCMLITE_PG_DEVICE uint32_t pgNibbleBytesAsI8(uint32_t v)
{
    const uint32_t pattern = v ^ 0x08080808u;                   // 4-bit two's complement
    // The bias is what makes this the *inverted* test: the field is negative when bias-nibble < 8,
    // i.e. when bit 3 is clear. Testing bit 3 for a set value would be testing two's complement,
    // which is what the XOR above just produced -- the two conventions differ by exactly that bit.
    const uint32_t negmask = ((~v >> 3) & 0x01010101u) * 0xF0u;  // 0xF0 where the field is negative
    return pattern | negmask;
}

/// The low nibble of each byte, as four int8 values in one dword.
ROCMLITE_PG_DEVICE uint32_t pgLowNibblesAsI8(uint32_t w)
{
    return pgNibbleBytesAsI8(w & 0x0F0F0F0Fu);
}

/// The high nibble of each byte, the same rebase.
ROCMLITE_PG_DEVICE uint32_t pgHighNibblesAsI8(uint32_t w)
{
    return pgNibbleBytesAsI8((w >> 4) & 0x0F0F0F0Fu);
}

/// Eight consecutive nibbles out of eight bytes, one plane at a time. `hi == 0` takes the low
/// nibble of each of `q[0..7]`, `hi == 1` the high nibble.
///
/// The `+ 8` is the one subtle part of the repack, and it is a difference of *convention*, not of
/// arithmetic: `block_q4_0` stores an unsigned nibble biased by 8 (0 means -8, 15 means +7), while
/// `pi_unpack_i4x8` -- like the hardware -- reads a four-bit field as two's complement. Rebasing
/// one to the other is a XOR with 8 -- its own inverse, so the same expression converts back. Getting this wrong is invisible in a round trip and wrong by exactly 8 per element in
/// every dot, which is why the check compares against the dequantised reference rather than
/// against `piRepackI4_32ToQ4_0`.
///
/// The shift/or chain is the honest cost of the repack: it gathers *nibbles* out of eight bytes,
/// and no byte-permute instruction -- `v_perm_b32` included, which this card does have -- can do
/// that. See the note at the top of this file.
ROCMLITE_PG_DEVICE uint32_t pgPack8Nibbles(const uint8_t* q, int hi)
{
    uint32_t out = 0;
    for(int i = 0; i < 8; ++i)
    {
        const uint32_t raw = hi ? static_cast<uint32_t>(q[i] >> 4) : (q[i] & 0x0Fu);
        const uint32_t v   = raw ^ 8u;                // biased -> two's complement, in four bits
        out |= v << (4 * i);
    }
    return out;
}

/// q4_0's interleaved nibbles to the primitive's consecutive layout, block by block. Load-time
/// only. Word `k` of the destination holds elements `8k .. 8k+7`; the source supplies elements
/// 0..15 as low nibbles of bytes 0..15 and 16..31 as high nibbles of the same bytes.
ROCMLITE_PG_DEVICE void piRepackQ4_0ToI4_32(const piBlockQ4_0* src, piBlockI4_32* dst, int nblocks)
{
    for(int b = 0; b < nblocks; ++b)
    {
        dst[b].d     = src[b].d;
        dst[b].qs[0] = pgPack8Nibbles(src[b].qs + 0, 0);    // elements  0.. 7
        dst[b].qs[1] = pgPack8Nibbles(src[b].qs + 8, 0);    // elements  8..15
        dst[b].qs[2] = pgPack8Nibbles(src[b].qs + 0, 1);    // elements 16..23
        dst[b].qs[3] = pgPack8Nibbles(src[b].qs + 8, 1);    // elements 24..31
    }
}

/// The inverse, for checking the repack rather than for running with it.
ROCMLITE_PG_DEVICE void piRepackI4_32ToQ4_0(const piBlockI4_32* src, piBlockQ4_0* dst, int nblocks)
{
    for(int b = 0; b < nblocks; ++b)
    {
        dst[b].d = src[b].d;
        for(int byte = 0; byte < PG_QK / 2; ++byte)
        {
            const int      lo_word = byte / 8;             // elements 8*lo_word ..
            const int      hi_word = 2 + byte / 8;         // elements 16 + 8*.. 
            const int      sh      = 4 * (byte % 8);
            // The same XOR as the forward direction: rebasing biased to two's complement is its
            // own inverse, and a round trip that forgot it would pass a "did it change?" test
            // while being wrong by 8 in every field.
            const uint32_t lo      = ((src[b].qs[lo_word] >> sh) & 0xFu) ^ 8u;
            const uint32_t hi      = ((src[b].qs[hi_word] >> sh) & 0xFu) ^ 8u;
            dst[b].qs[byte] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// --------------------------------------------------------------------------- block dots

/// One 32-element block, unpack-first: the on-disk layout, no repack. Four `pi_dot_i8x4` per
/// plane pair, i.e. 32 multiplies for 32 products -- this is the route that exists so that a
/// caller who cannot repack still gets an exact answer.
ROCMLITE_PG_DEVICE int piDotBlockQ4_0Q8_0(const piBlockQ4_0& w, const piBlockQ8_0& a)
{
    int acc = 0;
    for(int j = 0; j < 4; ++j)
    {
        const uint32_t w4 = pgLoad32(w.qs + 4 * j);
        acc = pi_dot_i8x4(pgLowNibblesAsI8(w4), pgLoad32(a.qs + 4 * j), acc);
        acc = pi_dot_i8x4(pgHighNibblesAsI8(w4), pgLoad32(a.qs + 16 + 4 * j), acc);
    }
    return acc;
}

/// One 32-element block in the repacked layout: four `pi_dot_i4x8_i8x8_best`, eight products each.
/// On gfx803 that is four eight-mad sequences with no unpacking in the loop -- which is the whole
/// point of the load-time repack. On gfx1031 the same call becomes four widenings and eight
/// `v_dot4_i32_i8`: fewer instructions, more of them unpacking. Same integer result either way, and
/// both paths are asserted equal in `tests/packed_int_check.cpp`.
ROCMLITE_PG_DEVICE int piDotBlockI4_32Q8_0(const piBlockI4_32& w, const piBlockQ8_0& a)
{
    int acc = 0;
    for(int j = 0; j < 4; ++j)
        acc = pi_dot_i4x8_i8x8_best(w.qs[j], pgLoad32(a.qs + 8 * j), pgLoad32(a.qs + 8 * j + 4),
                                    acc);
    return acc;
}

/// Blocks per lane at a wave stride: lane `lane` takes blocks `lane, lane+64, ...`. Nothing here
/// depends on which quantised layout is used, so both rows share it.
ROCMLITE_PG_DEVICE int pgBlocksForLane(int nblocks, int lane)
{
    return nblocks <= lane ? 0 : (nblocks - lane + PG_WAVE - 1) / PG_WAVE;
}

// --------------------------------------------------------------------------- activation

/// Quantise one block of fp32 activations to int8 with a shared fp16 scale: `d = max|x| / 127`,
/// stored rounded, and the *stored* value is what the inverse uses, so dequantising with the
/// block's own scale reproduces the bytes the dot multiplies. Writing it the other way round --
/// dividing by the unrounded scale and storing a rounded one -- makes every reconstruction
/// slightly wrong in a way that is invisible until someone compares a kernel against a model.
///
/// Returns the scale it stored.
ROCMLITE_PG_DEVICE float piQuantiseActivationsQ8_0(const float* x, piBlockQ8_0* out)
{
    float amax = 0.0f;
    for(int i = 0; i < PG_QK; ++i)
    {
        const float a = x[i] < 0.0f ? -x[i] : x[i];
        amax          = a > amax ? a : amax;
    }
    if(amax == 0.0f)
    {
        out->d = pgFloatToHalf(0.0f);
        for(int i = 0; i < PG_QK; ++i)
            out->qs[i] = 0;
        return 0.0f;
    }
    const float    d      = pgHalfToFloat(pgFloatToHalf(amax / 127.0f));
    const float    inv    = 1.0f / d;
    out->d                = pgFloatToHalf(d);
    for(int i = 0; i < PG_QK; ++i)
    {
        // Round half away from zero, then clamp: 127 is the widest magnitude an int8 holds and
        // rounding max|x|/d can land one past it.
        const float v = x[i] * inv;
        int         q = static_cast<int>(v < 0.0f ? v - 0.5f : v + 0.5f);
        q             = q > 127 ? 127 : (q < -127 ? -127 : q);
        out->qs[i]    = static_cast<int8_t>(q);
    }
    return out->d;
}

/// Quantise `n` activations, `n` a multiple of 32.
ROCMLITE_PG_DEVICE void piQuantiseRowQ8_0(const float* x, piBlockQ8_0* out, int n)
{
    for(int b = 0; b < n / PG_QK; ++b)
        piQuantiseActivationsQ8_0(x + b * PG_QK, out + b);
}

// --------------------------------------------------------------------------- wave GEMV

// --------------------------------------------------------------------------- wave reduction
//
// Through LDS, not through shuffles, and that is a deliberate constraint rather than a
// preference. `wave_audit.py` refuses `__shfl_*`, `__ballot` and `warpSize` in device sources,
// because those are exactly the constructs that silently change meaning between a 64-lane and a
// 32-lane part -- and this repository generates code for both. A shuffle-based reduction is
// faster, and it is what a gfx803-only build should use; it is recorded in
// `docs/polaris-int.md` as the open item rather than smuggled in behind a width that only one
// card in the tree has.
//
// The price is honest and worth stating: six `s_barrier`s per row, one per halving, and a barrier
// is a workgroup-wide operation. On a kernel whose row is a few hundred instructions that is
// affordable; on a short row it would not be. `scratch` must be at least PG_WAVE floats (or
// unsigneds) *per wave in the workgroup*, and the caller passes the wave's own slice.
//
// What is verified, and what is not: the halving, its order, the lane predicate and the slot each
// step touches are all executed on the host, lane by lane, through `piWaveReduceWave` -- the same
// step function and the same offset table the device path uses. The one thing a host cannot model
// is a *missing* barrier, because sequencing hides races; that is asserted from the source. The
// barrier itself is one intrinsic whose contract is "every workitem in the block has reached this
// point", and no host model can test the hardware for honouring it.

//: The tree's offsets, largest first. One table, three users: the device loop, the host driver
//: below, and the check that asserts the order. A magic 32 in the loop body would let the table
//: and the code disagree while both looked right.
constexpr int PG_REDUCE_STEPS           = 6;
constexpr int PG_REDUCE_OFFSETS[PG_REDUCE_STEPS] = {32, 16, 8, 4, 2, 1};

static_assert(PG_REDUCE_OFFSETS[0] == PG_WAVE / 2, "the tree starts at half the wave");
static_assert(PG_REDUCE_OFFSETS[PG_REDUCE_STEPS - 1] == 1, "the tree ends at one lane");

/// One halving of the tree, as every lane performs it: the lanes below `off` add the partner lane's
/// partial. Split out of the driver so that the host can run the *same* step for all 64 lanes in
/// order and get the wave's answer -- see `piWaveReduceWave` below.
ROCMLITE_PG_DEVICE void piWaveReduceStepF(float* scratch, int lane, int off)
{
    if(lane < off)
        scratch[lane] += scratch[lane + off];
}

ROCMLITE_PG_DEVICE void piWaveReduceStepU(unsigned* scratch, int lane, int off)
{
    if(lane < off)
        scratch[lane] += scratch[lane + off];
}

/// The barrier, named. On the device it is `__syncthreads()`; on the host there is exactly one
/// thread and sequencing *is* the barrier, so it compiles to nothing. That is the whole of the
/// difference between the two builds -- every step, every offset and the final read are the same
/// source, and the check below drives them.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define ROCMLITE_PG_BARRIER() __syncthreads()
#else
#define ROCMLITE_PG_BARRIER() ((void)0)
#endif

ROCMLITE_PG_DEVICE float piWaveReduceLds(float acc, float* scratch, int lane)
{
    if(scratch == nullptr)
        return acc;                          // no LDS: the caller has the partial, not a wave
    scratch[lane] = acc;
    for(int k = 0; k < PG_REDUCE_STEPS; ++k)
    {
        ROCMLITE_PG_BARRIER();               // the previous halving's writes are visible
        piWaveReduceStepF(scratch, lane, PG_REDUCE_OFFSETS[k]);
    }
    ROCMLITE_PG_BARRIER();
    return scratch[0];
}

ROCMLITE_PG_DEVICE unsigned piWaveReduceLdsU(unsigned acc, unsigned* scratch, int lane)
{
    if(scratch == nullptr)
        return acc;
    scratch[lane] = acc;
    for(int k = 0; k < PG_REDUCE_STEPS; ++k)
    {
        ROCMLITE_PG_BARRIER();
        piWaveReduceStepU(scratch, lane, PG_REDUCE_OFFSETS[k]);
    }
    ROCMLITE_PG_BARRIER();
    return scratch[0];
}

/// The same wave, on the host: all 64 lanes, every step, in the order the device runs them.
///
/// This is not a second implementation of the tree -- it calls the same `piWaveReduceStepF` over
/// the same offset table. What it *does* differently is fan the lanes out in a loop instead of
/// running them concurrently, which is a faithful model: the tree is barrier-synchronous, each
/// step writes only lanes below `off` and reads only lanes at or above it, so no two lanes in a
/// step ever touch the same slot and the sequential order is one of the legal interleavings. What
/// it cannot model is a kernel that *omits* a barrier -- sequencing would hide the race -- so the
/// barrier's presence is asserted from the source instead (`tests/test_polaris.py`).
inline float piWaveReduceWave(const float* partials)
{
    float scratch[PG_WAVE];
    for(int lane = 0; lane < PG_WAVE; ++lane)
        scratch[lane] = partials[lane];
    for(int k = 0; k < PG_REDUCE_STEPS; ++k)
        for(int lane = 0; lane < PG_WAVE; ++lane)
            piWaveReduceStepF(scratch, lane, PG_REDUCE_OFFSETS[k]);
    return scratch[0];
}

inline unsigned piWaveReduceWaveU(const unsigned* partials)
{
    unsigned scratch[PG_WAVE];
    for(int lane = 0; lane < PG_WAVE; ++lane)
        scratch[lane] = partials[lane];
    for(int k = 0; k < PG_REDUCE_STEPS; ++k)
        for(int lane = 0; lane < PG_WAVE; ++lane)
            piWaveReduceStepU(scratch, lane, PG_REDUCE_OFFSETS[k]);
    return scratch[0];
}

/// Lane `lane`'s share of one output row: blocks `lane, lane+64, ...`, each contributing
/// `d_w * d_a * int_dot`. The scaled contribution is a float and that is where rounding happens;
/// the int dot inside each block is exact.
ROCMLITE_PG_DEVICE float piGemvLaneQ4_0(const piBlockQ4_0* row, const piBlockQ8_0* act, int nblocks,
                                       int lane)
{
    float acc = 0.0f;
    for(int b = lane; b < nblocks; b += PG_WAVE)
        acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
               * static_cast<float>(piDotBlockQ4_0Q8_0(row[b], act[b]));
    return acc;
}

/// The same row through the repacked layout.
ROCMLITE_PG_DEVICE float piGemvLaneI4_32(const piBlockI4_32* row, const piBlockQ8_0* act,
                                         int nblocks, int lane)
{
    float acc = 0.0f;
    for(int b = lane; b < nblocks; b += PG_WAVE)
        acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
               * static_cast<float>(piDotBlockI4_32Q8_0(row[b], act[b]));
    return acc;
}

/// One output row, as the wave computes it: the per-lane partial and the reduction. On the device
/// every lane of the wave ends with the same value and lane 0 stores it; on the host this returns
/// the lane's partial, which is what the check sums.
ROCMLITE_PG_DEVICE float piGemvRowQ4_0(const piBlockQ4_0* row, const piBlockQ8_0* act, int nblocks,
                                       int lane, float* scratch)
{
    return piWaveReduceLds(piGemvLaneQ4_0(row, act, nblocks, lane), scratch, lane);
}

ROCMLITE_PG_DEVICE float piGemvRowI4_32(const piBlockI4_32* row, const piBlockQ8_0* act,
                                        int nblocks, int lane, float* scratch)
{
    return piWaveReduceLds(piGemvLaneI4_32(row, act, nblocks, lane), scratch, lane);
}

// --------------------------------------------------------------------------- epilogue

/// SiLU, written out: `x / (1 + e^-x)`. The point of having it here rather than after the kernel
/// is that the accumulator never goes to memory: a wave computes a row, applies this to the
/// reduced value and stores once. On a bandwidth-bound part that saves one round trip of the
/// output vector -- which is a small win, and is included because the machinery is free. Fusing a
/// down-projection with its residual is the fusion that would matter, and is not implemented.
ROCMLITE_PG_DEVICE float piSilu(float x)
{
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return x / (1.0f + expf(-x));
#else
    return x / (1.0f + static_cast<float>(__builtin_expf(-x)));
#endif
}

ROCMLITE_PG_DEVICE float piGemvRowSiluQ4_0(const piBlockQ4_0* row, const piBlockQ8_0* act,
                                           int nblocks, int lane, float* scratch)
{
    return piSilu(piGemvRowQ4_0(row, act, nblocks, lane, scratch));
}

// --------------------------------------------------------------------------- retrieval

/// The `v_sad_u8` kernel: L1 distance between one database row and one query, lane-strided over
/// dwords. This is their avenue F, and it is here because a dot instruction cannot compute a
/// distance -- the 580 computes 4 byte-distances per instruction with `v_sad_u8`, and no part in
/// this edition does better than 4 for L1.
ROCMLITE_PG_DEVICE unsigned piSadLaneRow(const uint8_t* db, const uint8_t* query, int nbytes,
                                         int lane)
{
    const int ndwords = nbytes / 4;
    unsigned  acc     = 0;
    for(int i = lane; i < ndwords; i += PG_WAVE)
        acc = pi_sad_u8x4(pgLoad32(db + 4 * i), pgLoad32(query + 4 * i), acc);
    return acc;
}

/// The whole row: the lanes' partials and the wave reduction, exactly as the GEMV above.
ROCMLITE_PG_DEVICE unsigned piSadRowQ8(const uint8_t* db, const uint8_t* query, int nbytes,
                                       int lane, unsigned* scratch)
{
    return piWaveReduceLdsU(piSadLaneRow(db, query, nbytes, lane), scratch, lane);
}

/// Scores every row. A host loop over the kernel above, so the sequence a launcher would produce
/// is the sequence the check tests -- no vectorisation, no threads, no pretence of measuring.
inline void piSadScoreAll(const uint8_t* db, int nrows, int nbytes, const uint8_t* query,
                          unsigned* scores)
{
    for(int r = 0; r < nrows; ++r)
    {
        unsigned acc = 0;
        for(int lane = 0; lane < PG_WAVE; ++lane)
            acc += piSadRowQ8(db + static_cast<size_t>(r) * nbytes, query, nbytes, lane, nullptr);
        scores[r] = acc;
    }
}

/// The `k` smallest scores in ascending order (ties by index, so the result is deterministic). A
/// selection pass rather than a kernel: the scoring is the part that maps to the hardware, and
/// keeping the sort off the device is what makes the check able to state an expected order.
inline void piTopKSmallest(const unsigned* scores, int nrows, int k, int* out_idx,
                           unsigned* out_score)
{
    for(int i = 0; i < k; ++i)
    {
        out_idx[i]   = -1;
        out_score[i] = 0xFFFFFFFFu;
    }
    for(int r = 0; r < nrows; ++r)
    {
        int slot = k;
        for(int i = 0; i < k; ++i)
        {
            if(scores[r] < out_score[i] || (scores[r] == out_score[i] && r < out_idx[i]))
            {
                slot = i;
                break;
            }
        }
        if(slot < k)
        {
            for(int i = k - 1; i > slot; --i)
            {
                out_idx[i]   = out_idx[i - 1];
                out_score[i] = out_score[i - 1];
            }
            out_idx[slot]   = r;
            out_score[slot] = scores[r];
        }
    }
}

}  // namespace rocmlite

#endif  // ROCMLITE_POLARIS_GEMV_HPP
