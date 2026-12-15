// The 580's LDS: a bank model that runs on the host, and an activation tile staged through it.
//
// Why a model and not a measurement
// ---------------------------------
// The claim this file exists to check is arithmetic, not silicon: gfx803's local data share has 32
// banks of 4 bytes (`FeatureLDSBankCount32` in `docs/gcn4.md`), a wave is 64 lanes, so *any*
// 64-lane gather of distinct dwords is at best a two-way conflict -- and a stride that is a
// multiple of 32 dwords is far worse, because every lane then lands on the same bank. That is a
// statement about (lane, stride) and it can be computed exactly on the host. A bank index is
// `(byte_offset / 4) % 32`; the cost of a gather is the largest number of lanes sharing a bank.
//
// What a model cannot tell you is the *cycle count* per conflict on real hardware, or whether the
// compiler places the array where you asked. Those stay unmeasured, and the page says so. What it
// can tell you is that the padded stride is the right one and that the unpadded one is 8x worse --
// and that is the decision that had been asserted by comment until now.
//
// What gets staged
// ----------------
// A workgroup runs several waves, each on a different group of eight output rows, and every wave
// needs the *same* activation row. Staging it once in LDS turns `waves` global reads of the row
// into one. Only the int8 bytes are staged (eight dwords per block); the per-block scale is
// unpacked to a float in a second, small array, because the dot multiplies by it once per block
// and an fp16 conversion per read would cost more than the LDS slot.
//
// The stride question, answered by the model below
// ------------------------------------------------
// Lane `l` reads block `l`'s eight dwords at `l * stride + k`:
//
//   stride 8  -> bank = (8l + k) % 32, and 8l % 32 takes four values: **16-way conflict**
//   stride 9  -> bank = (9l + k) % 32, and 9 is coprime with 32: **two-way**, which is the floor
//   stride 1  -> the row is not block-major any more; it is the layout above without padding
//
// One dword of padding per block is the entire optimisation, and `piLdsConflictDegree` computes it
// rather than taking anyone's word for it.

#ifndef ROCMLITE_POLARIS_LDS_HPP
#define ROCMLITE_POLARIS_LDS_HPP

#include <cstdint>

#include "polaris_gemv.hpp"   // pulls in portable.hpp

namespace rocmlite {

/// Banks in the local data share, four bytes each, on every GCN part including gfx803.
constexpr int PG_LDS_BANKS = 32;

/// Dwords per block of int8 activations: 32 bytes.
constexpr int PG_ACT_DWORDS = PG_QK / 4;

/// The stride the tile uses: the block size plus one dword of padding.
constexpr int PG_ACT_STRIDE = PG_ACT_DWORDS + 1;

// The stride must be coprime with the bank count, so that `lane * stride` walks all 32 banks
// instead of cycling through the few that a power of two visits. Nine is coprime with 32; eight is
// the block size and divides it, which is exactly why the padding exists.
static_assert(PG_LDS_BANKS % PG_ACT_STRIDE != 0 && PG_ACT_STRIDE % PG_LDS_BANKS != 0,
              "the padded stride must be coprime with the bank count");
static_assert(PG_LDS_BANKS % PG_ACT_DWORDS == 0,
              "the unpadded block divides the bank count, which is the whole problem");

/// The bank a dword offset lands in.
inline int piLdsBank(int dword_offset)
{
    const int bank = dword_offset % PG_LDS_BANKS;
    return bank < 0 ? bank + PG_LDS_BANKS : bank;
}

/// The conflict degree of one 64-lane gather: the largest number of lanes that share a bank.
/// One is conflict-free; two is the floor for 64 lanes over 32 banks.
inline int piLdsConflictDegree(int lanes, int stride_dwords, int base_dwords)
{
    int counts[PG_LDS_BANKS] = {};
    for(int lane = 0; lane < lanes; ++lane)
        ++counts[piLdsBank(base_dwords + lane * stride_dwords)];
    int worst = 0;
    for(int bank = 0; bank < PG_LDS_BANKS; ++bank)
        worst = counts[bank] > worst ? counts[bank] : worst;
    return worst;
}

// --------------------------------------------------------------------------- staging

/// Stage one activation row into LDS. `bytes` holds `nblocks * stride` dwords and `scales` holds
/// `nblocks` floats. Called once per workgroup, before any wave reads it.
inline void piStageActivationsQ8_0(const piBlockQ8_0* act, int nblocks, uint32_t* bytes,
                                   int stride, float* scales)
{
    for(int b = 0; b < nblocks; ++b)
    {
        scales[b] = pgHalfToFloat(act[b].d);
        for(int k = 0; k < PG_ACT_DWORDS; ++k)
            bytes[b * stride + k] = pgLoad32(act[b].qs + 4 * k);
    }
}

/// Read one staged block back, for the check that the staging is a copy and not a transform.
inline void piUnstageActivationsQ8_0(const uint32_t* bytes, int nblocks, int stride,
                                     const float* scales, piBlockQ8_0* out)
{
    for(int b = 0; b < nblocks; ++b)
    {
        out[b].d = pgFloatToHalf(scales[b]);
        for(int k = 0; k < PG_ACT_DWORDS; ++k)
            __builtin_memcpy(out[b].qs + 4 * k, &bytes[b * stride + k], 4);
    }
}

/// One block dot from staged activations against an on-disk q4_0 weight block. Same arithmetic as
/// `piDotBlockQ4_0Q8_0`; what changes is where the activations come from.
ROCMLITE_PG_DEVICE int piStagedBlockDotQ4_0(const uint32_t* bytes, int b, int stride,
                                           const piBlockQ4_0& w)
{
    int acc = 0;
    for(int j = 0; j < 4; ++j)
    {
        const uint32_t w4 = pgLoad32(w.qs + 4 * j);
        acc = pi_dot_i8x4(pgLowNibblesAsI8(w4), bytes[b * stride + j], acc);
        acc = pi_dot_i8x4(pgHighNibblesAsI8(w4), bytes[b * stride + 4 + j], acc);
    }
    return acc;
}

/// Lane `lane`'s share of one output row, read out of LDS instead of global memory.
ROCMLITE_PG_DEVICE float piStagedGemvLaneQ4_0(const uint32_t* bytes, const float* scales,
                                             int stride, int nblocks, const piBlockQ4_0* row,
                                             int lane)
{
    float acc = 0.0f;
    for(int b = lane; b < nblocks; b += PG_WAVE)
        acc += pgHalfToFloat(row[b].d) * scales[b]
               * static_cast<float>(piStagedBlockDotQ4_0(bytes, b, stride, row[b]));
    return acc;
}

/// The staged row and the reduction: the device path end to end, with the activation read out of
/// LDS. On the host the reduction is a pass-through, as everywhere else in this kernel family.
ROCMLITE_PG_DEVICE float piStagedGemvRowQ4_0(const uint32_t* bytes, const float* scales,
                                             int stride, int nblocks, const piBlockQ4_0* row,
                                             int lane, float* scratch)
{
    return piWaveReduceLds(piStagedGemvLaneQ4_0(bytes, scales, stride, nblocks, row, lane), scratch,
                           lane);
}

}  // namespace rocmlite

#endif  // ROCMLITE_POLARIS_LDS_HPP
