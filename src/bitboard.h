#pragma once

#include "move.h"
#include "types.h"

#include <bit>
#include <cstdint>

#if defined(__AVX2__) || defined(__AVX512F__) || defined(__BMI2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace QuantumOX::Bitboards {

extern uint8_t WIN_TABLE_3[512];
extern uint8_t WIN_TABLE_4[65536];
extern uint16_t THREAT_CELLS_3[512];
extern uint16_t THREAT_CELLS_4[65536];
extern uint8_t LINE_OCC_3[512];
extern uint8_t LINE_ONE_3[512];
extern uint8_t LINE_TWO_3[512];
extern uint8_t CELL_WEIGHT_3[512];
alignas(32) extern uint32_t WIN_MASKS_3[8];
alignas(32) extern uint32_t WIN_MASKS_4[16];
alignas(32) extern uint32_t WIN_MASKS_5[16];

extern Key ZOBRIST_CELL[2][MAX_CELLS];
extern Key ZOBRIST_TARGET[MAX_MINIBOARDS + 1];
extern Key ZOBRIST_SIDE;
extern Key ZOBRIST_GRID[6];

extern Move MC_TO_MOVE[6][MAX_MINIBOARDS][MAX_MINIBOARDS];
extern uint8_t MOVE_TO_MACRO[6][MAX_CELLS + 1];
extern uint8_t MOVE_TO_CELL[6][MAX_CELLS + 1];

void init();

inline int popcount(uint32_t x) {
    return std::popcount(x);
}

inline int lsb(uint32_t x) {
    return std::countr_zero(x);
}

inline int pop_lsb(uint32_t& x) {
    int idx = std::countr_zero(x);
    x &= x - 1;
    return idx;
}

inline int nth_bit(uint32_t mask, int n) {
#if defined(USE_PEXT) && defined(__BMI2__)
    return std::countr_zero(_pdep_u32(1u << n, mask));
#else
    while (n > 0) {
        mask &= mask - 1;
        --n;
    }
    return std::countr_zero(mask);
#endif
}

inline bool has_won_3(uint32_t mask) {
    return WIN_TABLE_3[mask & 0x1FFu] != 0;
}

inline bool has_won_4(uint32_t mask) {
    return WIN_TABLE_4[mask & 0xFFFFu] != 0;
}

inline bool has_won_5(uint32_t mask) {
#if defined(__AVX2__)
    __m256i v = _mm256_set1_epi32(static_cast<int>(mask));
    __m256i m0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(WIN_MASKS_5));
    __m256i m1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(WIN_MASKS_5 + 8));
    __m256i c0 = _mm256_cmpeq_epi32(_mm256_and_si256(v, m0), m0);
    __m256i c1 = _mm256_cmpeq_epi32(_mm256_and_si256(v, m1), m1);
    return _mm256_movemask_epi8(_mm256_or_si256(c0, c1)) != 0;
#elif defined(__SSE2__)
    __m128i v = _mm_set1_epi32(static_cast<int>(mask));
    __m128i m0 = _mm_load_si128(reinterpret_cast<const __m128i*>(WIN_MASKS_5));
    __m128i m1 = _mm_load_si128(reinterpret_cast<const __m128i*>(WIN_MASKS_5 + 4));
    __m128i m2 = _mm_load_si128(reinterpret_cast<const __m128i*>(WIN_MASKS_5 + 8));
    __m128i c0 = _mm_cmpeq_epi32(_mm_and_si128(v, m0), m0);
    __m128i c1 = _mm_cmpeq_epi32(_mm_and_si128(v, m1), m1);
    __m128i c2 = _mm_cmpeq_epi32(_mm_and_si128(v, m2), m2);
    return _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(c0, c1), c2)) != 0;
#elif defined(__ARM_NEON)
    uint32x4_t v = vdupq_n_u32(mask);
    uint32x4_t m0 = vld1q_u32(WIN_MASKS_5);
    uint32x4_t m1 = vld1q_u32(WIN_MASKS_5 + 4);
    uint32x4_t m2 = vld1q_u32(WIN_MASKS_5 + 8);
    uint32x4_t c0 = vceqq_u32(vandq_u32(v, m0), m0);
    uint32x4_t c1 = vceqq_u32(vandq_u32(v, m1), m1);
    uint32x4_t c2 = vceqq_u32(vandq_u32(v, m2), m2);
    uint32x4_t acc = vorrq_u32(vorrq_u32(c0, c1), c2);
    return vmaxvq_u32(acc) != 0;
#else
    for (int i = 0; i < 12; ++i) {
        if ((mask & WIN_MASKS_5[i]) == WIN_MASKS_5[i]) return true;
    }
    return false;
#endif
}

inline bool has_won(uint32_t mask, int n) {
    if (n == 3) return has_won_3(mask);
    if (n == 4) return has_won_4(mask);
    return has_won_5(mask);
}

inline uint32_t winning_cells(uint32_t own, uint32_t occ, uint32_t full_mask, int n) {
    uint32_t empty = (~occ) & full_mask;
    if (empty == 0u) return 0u;
    if (n == 3) return static_cast<uint32_t>(THREAT_CELLS_3[own & 0x1FFu]) & empty;
    if (n == 4) return static_cast<uint32_t>(THREAT_CELLS_4[own & 0xFFFFu]) & empty;
#if defined(__AVX2__)
    const __m256i vown = _mm256_set1_epi32(static_cast<int>(own));
    const __m256i vemp = _mm256_set1_epi32(static_cast<int>(empty));
    const __m256i vone = _mm256_set1_epi32(1);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i m0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(WIN_MASKS_5));
    const __m256i m1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(WIN_MASKS_5 + 8));
    const __m256i rem0 = _mm256_andnot_si256(vown, m0);
    const __m256i rem1 = _mm256_andnot_si256(vown, m1);
    const __m256i pow0 = _mm256_cmpeq_epi32(_mm256_and_si256(rem0, _mm256_sub_epi32(rem0, vone)), vzero);
    const __m256i pow1 = _mm256_cmpeq_epi32(_mm256_and_si256(rem1, _mm256_sub_epi32(rem1, vone)), vzero);
    const __m256i hit0 = _mm256_and_si256(_mm256_and_si256(rem0, pow0), vemp);
    const __m256i hit1 = _mm256_and_si256(_mm256_and_si256(rem1, pow1), vemp);
    const __m256i combined = _mm256_or_si256(hit0, hit1);
    __m128i lo = _mm256_castsi256_si128(combined);
    __m128i hi = _mm256_extracti128_si256(combined, 1);
    __m128i r = _mm_or_si128(lo, hi);
    r = _mm_or_si128(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_or_si128(r, _mm_shuffle_epi32(r, 0xB1));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(r));
#else
    uint32_t res = 0u;
    for (int i = 0; i < 12; ++i) {
        uint32_t lm = WIN_MASKS_5[i];
        uint32_t rem = lm & ~own;
        if (rem && (rem & (rem - 1u)) == 0u && (rem & empty)) {
            res |= rem;
        }
    }
    return res;
#endif
}

inline void compute_occupancy_all(const uint32_t* x, const uint32_t* o, uint32_t* occ) {
#if defined(__AVX2__)
    for (int i = 0; i < 32; i += 8) {
        __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(x + i));
        __m256i vo = _mm256_load_si256(reinterpret_cast<const __m256i*>(o + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(occ + i), _mm256_or_si256(vx, vo));
    }
#elif defined(__SSE2__)
    for (int i = 0; i < 32; i += 4) {
        __m128i vx = _mm_load_si128(reinterpret_cast<const __m128i*>(x + i));
        __m128i vo = _mm_load_si128(reinterpret_cast<const __m128i*>(o + i));
        _mm_store_si128(reinterpret_cast<__m128i*>(occ + i), _mm_or_si128(vx, vo));
    }
#elif defined(__ARM_NEON)
    for (int i = 0; i < 32; i += 4) {
        uint32x4_t vx = vld1q_u32(x + i);
        uint32x4_t vo = vld1q_u32(o + i);
        vst1q_u32(occ + i, vorrq_u32(vx, vo));
    }
#else
    for (int i = 0; i < 25; ++i) occ[i] = x[i] | o[i];
#endif
}

inline uint32_t open_boards_mask(uint32_t macro_closed, uint32_t full_mask) {
    return (~macro_closed) & full_mask;
}

}