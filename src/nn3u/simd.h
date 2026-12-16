#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace QuantumOX::NN3U::SIMD {

inline void prefetch_t0(const void* ptr) {
#if defined(__AVX2__) || defined(__SSE__)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

#if defined(__AVX2__)
inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
    return _mm_cvtsi128_si32(sum);
}

inline __m128i hsum_4x256_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i h01 = _mm256_hadd_epi32(a0, a1);
    __m256i h23 = _mm256_hadd_epi32(a2, a3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    __m128i lo = _mm256_castsi256_si128(h0123);
    __m128i hi = _mm256_extracti128_si256(h0123, 1);
    return _mm_add_epi32(lo, hi);
}
#endif

inline void accumulate_ft(const int16_t* ft_weight,
                          const int16_t* ft_bias,
                          int ft_dim,
                          int ft_stride,
                          int primary_dim,
                          const int32_t* feats,
                          int feat_count,
                          int32_t* acc) {
#if defined(__AVX512F__)
    int j = 0;
    for (; j + 128 <= ft_dim; j += 128) {
        __m512i a0 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 0)));
        __m512i a1 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 16)));
        __m512i a2 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 32)));
        __m512i a3 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 48)));
        __m512i a4 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 64)));
        __m512i a5 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 80)));
        __m512i a6 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 96)));
        __m512i a7 = _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(ft_bias + j + 112)));
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
            if (f + 1 < feat_count) {
                int nidx = feats[f + 1];
                if (static_cast<unsigned>(nidx) < static_cast<unsigned>(primary_dim)) {
                    prefetch_t0(ft_weight + static_cast<size_t>(nidx) * ft_stride + j);
                }
            }
            const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride + j;
            a0 = _mm512_add_epi32(a0, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 0))));
            a1 = _mm512_add_epi32(a1, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16))));
            a2 = _mm512_add_epi32(a2, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32))));
            a3 = _mm512_add_epi32(a3, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48))));
            a4 = _mm512_add_epi32(a4, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 64))));
            a5 = _mm512_add_epi32(a5, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 80))));
            a6 = _mm512_add_epi32(a6, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 96))));
            a7 = _mm512_add_epi32(a7, _mm512_cvtepi16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 112))));
        }
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 0), a0);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 16), a1);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 32), a2);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 48), a3);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 64), a4);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 80), a5);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 96), a6);
        _mm512_store_si512(reinterpret_cast<__m512i*>(acc + j + 112), a7);
    }
    for (; j < ft_dim; ++j) {
        int32_t sum = ft_bias[j];
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) < static_cast<unsigned>(primary_dim)) {
                sum += ft_weight[static_cast<size_t>(idx) * ft_stride + j];
            }
        }
        acc[j] = sum;
    }
#elif defined(__AVX2__)
    int j = 0;
    for (; j + 64 <= ft_dim; j += 64) {
        __m256i a0 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 0)));
        __m256i a1 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 8)));
        __m256i a2 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 16)));
        __m256i a3 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 24)));
        __m256i a4 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 32)));
        __m256i a5 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 40)));
        __m256i a6 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 48)));
        __m256i a7 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 56)));
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
            if (f + 1 < feat_count) {
                int nidx = feats[f + 1];
                if (static_cast<unsigned>(nidx) < static_cast<unsigned>(primary_dim)) {
                    prefetch_t0(ft_weight + static_cast<size_t>(nidx) * ft_stride + j);
                }
            }
            const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride + j;
            a0 = _mm256_add_epi32(a0, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 0))));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 8))));
            a2 = _mm256_add_epi32(a2, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 16))));
            a3 = _mm256_add_epi32(a3, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 24))));
            a4 = _mm256_add_epi32(a4, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 32))));
            a5 = _mm256_add_epi32(a5, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 40))));
            a6 = _mm256_add_epi32(a6, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 48))));
            a7 = _mm256_add_epi32(a7, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 56))));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 0), a0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 8), a1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 16), a2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 24), a3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 32), a4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 40), a5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 48), a6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 56), a7);
    }
    for (; j + 16 <= ft_dim; j += 16) {
        __m256i a0 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 0)));
        __m256i a1 = _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 8)));
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
            const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride + j;
            a0 = _mm256_add_epi32(a0, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 0))));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(row + 8))));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 0), a0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 8), a1);
    }
    for (; j < ft_dim; ++j) {
        int32_t sum = ft_bias[j];
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) < static_cast<unsigned>(primary_dim)) {
                sum += ft_weight[static_cast<size_t>(idx) * ft_stride + j];
            }
        }
        acc[j] = sum;
    }
#elif defined(__ARM_NEON)
    int j = 0;
    for (; j + 32 <= ft_dim; j += 32) {
        int32x4_t a0 = vmovl_s16(vld1_s16(ft_bias + j + 0));
        int32x4_t a1 = vmovl_s16(vld1_s16(ft_bias + j + 4));
        int32x4_t a2 = vmovl_s16(vld1_s16(ft_bias + j + 8));
        int32x4_t a3 = vmovl_s16(vld1_s16(ft_bias + j + 12));
        int32x4_t a4 = vmovl_s16(vld1_s16(ft_bias + j + 16));
        int32x4_t a5 = vmovl_s16(vld1_s16(ft_bias + j + 20));
        int32x4_t a6 = vmovl_s16(vld1_s16(ft_bias + j + 24));
        int32x4_t a7 = vmovl_s16(vld1_s16(ft_bias + j + 28));
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
            const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride + j;
            a0 = vaddw_s16(a0, vld1_s16(row + 0));
            a1 = vaddw_s16(a1, vld1_s16(row + 4));
            a2 = vaddw_s16(a2, vld1_s16(row + 8));
            a3 = vaddw_s16(a3, vld1_s16(row + 12));
            a4 = vaddw_s16(a4, vld1_s16(row + 16));
            a5 = vaddw_s16(a5, vld1_s16(row + 20));
            a6 = vaddw_s16(a6, vld1_s16(row + 24));
            a7 = vaddw_s16(a7, vld1_s16(row + 28));
        }
        vst1q_s32(acc + j + 0, a0);
        vst1q_s32(acc + j + 4, a1);
        vst1q_s32(acc + j + 8, a2);
        vst1q_s32(acc + j + 12, a3);
        vst1q_s32(acc + j + 16, a4);
        vst1q_s32(acc + j + 20, a5);
        vst1q_s32(acc + j + 24, a6);
        vst1q_s32(acc + j + 28, a7);
    }
    for (; j < ft_dim; ++j) {
        int32_t sum = ft_bias[j];
        for (int f = 0; f < feat_count; ++f) {
            int idx = feats[f];
            if (static_cast<unsigned>(idx) < static_cast<unsigned>(primary_dim)) {
                sum += ft_weight[static_cast<size_t>(idx) * ft_stride + j];
            }
        }
        acc[j] = sum;
    }
#else
    for (int j = 0; j < ft_dim; ++j) acc[j] = ft_bias[j];
    for (int f = 0; f < feat_count; ++f) {
        int idx = feats[f];
        if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
        const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride;
        for (int j = 0; j < ft_dim; ++j) acc[j] += row[j];
    }
#endif
}

inline int activate_screlu_255_vec(const int32_t* src, int16_t* dst, int n) {
#if defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vqa = _mm256_set1_epi32(255);
    const __m256i vmul = _mm256_set1_epi32(32897);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 8));
        x0 = _mm256_min_epi32(_mm256_max_epi32(x0, vzero), vqa);
        x1 = _mm256_min_epi32(_mm256_max_epi32(x1, vzero), vqa);
        x0 = _mm256_mullo_epi32(x0, x0);
        x1 = _mm256_mullo_epi32(x1, x1);
        x0 = _mm256_srli_epi32(_mm256_mullo_epi32(x0, vmul), 23);
        x1 = _mm256_srli_epi32(_mm256_mullo_epi32(x1, vmul), 23);
        __m256i packed = _mm256_packs_epi32(x0, x1);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
    }
    return i;
#elif defined(__ARM_NEON)
    const int32x4_t vzero = vdupq_n_s32(0);
    const int32x4_t vqa = vdupq_n_s32(255);
    const int32x4_t vmul = vdupq_n_s32(32897);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int32x4_t x0 = vminq_s32(vmaxq_s32(vld1q_s32(src + i), vzero), vqa);
        int32x4_t x1 = vminq_s32(vmaxq_s32(vld1q_s32(src + i + 4), vzero), vqa);
        x0 = vshrq_n_s32(vmulq_s32(vmulq_s32(x0, x0), vmul), 23);
        x1 = vshrq_n_s32(vmulq_s32(vmulq_s32(x1, x1), vmul), 23);
        vst1q_s16(dst + i, vcombine_s16(vqmovn_s32(x0), vqmovn_s32(x1)));
    }
    return i;
#else
    (void)src;
    (void)dst;
    (void)n;
    return 0;
#endif
}

inline int32_t linear_dot(const int16_t* weights, const int16_t* input, int in_dim, int in_stride, int32_t bias) {
#if defined(__AVX2__)
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= in_stride; i += 32) {
        __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
        __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i + 16));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i))));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i + 16))));
    }
    for (; i + 16 <= in_stride; i += 16) {
        __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i))));
    }
    (void)in_dim;
    return hsum256_epi32(_mm256_add_epi32(acc0, acc1)) + bias;
#elif defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 8 <= in_stride; i += 8) {
        int16x8_t x = vld1q_s16(input + i);
        int16x8_t w = vld1q_s16(weights + i);
        acc = vmlal_s16(acc, vget_low_s16(x), vget_low_s16(w));
        acc = vmlal_s16(acc, vget_high_s16(x), vget_high_s16(w));
    }
    (void)in_dim;
    return vaddvq_s32(acc) + bias;
#else
    int32_t s = bias;
    for (int i = 0; i < in_dim; ++i) {
        s += static_cast<int32_t>(weights[i]) * static_cast<int32_t>(input[i]);
    }
    (void)in_stride;
    return s;
#endif
}

template <typename ActFn>
inline void linear_layer_act(const int16_t* weights,
                             const int32_t* bias,
                             const int16_t* input,
                             int16_t* output,
                             int out_dim,
                             int in_dim,
                             int in_stride,
                             int32_t qa,
                             int32_t qb,
                             bool screlu,
                             ActFn&& act_fn) {
#if defined(__AVX2__)
    const bool fast_screlu = (qb == 64 && qa == 255 && screlu);
    const __m128i vzero = _mm_setzero_si128();
    const __m128i vqa = _mm_set1_epi32(255);
    const __m128i vmul = _mm_set1_epi32(32897);

    int o = 0;
    for (; o + 4 <= out_dim; o += 4) {
        const int16_t* w0 = weights + static_cast<size_t>(o + 0) * in_stride;
        const int16_t* w1 = weights + static_cast<size_t>(o + 1) * in_stride;
        const int16_t* w2 = weights + static_cast<size_t>(o + 2) * in_stride;
        const int16_t* w3 = weights + static_cast<size_t>(o + 3) * in_stride;

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        int i = 0;
        for (; i + 32 <= in_stride; i += 32) {
            __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
            __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i + 16));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i))));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i))));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(x0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i))));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i + 16))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i + 16))));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i + 16))));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(x1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i + 16))));
        }
        for (; i + 16 <= in_stride; i += 16) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i))));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i))));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i))));
        }

        __m128i sums = _mm_add_epi32(hsum_4x256_epi32(acc0, acc1, acc2, acc3),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias + o)));

        if (fast_screlu) {
            __m128i x = _mm_srai_epi32(sums, 6);
            x = _mm_min_epi32(_mm_max_epi32(x, vzero), vqa);
            x = _mm_mullo_epi32(x, x);
            x = _mm_srli_epi32(_mm_mullo_epi32(x, vmul), 23);
            __m128i p = _mm_packs_epi32(x, x);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(output + o), p);
        } else {
            alignas(16) int32_t s[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(s), sums);
            if (qb == 64) {
                output[o + 0] = act_fn(s[0] >> 6, qa, screlu);
                output[o + 1] = act_fn(s[1] >> 6, qa, screlu);
                output[o + 2] = act_fn(s[2] >> 6, qa, screlu);
                output[o + 3] = act_fn(s[3] >> 6, qa, screlu);
            } else {
                output[o + 0] = act_fn(s[0] >= 0 ? (s[0] / qb) : 0, qa, screlu);
                output[o + 1] = act_fn(s[1] >= 0 ? (s[1] / qb) : 0, qa, screlu);
                output[o + 2] = act_fn(s[2] >= 0 ? (s[2] / qb) : 0, qa, screlu);
                output[o + 3] = act_fn(s[3] >= 0 ? (s[3] / qb) : 0, qa, screlu);
            }
        }
    }
    for (; o < out_dim; ++o) {
        const int16_t* w = weights + static_cast<size_t>(o) * in_stride;
        __m256i acc = _mm256_setzero_si256();
        for (int i = 0; i + 16 <= in_stride; i += 16) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))));
        }
        int32_t s = hsum256_epi32(acc) + bias[o];
        output[o] = act_fn(qb == 64 ? (s >> 6) : (s >= 0 ? s / qb : 0), qa, screlu);
    }
    (void)in_dim;
#elif defined(__ARM_NEON)
    for (int o = 0; o < out_dim; ++o) {
        const int16_t* w = weights + static_cast<size_t>(o) * in_stride;
        int32x4_t acc = vdupq_n_s32(0);
        for (int i = 0; i + 8 <= in_stride; i += 8) {
            int16x8_t x = vld1q_s16(input + i);
            int16x8_t wv = vld1q_s16(w + i);
            acc = vmlal_s16(acc, vget_low_s16(x), vget_low_s16(wv));
            acc = vmlal_s16(acc, vget_high_s16(x), vget_high_s16(wv));
        }
        int32_t s = vaddvq_s32(acc) + bias[o];
        output[o] = act_fn(qb == 64 ? (s >> 6) : (s >= 0 ? s / qb : 0), qa, screlu);
    }
    (void)in_dim;
#else
    for (int o = 0; o < out_dim; ++o) {
        const int16_t* w = weights + static_cast<size_t>(o) * in_stride;
        int32_t s = bias[o];
        for (int i = 0; i < in_dim; ++i) {
            s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(input[i]);
        }
        output[o] = act_fn(qb == 64 ? (s >> 6) : (s >= 0 ? s / qb : 0), qa, screlu);
    }
#endif
}

}