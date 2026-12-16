#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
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
#if defined(__AVX2__)
    int j = 0;
    for (; j + 16 <= ft_dim; j += 16) {
        __m128i b0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j));
        __m128i b1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 8));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j), _mm256_cvtepi16_epi32(b0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 8), _mm256_cvtepi16_epi32(b1));
    }
    for (; j < ft_dim; ++j) acc[j] = ft_bias[j];

    for (int f = 0; f < feat_count; ++f) {
        int idx = feats[f];
        if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
        if (f + 1 < feat_count) {
            int nidx = feats[f + 1];
            if (static_cast<unsigned>(nidx) < static_cast<unsigned>(primary_dim)) {
                prefetch_t0(ft_weight + static_cast<size_t>(nidx) * ft_stride);
            }
        }
        const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride;
        int k = 0;
        for (; k + 16 <= ft_dim; k += 16) {
            __m128i w0 = _mm_load_si128(reinterpret_cast<const __m128i*>(row + k));
            __m128i w1 = _mm_load_si128(reinterpret_cast<const __m128i*>(row + k + 8));
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + k));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + k + 8));
            a0 = _mm256_add_epi32(a0, _mm256_cvtepi16_epi32(w0));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepi16_epi32(w1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + k), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + k + 8), a1);
        }
        for (; k < ft_dim; ++k) acc[k] += row[k];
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
#else
    (void)src;
    (void)dst;
    (void)n;
    return 0;
#endif
}

inline int32_t linear_dot(const int16_t* weights, const int16_t* input, int in_dim, int in_stride, int32_t bias) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i + 16 <= in_stride; i += 16) {
        __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
        __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, w));
    }
    (void)in_dim;
    return hsum256_epi32(acc) + bias;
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

        for (int i = 0; i + 16 <= in_stride; i += 16) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i))));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i))));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i))));
        }

        __m128i sums = _mm_add_epi32(hsum_4x256_epi32(acc0, acc1, acc2, acc3),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias + o)));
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
