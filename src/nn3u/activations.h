#pragma once

#include "simd.h"

#include <algorithm>
#include <cstdint>

namespace QuantumOX::NN3U {

inline int16_t act_crelu_scalar(int32_t x, int32_t qa) {
    if (x <= 0) return 0;
    if (x >= qa) return static_cast<int16_t>(qa);
    return static_cast<int16_t>(x);
}

inline int16_t act_screlu_scalar(int32_t x, int32_t qa) {
    if (x <= 0) return 0;
    if (x >= qa) return static_cast<int16_t>(qa);
    if (qa == 255) return static_cast<int16_t>((x * x * 32897) >> 23);
    return static_cast<int16_t>((x * x) / qa);
}

inline int16_t act_scalar(int32_t x, int32_t qa, bool screlu) {
    return screlu ? act_screlu_scalar(x, qa) : act_crelu_scalar(x, qa);
}

inline void activate_vector(const int32_t* src, int16_t* dst, int n, int32_t qa, bool screlu) {
    int i = 0;
    if (qa == 255 && screlu) {
        i = SIMD::activate_screlu_255_vec(src, dst, n);
    }
    for (; i < n; ++i) {
        dst[i] = act_scalar(src[i], qa, screlu);
    }
}

inline void activate_pairwise(const int32_t* acc_stm,
                              const int32_t* acc_nstm,
                              int16_t* dst,
                              int ft_dim,
                              int32_t qa,
                              bool screlu) {
    const int half = ft_dim / 2;
    for (int i = 0; i < half; ++i) {
        int32_t sa = act_scalar(acc_stm[i], qa, screlu);
        int32_t sb = std::clamp(acc_stm[i + half], 0, qa);
        dst[i] = static_cast<int16_t>((sa * sb) / qa);
        int32_t na = act_scalar(acc_nstm[i], qa, screlu);
        int32_t nb = std::clamp(acc_nstm[i + half], 0, qa);
        dst[i + half] = static_cast<int16_t>((na * nb) / qa);
    }
}

}
