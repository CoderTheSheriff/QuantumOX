#pragma once

#include "activations.h"
#include "simd.h"

#include <cstdint>

namespace QuantumOX::NN3U {

inline void affine_transform_act(const int16_t* weights,
                                 const int32_t* bias,
                                 const int16_t* input,
                                 int16_t* output,
                                 int out_dim,
                                 int in_dim,
                                 int in_stride,
                                 int out_stride,
                                 int32_t qa,
                                 int32_t qb,
                                 bool screlu) {
    SIMD::linear_layer_act(weights, bias, input, output, out_dim, in_dim, in_stride, qa, qb, screlu, act_scalar);
    for (int i = out_dim; i < out_stride; ++i) output[i] = 0;
}

inline void add_residual_i16(int16_t* dst, const int16_t* skip, int dim) {
    for (int i = 0; i < dim; ++i) {
        dst[i] = static_cast<int16_t>(dst[i] + skip[i]);
    }
}

inline int32_t affine_output(const int16_t* weights,
                             const int16_t* input,
                             int in_dim,
                             int in_stride,
                             int32_t bias) {
    return SIMD::linear_dot(weights, input, in_dim, in_stride, bias);
}

}
