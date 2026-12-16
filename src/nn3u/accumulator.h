#pragma once

#include "activations.h"
#include "nn3u_common.h"
#include "simd.h"

#include <cstddef>
#include <cstdint>

namespace QuantumOX::NN3U {

struct DualAccumulator {
    static constexpr int STACK_FT = 1024;

    alignas(SIMD_ALIGN) int32_t stm_stack[STACK_FT];
    alignas(SIMD_ALIGN) int32_t nstm_stack[STACK_FT];
    AlignedBuffer<int32_t> stm_heap;
    AlignedBuffer<int32_t> nstm_heap;

    int32_t* stm = stm_stack;
    int32_t* nstm = nstm_stack;

    bool prepare(int ft_dim, int ft_stride) {
        if (ft_dim > STACK_FT) {
            if (!stm_heap.allocate(static_cast<size_t>(ft_stride))) return false;
            if (!nstm_heap.allocate(static_cast<size_t>(ft_stride))) return false;
            stm = stm_heap.ptr;
            nstm = nstm_heap.ptr;
        } else {
            stm = stm_stack;
            nstm = nstm_stack;
        }
        return true;
    }

    void refresh(const int16_t* ft_weight,
                 const int16_t* ft_bias,
                 int ft_dim,
                 int ft_stride,
                 int primary_dim,
                 const int32_t* stm_feats,
                 int stm_cnt,
                 const int32_t* nstm_feats,
                 int nstm_cnt) {
        SIMD::accumulate_ft(ft_weight, ft_bias, ft_dim, ft_stride, primary_dim, stm_feats, stm_cnt, stm);
        SIMD::accumulate_ft(ft_weight, ft_bias, ft_dim, ft_stride, primary_dim, nstm_feats, nstm_cnt, nstm);
    }

    void transform(int16_t* dst,
                   int ft_dim,
                   int ft_concat,
                   int l1_in_stride,
                   int32_t qa,
                   bool screlu,
                   bool use_pairwise) const {
        if (use_pairwise) {
            activate_pairwise(stm, nstm, dst, ft_dim, qa, screlu);
        } else {
            activate_vector(stm, dst, ft_dim, qa, screlu);
            activate_vector(nstm, dst + ft_dim, ft_dim, qa, screlu);
        }
        for (int i = ft_concat; i < l1_in_stride; ++i) dst[i] = 0;
    }
};

}
