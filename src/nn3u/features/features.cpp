#include "features.h"

#include "../../bitboard.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace QuantumOX::NN3U::Features {

void extract_both_perspectives_3x3(const Position& pos,
                                   int stm_persp,
                                   int32_t* stm_out,
                                   int& stm_cnt,
                                   int32_t* nstm_out,
                                   int& nstm_cnt) {
    const uint32_t* own_boards = (stm_persp == 0) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (stm_persp == 0) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (stm_persp == 0) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t opp_macro = (stm_persp == 0) ? pos.macro_mask_o() : pos.macro_mask_x();
    const uint32_t draw_macro = pos.macro_mask_draw();
    const uint32_t closed_macro = own_macro | opp_macro | draw_macro;

    int cs = 0;
    int cn = 0;

    constexpr int base_cell = CELL_OFFSET;
    constexpr int opp_base_cell = base_cell + TOTAL_GRID_CELLS;

    for (int mb = 0; mb < 9; ++mb) {
        const int mb_cell_base = mb * 9;
        uint32_t mo = own_boards[mb];
        while (mo) {
            int lc = std::countr_zero(mo);
            stm_out[cs++] = base_cell + mb_cell_base + lc;
            nstm_out[cn++] = opp_base_cell + mb_cell_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[mb];
        while (mp) {
            int lc = std::countr_zero(mp);
            stm_out[cs++] = opp_base_cell + mb_cell_base + lc;
            nstm_out[cn++] = base_cell + mb_cell_base + lc;
            mp &= mp - 1u;
        }
    }

    const uint8_t target = pos.target();
    if (target < 9u) {
        const int t = static_cast<int>(target);
        constexpr int t_own_base = TARGET_LOCAL_OFFSET;
        constexpr int t_opp_base = t_own_base + TOTAL_GRID_MINIBOARDS;
        uint32_t mo = own_boards[t];
        while (mo) {
            int lc = std::countr_zero(mo);
            stm_out[cs++] = t_own_base + lc;
            nstm_out[cn++] = t_opp_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[t];
        while (mp) {
            int lc = std::countr_zero(mp);
            stm_out[cs++] = t_opp_base + lc;
            nstm_out[cn++] = t_own_base + lc;
            mp &= mp - 1u;
        }
    }

    constexpr int own_won_base = MACRO_OFFSET;
    constexpr int opp_won_base = own_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int draw_base = opp_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int target_base = draw_base + TOTAL_GRID_MINIBOARDS;
    constexpr int free_move_base = target_base + TOTAL_GRID_MINIBOARDS;
    constexpr int grid_id_base = free_move_base + NUM_GRIDS;
    constexpr int own_count_base = grid_id_base + NUM_GRIDS;
    constexpr int opp_count_base = own_count_base + 9 * NUM_GRIDS;

    uint32_t m = own_macro;
    while (m) {
        int idx = std::countr_zero(m);
        stm_out[cs++] = own_won_base + idx;
        nstm_out[cn++] = opp_won_base + idx;
        m &= m - 1u;
    }
    m = opp_macro;
    while (m) {
        int idx = std::countr_zero(m);
        stm_out[cs++] = opp_won_base + idx;
        nstm_out[cn++] = own_won_base + idx;
        m &= m - 1u;
    }
    m = draw_macro;
    while (m) {
        int idx = std::countr_zero(m);
        stm_out[cs++] = draw_base + idx;
        nstm_out[cn++] = draw_base + idx;
        m &= m - 1u;
    }

    int tgt_feat = (target < 9u) ? (target_base + static_cast<int>(target)) : free_move_base;
    stm_out[cs++] = tgt_feat;
    nstm_out[cn++] = tgt_feat;
    stm_out[cs++] = grid_id_base;
    nstm_out[cn++] = grid_id_base;

    const int own_won_total = std::popcount(own_macro);
    const int opp_won_total = std::popcount(opp_macro);
    stm_out[cs++] = own_count_base + std::min(own_won_total, 8);
    stm_out[cs++] = opp_count_base + std::min(opp_won_total, 8);
    nstm_out[cn++] = own_count_base + std::min(opp_won_total, 8);
    nstm_out[cn++] = opp_count_base + std::min(own_won_total, 8);

    constexpr int local_own_t1_base = THREAT_OFFSET;
    constexpr int local_own_fork_base = local_own_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_t1_base = local_own_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_fork_base = local_opp_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_own_dom_base = local_opp_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_dom_base = local_own_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_threat_base = local_opp_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_live_base = macro_threat_base + 4 * NUM_GRIDS;
    constexpr int macro_imminent_base = macro_live_base + 16 * NUM_GRIDS;
    constexpr int uncontested_base = macro_imminent_base + 2 * NUM_GRIDS;

    uint32_t local_own_threat_mask = 0;
    uint32_t local_opp_threat_mask = 0;

    for (int mb = 0; mb < 9; ++mb) {
        if ((closed_macro >> mb) & 1u) continue;
        const uint32_t bx = own_boards[mb] & 0x1FFu;
        const uint32_t bo = opp_boards[mb] & 0x1FFu;
        if ((bx | bo) == 0u) continue;

        const uint32_t own_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[bo]) & 0xFFu;
        const uint32_t opp_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[bx]) & 0xFFu;
        const int own_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[bx]) & own_free);
        const int own_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[bx]) & own_free);
        const int opp_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[bo]) & opp_free);
        const int opp_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[bo]) & opp_free);

        if (own_t >= 1) {
            stm_out[cs++] = local_own_t1_base + mb;
            nstm_out[cn++] = local_opp_t1_base + mb;
            local_own_threat_mask |= 1u << mb;
            if (own_t >= 2) {
                stm_out[cs++] = local_own_fork_base + mb;
                nstm_out[cn++] = local_opp_fork_base + mb;
            }
        }
        if (opp_t >= 1) {
            stm_out[cs++] = local_opp_t1_base + mb;
            nstm_out[cn++] = local_own_t1_base + mb;
            local_opp_threat_mask |= 1u << mb;
            if (opp_t >= 2) {
                stm_out[cs++] = local_opp_fork_base + mb;
                nstm_out[cn++] = local_own_fork_base + mb;
            }
        }
        if (own_live > opp_live) {
            stm_out[cs++] = local_own_dom_base + mb;
            nstm_out[cn++] = local_opp_dom_base + mb;
        } else if (opp_live > own_live) {
            stm_out[cs++] = local_opp_dom_base + mb;
            nstm_out[cn++] = local_own_dom_base + mb;
        }
    }

    const uint32_t own_m = own_macro & 0x1FFu;
    const uint32_t opp_m = opp_macro & 0x1FFu;
    const uint32_t dead_for_own = (opp_macro | draw_macro) & 0x1FFu;
    const uint32_t dead_for_opp = (own_macro | draw_macro) & 0x1FFu;

    const uint32_t m_own_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[dead_for_own]) & 0xFFu;
    const uint32_t m_opp_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[dead_for_opp]) & 0xFFu;

    const int macro_own_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[own_m]) & m_own_free);
    const int macro_own_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[own_m]) & m_own_free);
    const int macro_opp_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[opp_m]) & m_opp_free);
    const int macro_opp_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[opp_m]) & m_opp_free);

    const bool own_imminent = ((static_cast<uint32_t>(Bitboards::THREAT_CELLS_3[own_m]) & ~dead_for_own) & local_own_threat_mask) != 0u;
    const bool opp_imminent = ((static_cast<uint32_t>(Bitboards::THREAT_CELLS_3[opp_m]) & ~dead_for_opp) & local_opp_threat_mask) != 0u;

    if (macro_own_t >= 1) {
        stm_out[cs++] = macro_threat_base + 0;
        nstm_out[cn++] = macro_threat_base + 2;
        if (macro_own_t >= 2) {
            stm_out[cs++] = macro_threat_base + 1;
            nstm_out[cn++] = macro_threat_base + 3;
        }
    }
    if (macro_opp_t >= 1) {
        stm_out[cs++] = macro_threat_base + 2;
        nstm_out[cn++] = macro_threat_base + 0;
        if (macro_opp_t >= 2) {
            stm_out[cs++] = macro_threat_base + 3;
            nstm_out[cn++] = macro_threat_base + 1;
        }
    }

    int ml_own = std::min(macro_own_live, 7);
    int ml_opp = std::min(macro_opp_live, 7);
    stm_out[cs++] = macro_live_base + ml_own;
    stm_out[cs++] = macro_live_base + 8 + ml_opp;
    nstm_out[cn++] = macro_live_base + ml_opp;
    nstm_out[cn++] = macro_live_base + 8 + ml_own;

    if (own_imminent) {
        stm_out[cs++] = macro_imminent_base + 0;
        nstm_out[cn++] = macro_imminent_base + 1;
    }
    if (opp_imminent) {
        stm_out[cs++] = macro_imminent_base + 1;
        nstm_out[cn++] = macro_imminent_base + 0;
    }

    if (own_won_total >= 2 && opp_won_total == 0) {
        stm_out[cs++] = uncontested_base + 0;
        nstm_out[cn++] = uncontested_base + 1;
    } else if (opp_won_total >= 2 && own_won_total == 0) {
        stm_out[cs++] = uncontested_base + 1;
        nstm_out[cn++] = uncontested_base + 0;
    }

    stm_cnt = cs;
    nstm_cnt = cn;
}

int extract_perspective_features(const Position& pos, int perspective, int32_t* out) {
    const GridSize gs = pos.grid_size();
    const int gid = (gs == GRID_3X3) ? 0 : ((gs == GRID_4X4) ? 1 : 2);
    const int n = static_cast<int>(gs);
    const int n2 = n * n;
    const int mb_off = GRID_MB_OFFSETS[gid];

    const uint32_t* own_boards = (perspective == 0) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (perspective == 0) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (perspective == 0) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t opp_macro = (perspective == 0) ? pos.macro_mask_o() : pos.macro_mask_x();
    const uint32_t draw_macro = pos.macro_mask_draw();
    const uint32_t closed_macro = own_macro | opp_macro | draw_macro;

    int count = 0;

    const int base_cell = CELL_OFFSET + GRID_CELL_OFFSETS[gid];
    const int opp_base_cell = base_cell + TOTAL_GRID_CELLS;

    for (int mb = 0; mb < n2; ++mb) {
        const int mb_cell_base = mb * n2;
        uint32_t mo = own_boards[mb];
        while (mo) {
            int lc = std::countr_zero(mo);
            out[count++] = base_cell + mb_cell_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[mb];
        while (mp) {
            int lc = std::countr_zero(mp);
            out[count++] = opp_base_cell + mb_cell_base + lc;
            mp &= mp - 1u;
        }
    }

    const uint8_t target = pos.target();
    if (target < static_cast<uint8_t>(n2)) {
        const int t = static_cast<int>(target);
        const int t_own_base = TARGET_LOCAL_OFFSET + mb_off;
        const int t_opp_base = t_own_base + TOTAL_GRID_MINIBOARDS;
        uint32_t mo = own_boards[t];
        while (mo) {
            int lc = std::countr_zero(mo);
            out[count++] = t_own_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[t];
        while (mp) {
            int lc = std::countr_zero(mp);
            out[count++] = t_opp_base + lc;
            mp &= mp - 1u;
        }
    }

    constexpr int own_won_base = MACRO_OFFSET;
    constexpr int opp_won_base = own_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int draw_base = opp_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int target_base = draw_base + TOTAL_GRID_MINIBOARDS;
    constexpr int free_move_base = target_base + TOTAL_GRID_MINIBOARDS;
    constexpr int grid_id_base = free_move_base + NUM_GRIDS;
    constexpr int own_count_base = grid_id_base + NUM_GRIDS;
    constexpr int opp_count_base = own_count_base + 9 * NUM_GRIDS;

    uint32_t m = own_macro;
    while (m) {
        out[count++] = own_won_base + mb_off + std::countr_zero(m);
        m &= m - 1u;
    }
    m = opp_macro;
    while (m) {
        out[count++] = opp_won_base + mb_off + std::countr_zero(m);
        m &= m - 1u;
    }
    m = draw_macro;
    while (m) {
        out[count++] = draw_base + mb_off + std::countr_zero(m);
        m &= m - 1u;
    }

    if (target < static_cast<uint8_t>(n2)) {
        out[count++] = target_base + mb_off + static_cast<int>(target);
    } else {
        out[count++] = free_move_base + gid;
    }
    out[count++] = grid_id_base + gid;

    const int own_won_total = std::popcount(own_macro);
    const int opp_won_total = std::popcount(opp_macro);
    out[count++] = own_count_base + gid * 9 + std::min(own_won_total, 8);
    out[count++] = opp_count_base + gid * 9 + std::min(opp_won_total, 8);

    constexpr int local_own_t1_base = THREAT_OFFSET;
    constexpr int local_own_fork_base = local_own_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_t1_base = local_own_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_fork_base = local_opp_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_own_dom_base = local_opp_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_dom_base = local_own_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_threat_base = local_opp_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_live_base = macro_threat_base + 4 * NUM_GRIDS;
    constexpr int macro_imminent_base = macro_live_base + 16 * NUM_GRIDS;
    constexpr int uncontested_base = macro_imminent_base + 2 * NUM_GRIDS;

    const uint32_t* lines = (gid == 0) ? Bitboards::WIN_MASKS_3 : ((gid == 1) ? Bitboards::WIN_MASKS_4 : Bitboards::WIN_MASKS_5);
    const int line_count = 2 * n + 2;
    const int need = n - 1;
    uint32_t local_own_threat_mask = 0;
    uint32_t local_opp_threat_mask = 0;

    if (gid == 0) {
        for (int mb = 0; mb < 9; ++mb) {
            if ((closed_macro >> mb) & 1u) continue;
            const uint32_t bx = own_boards[mb] & 0x1FFu;
            const uint32_t bo = opp_boards[mb] & 0x1FFu;
            if ((bx | bo) == 0u) continue;
            const uint32_t own_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[bo]) & 0xFFu;
            const uint32_t opp_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[bx]) & 0xFFu;
            const int own_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[bx]) & own_free);
            const int own_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[bx]) & own_free);
            const int opp_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[bo]) & opp_free);
            const int opp_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[bo]) & opp_free);
            if (own_t >= 1) {
                out[count++] = local_own_t1_base + mb;
                local_own_threat_mask |= 1u << mb;
                if (own_t >= 2) out[count++] = local_own_fork_base + mb;
            }
            if (opp_t >= 1) {
                out[count++] = local_opp_t1_base + mb;
                local_opp_threat_mask |= 1u << mb;
                if (opp_t >= 2) out[count++] = local_opp_fork_base + mb;
            }
            if (own_live > opp_live) {
                out[count++] = local_own_dom_base + mb;
            } else if (opp_live > own_live) {
                out[count++] = local_opp_dom_base + mb;
            }
        }
    } else {
        for (int mb = 0; mb < n2; ++mb) {
            if ((closed_macro >> mb) & 1u) continue;
            const uint32_t bx = own_boards[mb];
            const uint32_t bo = opp_boards[mb];
            if ((bx | bo) == 0u) continue;
            int own_t = 0;
            int opp_t = 0;
            int own_live = 0;
            int opp_live = 0;
            for (int li = 0; li < line_count; ++li) {
                const uint32_t lm = lines[li];
                const uint32_t lx = bx & lm;
                const uint32_t lo = bo & lm;
                if (lo == 0u) {
                    if (lx != 0u) {
                        ++own_live;
                        if (std::popcount(lx) == need) ++own_t;
                    }
                } else if (lx == 0u) {
                    ++opp_live;
                    if (std::popcount(lo) == need) ++opp_t;
                }
            }
            if (own_t >= 1) {
                out[count++] = local_own_t1_base + mb_off + mb;
                local_own_threat_mask |= 1u << mb;
                if (own_t >= 2) out[count++] = local_own_fork_base + mb_off + mb;
            }
            if (opp_t >= 1) {
                out[count++] = local_opp_t1_base + mb_off + mb;
                local_opp_threat_mask |= 1u << mb;
                if (opp_t >= 2) out[count++] = local_opp_fork_base + mb_off + mb;
            }
            if (own_live > opp_live) {
                out[count++] = local_own_dom_base + mb_off + mb;
            } else if (opp_live > own_live) {
                out[count++] = local_opp_dom_base + mb_off + mb;
            }
        }
    }

    int macro_own_t = 0;
    int macro_opp_t = 0;
    int macro_own_live = 0;
    int macro_opp_live = 0;
    bool own_imminent = false;
    bool opp_imminent = false;
    const uint32_t dead_for_own = opp_macro | draw_macro;
    const uint32_t dead_for_opp = own_macro | draw_macro;

    if (gid == 0) {
        const uint32_t own_m = own_macro & 0x1FFu;
        const uint32_t opp_m = opp_macro & 0x1FFu;
        const uint32_t d_own = dead_for_own & 0x1FFu;
        const uint32_t d_opp = dead_for_opp & 0x1FFu;
        const uint32_t m_own_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[d_own]) & 0xFFu;
        const uint32_t m_opp_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[d_opp]) & 0xFFu;
        macro_own_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[own_m]) & m_own_free);
        macro_own_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[own_m]) & m_own_free);
        macro_opp_live = std::popcount(static_cast<uint32_t>(Bitboards::LINE_OCC_3[opp_m]) & m_opp_free);
        macro_opp_t = std::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[opp_m]) & m_opp_free);
        own_imminent = ((static_cast<uint32_t>(Bitboards::THREAT_CELLS_3[own_m]) & ~d_own) & local_own_threat_mask) != 0u;
        opp_imminent = ((static_cast<uint32_t>(Bitboards::THREAT_CELLS_3[opp_m]) & ~d_opp) & local_opp_threat_mask) != 0u;
    } else {
        for (int li = 0; li < line_count; ++li) {
            const uint32_t lm = lines[li];
            if ((dead_for_own & lm) == 0u) {
                const uint32_t lx = own_macro & lm;
                if (lx != 0u) {
                    ++macro_own_live;
                    if (std::popcount(lx) == need) {
                        ++macro_own_t;
                        if (((lm & ~own_macro) & local_own_threat_mask) != 0u) own_imminent = true;
                    }
                }
            }
            if ((dead_for_opp & lm) == 0u) {
                const uint32_t lo = opp_macro & lm;
                if (lo != 0u) {
                    ++macro_opp_live;
                    if (std::popcount(lo) == need) {
                        ++macro_opp_t;
                        if (((lm & ~opp_macro) & local_opp_threat_mask) != 0u) opp_imminent = true;
                    }
                }
            }
        }
    }

    if (macro_own_t >= 1) {
        out[count++] = macro_threat_base + gid * 4 + 0;
        if (macro_own_t >= 2) out[count++] = macro_threat_base + gid * 4 + 1;
    }
    if (macro_opp_t >= 1) {
        out[count++] = macro_threat_base + gid * 4 + 2;
        if (macro_opp_t >= 2) out[count++] = macro_threat_base + gid * 4 + 3;
    }

    out[count++] = macro_live_base + gid * 16 + std::min(macro_own_live, 7);
    out[count++] = macro_live_base + gid * 16 + 8 + std::min(macro_opp_live, 7);

    if (own_imminent) out[count++] = macro_imminent_base + gid * 2 + 0;
    if (opp_imminent) out[count++] = macro_imminent_base + gid * 2 + 1;

    if (own_won_total >= 2 && opp_won_total == 0) {
        out[count++] = uncontested_base + gid * 2 + 0;
    } else if (opp_won_total >= 2 && own_won_total == 0) {
        out[count++] = uncontested_base + gid * 2 + 1;
    }

    return count;
}

}