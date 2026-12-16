#include "movepicker.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace QuantumOX {

namespace {

constexpr int32_t SCORE_TT = 12000000;
constexpr int32_t SCORE_MACRO_WIN = 11000000;
constexpr int32_t SCORE_BLOCK_MACRO = 8500000;
constexpr int32_t SCORE_SUB_WIN = 5000000;
constexpr int32_t SCORE_BLOCK_SUB = 3200000;
constexpr int32_t SCORE_KILLER_1 = 2000000;
constexpr int32_t SCORE_KILLER_2 = 1900000;
constexpr int32_t SCORE_COUNTER = 1800000;
constexpr int32_t PENALTY_SEND_FREE = -45000;
constexpr int32_t PENALTY_SEND_FREE_SUB = -110000;
constexpr int32_t PENALTY_SEND_OPP_WIN = -80000;
constexpr int32_t PENALTY_BLUNDER_LOSS = -9000000;
constexpr int32_t MAX_HISTORY = 16384;
constexpr int32_t MAX_CORR = 16384;

}

void SearchTables::clear() {
    std::memset(killers, 0, sizeof(killers));
    std::memset(countermoves, 0, sizeof(countermoves));
    std::memset(history, 0, sizeof(history));
    std::memset(cont_history, 0, sizeof(cont_history));
    std::memset(cont_history2, 0, sizeof(cont_history2));
    std::memset(corr_hist, 0, sizeof(corr_hist));
}

void SearchTables::decay_history() {
    for (int p = 0; p < 2; ++p) {
        for (int m = 0; m <= MAX_CELLS; ++m) {
            history[p][m] >>= 1;
        }
        for (int b = 0; b < MAX_MINIBOARDS; ++b) {
            for (int m = 0; m <= MAX_CELLS; ++m) {
                cont_history[p][b][m] >>= 1;
                cont_history2[p][b][m] >>= 1;
            }
        }
        for (int i = 0; i < CORR_HIST_SIZE; ++i) {
            corr_hist[p][i] = (corr_hist[p][i] * 3) / 4;
        }
    }
}

void SearchTables::update_killer(int ply, Move m) {
    if (ply < 0 || ply >= MAX_PLY || m == MOVE_NONE) return;
    if (killers[ply][0] != m) {
        killers[ply][1] = killers[ply][0];
        killers[ply][0] = m;
    }
}

void SearchTables::update_history(Player side, int prev_macro, int prev2_macro, Move m, int bonus) {
    if (m == MOVE_NONE || m > MAX_CELLS) return;
    int32_t clamped = std::clamp(bonus, -MAX_HISTORY, MAX_HISTORY);
    int32_t& entry = history[side][m];
    entry += clamped - (entry * std::abs(clamped)) / MAX_HISTORY;
    if (prev_macro >= 0 && prev_macro < MAX_MINIBOARDS) {
        int32_t& centry = cont_history[side][prev_macro][m];
        centry += clamped - (centry * std::abs(clamped)) / MAX_HISTORY;
    }
    if (prev2_macro >= 0 && prev2_macro < MAX_MINIBOARDS) {
        int32_t& c2entry = cont_history2[side][prev2_macro][m];
        c2entry += clamped - (c2entry * std::abs(clamped)) / MAX_HISTORY;
    }
}

void SearchTables::update_counter(Move prev_move, Move m) {
    if (prev_move != MOVE_NONE && prev_move <= MAX_CELLS && m != MOVE_NONE) {
        countermoves[prev_move] = m;
    }
}

int32_t SearchTables::get_history(Player side, int prev_macro, int prev2_macro, Move m) const {
    if (m == MOVE_NONE || m > MAX_CELLS) return 0;
    int32_t h = history[side][m];
    if (prev_macro >= 0 && prev_macro < MAX_MINIBOARDS) {
        h += cont_history[side][prev_macro][m];
    }
    if (prev2_macro >= 0 && prev2_macro < MAX_MINIBOARDS) {
        h += cont_history2[side][prev2_macro][m] / 2;
    }
    return h;
}

int32_t SearchTables::get_corr(Player side, uint32_t macro_hash) const {
    return corr_hist[side][macro_hash & CORR_HIST_MASK] / 64;
}

void SearchTables::update_corr(Player side, uint32_t macro_hash, int diff, int weight) {
    int32_t& entry = corr_hist[side][macro_hash & CORR_HIST_MASK];
    int32_t scaled_diff = std::clamp(diff * 64, -MAX_CORR, MAX_CORR);
    int32_t w = std::clamp(weight, 1, 16);
    entry = ((entry * (256 - w)) + scaled_diff * w) / 256;
    entry = std::clamp(entry, -MAX_CORR, MAX_CORR);
}

MovePicker::MovePicker(const Position& pos,
                       const SearchTables& tables,
                       Move tt_move,
                       Move prev_move,
                       Move prev2_move,
                       int ply,
                       bool winning_only,
                       bool include_macro_blocks,
                       Move skip_move)
    : count(0), cur(0), last_sc(0) {
    MoveList list;
    const GridInfo gi = pos.grid_info();
    const Player stm = pos.side_to_move();
    const uint32_t* own_boards = (stm == PLAYER_X) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (stm == PLAYER_X) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (stm == PLAYER_X) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t opp_macro = (stm == PLAYER_X) ? pos.macro_mask_o() : pos.macro_mask_x();
    const uint32_t closed = pos.macro_mask_closed();

    if (winning_only) {
        MoveGen::generate_winning_moves(pos, list);
        if (include_macro_blocks) {
            MoveList all;
            MoveGen::generate_legal(pos, all);
            for (int i = 0; i < all.size(); ++i) {
                Move m = all[i];
                if (m == skip_move) continue;
                int mb = Bitboards::MOVE_TO_MACRO[gi.n][m];
                int c = Bitboards::MOVE_TO_CELL[gi.n][m];
                uint32_t occ = own_boards[mb] | opp_boards[mb];
                uint32_t opp_tc = Bitboards::winning_cells(opp_boards[mb], occ, gi.full_mask, gi.n);
                if (((opp_tc >> c) & 1u) && Bitboards::has_won(opp_macro | (1u << mb), gi.n)) {
                    bool dup = false;
                    for (int j = 0; j < list.size(); ++j) {
                        if (list[j] == m) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) list.push(m);
                }
            }
        }
    } else {
        MoveGen::generate_legal(pos, list);
    }

    if (list.empty()) return;

    const Move k0 = (ply >= 0 && ply < MAX_PLY) ? tables.killers[ply][0] : MOVE_NONE;
    const Move k1 = (ply >= 0 && ply < MAX_PLY) ? tables.killers[ply][1] : MOVE_NONE;
    const Move cm = (prev_move != MOVE_NONE && prev_move <= MAX_CELLS) ? tables.countermoves[prev_move] : MOVE_NONE;
    const int prev_macro = (prev_move != MOVE_NONE && prev_move <= MAX_CELLS)
        ? Bitboards::MOVE_TO_MACRO[gi.n][prev_move]
        : -1;
    const int prev2_macro = (prev2_move != MOVE_NONE && prev2_move <= MAX_CELLS)
        ? Bitboards::MOVE_TO_MACRO[gi.n][prev2_move]
        : -1;
    const bool valid_tt = (tt_move != MOVE_NONE && tt_move != skip_move && pos.is_legal(tt_move));
    const int center_idx = gi.n2 / 2;

    uint32_t opp_win_board_mask = 0u;
    uint32_t opp_win_macro_mask = 0u;
    uint32_t opp_win_cells[MAX_MINIBOARDS] = {};
    uint32_t own_win_cells[MAX_MINIBOARDS] = {};

    uint32_t open = (~closed) & gi.full_mask;
    uint32_t scan = open;
    while (scan) {
        int b = Bitboards::pop_lsb(scan);
        uint32_t occ = own_boards[b] | opp_boards[b];
        uint32_t otc = Bitboards::winning_cells(opp_boards[b], occ, gi.full_mask, gi.n);
        opp_win_cells[b] = otc;
        if (otc != 0u) {
            opp_win_board_mask |= (1u << b);
            if (Bitboards::has_won(opp_macro | (1u << b), gi.n)) {
                opp_win_macro_mask |= (1u << b);
            }
        }
    }

    const uint8_t tgt = pos.target();
    if (tgt != TARGET_FREE) {
        uint32_t occ = own_boards[tgt] | opp_boards[tgt];
        own_win_cells[tgt] = Bitboards::winning_cells(own_boards[tgt], occ, gi.full_mask, gi.n);
    } else {
        uint32_t scan_own = open;
        while (scan_own) {
            int b = Bitboards::pop_lsb(scan_own);
            uint32_t occ = own_boards[b] | opp_boards[b];
            own_win_cells[b] = Bitboards::winning_cells(own_boards[b], occ, gi.full_mask, gi.n);
        }
    }

    int out_idx = 0;
    for (int i = 0; i < list.size(); ++i) {
        Move m = list[i];
        if (m == skip_move) continue;

        moves[out_idx] = m;
        tactical[out_idx] = 0;

        if (valid_tt && m == tt_move) {
            scores[out_idx] = SCORE_TT;
            tactical[out_idx] = 1;
            ++out_idx;
            continue;
        }

        int macro = Bitboards::MOVE_TO_MACRO[gi.n][m];
        int cell = Bitboards::MOVE_TO_CELL[gi.n][m];
        uint32_t bit = 1u << cell;

        int32_t sc = 0;
        bool wins_sub = ((own_win_cells[macro] & bit) != 0u);
        bool draws_sub = !wins_sub && ((own_boards[macro] | opp_boards[macro] | bit) == gi.full_mask);
        if (wins_sub) {
            tactical[out_idx] = 1;
            if (Bitboards::has_won(own_macro | (1u << macro), gi.n)) {
                scores[out_idx] = SCORE_MACRO_WIN;
                ++out_idx;
                continue;
            }
            sc = SCORE_SUB_WIN;
        } else if ((opp_win_cells[macro] & bit) != 0u) {
            tactical[out_idx] = 1;
            if ((opp_win_macro_mask >> macro) & 1u) {
                sc = SCORE_BLOCK_MACRO;
            } else {
                sc = SCORE_BLOCK_SUB;
            }
        } else if (m == k0) {
            sc = SCORE_KILLER_1;
        } else if (m == k1) {
            sc = SCORE_KILLER_2;
        } else if (m == cm) {
            sc = SCORE_COUNTER;
        } else {
            sc = tables.get_history(stm, prev_macro, prev2_macro, m);
            if (cell == center_idx) sc += 250;
            if (macro == center_idx) sc += 150;
        }

        uint32_t next_closed = closed | ((wins_sub || draws_sub) ? (1u << macro) : 0u);
        uint32_t next_opp_macro_threats = opp_win_macro_mask & ~next_closed;
        uint32_t next_opp_board_threats = opp_win_board_mask & ~next_closed;
        if (!wins_sub && !draws_sub && ((opp_win_cells[macro] & bit) != 0u)) {
            if ((opp_win_cells[macro] & ~bit) == 0u) {
                next_opp_board_threats &= ~(1u << macro);
                next_opp_macro_threats &= ~(1u << macro);
            }
        }

        if ((next_closed >> cell) & 1u) {
            if (next_opp_macro_threats != 0u) {
                sc += PENALTY_BLUNDER_LOSS;
                tactical[out_idx] = 0;
            } else if (next_opp_board_threats != 0u) {
                sc += PENALTY_SEND_FREE_SUB;
            } else {
                sc += PENALTY_SEND_FREE;
            }
        } else if ((next_opp_macro_threats >> cell) & 1u) {
            sc += PENALTY_BLUNDER_LOSS;
            tactical[out_idx] = 0;
        } else if ((next_opp_board_threats >> cell) & 1u) {
            sc += PENALTY_SEND_OPP_WIN;
        }

        scores[out_idx] = sc;
        ++out_idx;
    }
    count = out_idx;
}

Move MovePicker::next_move(bool& is_tactical) {
    if (cur >= count) {
        is_tactical = false;
        last_sc = 0;
        return MOVE_NONE;
    }
    int best = cur;
    int32_t best_sc = scores[cur];
    for (int i = cur + 1; i < count; ++i) {
        if (scores[i] > best_sc) {
            best_sc = scores[i];
            best = i;
        }
    }
    if (best != cur) {
        std::swap(moves[cur], moves[best]);
        std::swap(scores[cur], scores[best]);
        std::swap(tactical[cur], tactical[best]);
    }
    is_tactical = (tactical[cur] != 0);
    last_sc = scores[cur];
    return moves[cur++];
}

}
