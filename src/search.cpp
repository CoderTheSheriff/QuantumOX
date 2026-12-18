#include "search.h"

#include "evaluate.h"
#include "movegen.h"
#include "nn3u.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace QuantumOX {

namespace {

int LMR_TABLE[64][MAX_MOVES + 1];
std::atomic<bool> SEARCH_INIT{false};

inline bool is_excluded(Move m, const std::vector<Move>& excluded) {
    for (Move e : excluded) {
        if (e == m) return true;
    }
    return false;
}

inline uint32_t macro_state_hash(const Position& pos) {
    uint32_t h = pos.macro_mask_x() * 0x9E3779B1u;
    h ^= pos.macro_mask_o() * 0x85EBCA77u;
    h ^= pos.macro_mask_draw() * 0xC2B2AE3Du;
    h ^= static_cast<uint32_t>(pos.target()) * 0x27D4EB2Fu;
    h ^= h >> 15;
    return h;
}

inline Move find_immediate_macro_win(const Position& pos) {
    const GridInfo gi = pos.grid_info();
    const Player stm = pos.side_to_move();
    const uint32_t* own_boards = (stm == PLAYER_X) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (stm == PLAYER_X) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (stm == PLAYER_X) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t closed = pos.macro_mask_closed();
    const uint8_t tgt = pos.target();

    if (tgt != TARGET_FREE) {
        if ((closed >> tgt) & 1u) return MOVE_NONE;
        if (!Bitboards::has_won(own_macro | (1u << tgt), gi.n)) return MOVE_NONE;
        uint32_t tc = Bitboards::winning_cells(own_boards[tgt], own_boards[tgt] | opp_boards[tgt], gi.full_mask, gi.n);
        if (tc) {
            return Bitboards::MC_TO_MOVE[gi.n][tgt][Bitboards::lsb(tc)];
        }
        return MOVE_NONE;
    }

    uint32_t open = (~closed) & gi.full_mask;
    while (open) {
        int mb = Bitboards::pop_lsb(open);
        if (!Bitboards::has_won(own_macro | (1u << mb), gi.n)) continue;
        uint32_t tc = Bitboards::winning_cells(own_boards[mb], own_boards[mb] | opp_boards[mb], gi.full_mask, gi.n);
        if (tc) {
            return Bitboards::MC_TO_MOVE[gi.n][mb][Bitboards::lsb(tc)];
        }
    }
    return MOVE_NONE;
}

inline bool has_global_macro_danger(const Position& pos) {
    const GridInfo gi = pos.grid_info();
    const int n = gi.n;
    const uint32_t closed = pos.macro_mask_closed();
    const uint32_t open = (~closed) & gi.full_mask;
    if (!open) return false;

    const uint32_t mx = pos.macro_mask_x();
    const uint32_t mo = pos.macro_mask_o();
    const uint32_t* xb = pos.x_data();
    const uint32_t* ob = pos.o_data();

    uint32_t scan = open;
    while (scan) {
        int mb = Bitboards::pop_lsb(scan);
        uint32_t bit = 1u << mb;
        bool x_crit = Bitboards::has_won(mx | bit, n);
        bool o_crit = Bitboards::has_won(mo | bit, n);
        if (!x_crit && !o_crit) continue;
        uint32_t occ = xb[mb] | ob[mb];
        if (x_crit && Bitboards::winning_cells(xb[mb], occ, gi.full_mask, n) != 0u) return true;
        if (o_crit && Bitboards::winning_cells(ob[mb], occ, gi.full_mask, n) != 0u) return true;
    }
    return false;
}

inline bool has_macro_danger(const Position& pos) {
    const GridInfo gi = pos.grid_info();
    const int n = gi.n;
    const uint32_t closed = pos.macro_mask_closed();
    const uint32_t open = (~closed) & gi.full_mask;
    if (!open) return false;

    const uint32_t mx = pos.macro_mask_x();
    const uint32_t mo = pos.macro_mask_o();
    const uint32_t* xb = pos.x_data();
    const uint32_t* ob = pos.o_data();
    const uint8_t tgt = pos.target();

    if (tgt != TARGET_FREE) {
        if ((closed >> tgt) & 1u) return false;
        uint32_t bit = 1u << tgt;
        bool x_crit = Bitboards::has_won(mx | bit, n);
        bool o_crit = Bitboards::has_won(mo | bit, n);
        if (!x_crit && !o_crit) return false;
        uint32_t occ = xb[tgt] | ob[tgt];
        if (x_crit && Bitboards::winning_cells(xb[tgt], occ, gi.full_mask, n) != 0u) return true;
        if (o_crit && Bitboards::winning_cells(ob[tgt], occ, gi.full_mask, n) != 0u) return true;
        return false;
    }

    uint32_t scan = open;
    while (scan) {
        int mb = Bitboards::pop_lsb(scan);
        uint32_t bit = 1u << mb;
        bool x_crit = Bitboards::has_won(mx | bit, n);
        bool o_crit = Bitboards::has_won(mo | bit, n);
        if (!x_crit && !o_crit) continue;
        uint32_t occ = xb[mb] | ob[mb];
        if (x_crit && Bitboards::winning_cells(xb[mb], occ, gi.full_mask, n) != 0u) return true;
        if (o_crit && Bitboards::winning_cells(ob[mb], occ, gi.full_mask, n) != 0u) return true;
    }
    return false;
}

inline bool is_move_tactical(const Position& pos, Move m) {
    if (m == MOVE_NONE) return false;
    const GridInfo gi = pos.grid_info();
    const int mb = Bitboards::MOVE_TO_MACRO[gi.n][m];
    const int cell = Bitboards::MOVE_TO_CELL[gi.n][m];
    const uint32_t bit = 1u << cell;
    const Player stm = pos.side_to_move();
    const uint32_t own = (stm == PLAYER_X) ? pos.board_x(mb) : pos.board_o(mb);
    const uint32_t opp = (stm == PLAYER_X) ? pos.board_o(mb) : pos.board_x(mb);
    if (Bitboards::has_won(own | bit, gi.n)) return true;
    if (Bitboards::has_won(opp | bit, gi.n)) return true;
    return false;
}

}

namespace Search {

void init() {
    if (SEARCH_INIT.exchange(true)) return;
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m <= MAX_MOVES; ++m) {
            if (d == 0 || m == 0) {
                LMR_TABLE[d][m] = 0;
            } else {
                LMR_TABLE[d][m] = static_cast<int>(1.30 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 1.02);
            }
        }
    }
}

}

Searcher::Searcher(TranspositionTable& tt_ref, std::atomic<bool>& stop_ref)
    : tt(tt_ref),
      global_stop(stop_ref),
      nodes(0),
      seldepth(0),
      thread_id(0),
      local_stop(false) {
    Search::init();
    tables.clear();
}

void Searcher::reset_tables() {
    tables.clear();
}

int64_t Searcher::elapsed_ms() const {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
}

void Searcher::check_limits() {
    if (global_stop.load(std::memory_order_relaxed)) {
        local_stop = true;
        return;
    }
    if (active_limits.max_nodes > 0 && nodes >= active_limits.max_nodes) {
        local_stop = true;
        return;
    }
    if (!active_limits.infinite && active_limits.hard_time_ms > 0 && elapsed_ms() >= active_limits.hard_time_ms) {
        local_stop = true;
    }
}

void Searcher::print_pv_line(int depth, int mpv_idx, Score score, Player stm, const std::vector<Move>& pv_moves) const {
    int64_t ms = elapsed_ms();
    int64_t safe_ms = ms > 0 ? ms : 1;
    uint64_t nps = (nodes * 1000ULL) / static_cast<uint64_t>(safe_ms);
    int used_hash = tt.hashfull();
    Score display_score = (stm == PLAYER_X) ? score : -score;

    std::cout << "depth " << depth
              << " actdepth " << seldepth
              << " multipv " << mpv_idx
              << " nodes " << nodes
              << " nps " << nps
              << " score ";
    if (is_win_score(display_score)) {
        int fm = win_full_moves(display_score);
        if (fm >= 0) {
            std::cout << "win " << fm;
        } else {
            std::cout << "-win " << (-fm);
        }
    } else {
        std::cout << "cb " << display_score;
    }
    std::cout << " usedhash " << used_hash
              << " tbhits 0"
              << " time " << ms
              << " moves";
    for (Move m : pv_moves) {
        std::cout << " " << move_to_string(m);
    }
    std::cout << std::endl;
}

Score Searcher::qsearch(Position& pos, Score alpha, Score beta, int ply, int qply) {
    ++nodes;
    if ((nodes & 1023ULL) == 0) {
        check_limits();
        if (local_stop) return SCORE_ZERO;
    }

    if (ply > seldepth) seldepth = ply;

    GameResult res = pos.game_result();
    if (res != RESULT_ONGOING) {
        if (res == RESULT_DRAW) return SCORE_DRAW;
        Player winner = (res == RESULT_X_WIN) ? PLAYER_X : PLAYER_O;
        return (winner == pos.side_to_move()) ? win_in(ply) : loss_in(ply);
    }

    if (ply >= MAX_PLY - 1) {
        return Eval::evaluate(pos);
    }

    alpha = std::max(alpha, loss_in(ply));
    beta = std::min(beta, win_in(ply + 1));
    if (alpha >= beta) return alpha;

    Move win_mv = find_immediate_macro_win(pos);
    if (win_mv != MOVE_NONE) {
        Score ws = win_in(ply + 1);
        tt.store(pos.key(), win_mv, ws, ws, 0, BOUND_EXACT, ply);
        return ws;
    }

    const bool pv_node = (beta - alpha) > 1;
    const Score orig_alpha = alpha;
    const Key key = pos.key();
    TTEntry tte{};
    bool tt_hit = tt.probe(key, tte);
    Move tt_move = MOVE_NONE;
    Score tt_score = SCORE_NONE;

    if (tt_hit) {
        if (tte.best_move != MOVE_NONE && pos.is_legal(tte.best_move)) {
            tt_move = tte.best_move;
        }
        tt_score = TranspositionTable::score_from_tt(tte.score, ply);
        if (!pv_node && tte.depth >= -1) {
            Bound b = tte.bound();
            if (b == BOUND_EXACT) return tt_score;
            if (b == BOUND_LOWER && tt_score >= beta) return tt_score;
            if (b == BOUND_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    Score raw_eval = (tt_hit && tte.static_eval != SCORE_NONE) ? tte.static_eval : Eval::evaluate(pos);
    Score stand_pat = std::clamp<Score>(raw_eval + tables.get_corr(pos.side_to_move(), macro_state_hash(pos)),
                                        -(SCORE_WIN_MAX_PLY - 1), SCORE_WIN_MAX_PLY - 1);
    if (tt_hit && !is_win_score(tt_score)) {
        Bound b = tte.bound();
        if (b == BOUND_EXACT || (b == BOUND_LOWER && tt_score > stand_pat) || (b == BOUND_UPPER && tt_score < stand_pat)) {
            stand_pat = tt_score;
        }
    }

    if (stand_pat >= beta) return stand_pat;
    if (stand_pat > alpha) alpha = stand_pat;

    const bool is_endgame = Bitboards::popcount(pos.macro_mask_closed()) >= 4;
    const bool in_danger = has_global_macro_danger(pos);
    const int max_qply = (is_endgame || in_danger) ? 8 : 4;
    if (qply >= max_qply) return alpha;

    Move prev_move = (ply > 0) ? move_stack[ply - 1] : pos.last_move();
    Move prev2_move = (ply > 1) ? move_stack[ply - 2] : MOVE_NONE;
    const int danger_qcap = (is_endgame || in_danger) ? 4 : 2;
    MovePicker picker(pos, tables, tt_move, prev_move, prev2_move, ply, true, in_danger && qply < danger_qcap);

    Move best_move = MOVE_NONE;
    Score best_score = stand_pat;
    bool is_tac = false;
    Move m = MOVE_NONE;
    while ((m = picker.next_move(is_tac)) != MOVE_NONE) {
        move_stack[ply] = m;
        pos.make_move(m);
        tt.prefetch(pos.key());
        Score score = -qsearch(pos, -beta, -alpha, ply + 1, qply + 1);
        pos.unmake_move();

        if (local_stop) return SCORE_ZERO;
        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (is_win_score(best_score) || (pv_node && best_score > orig_alpha)) {
        Bound bound = (best_score >= beta) ? BOUND_LOWER : BOUND_EXACT;
        tt.store(key, best_move, best_score, raw_eval, -1, bound, ply);
    }
    return best_score;
}

Score Searcher::negamax(Position& pos, Depth depth, Score alpha, Score beta, int ply, bool cutnode, Move excluded_move, bool allow_null) {
    pv_length[ply] = 0;

    if (ply > seldepth) seldepth = ply;

    GameResult res = pos.game_result();
    if (res != RESULT_ONGOING) {
        ++nodes;
        if (res == RESULT_DRAW) return SCORE_DRAW;
        Player winner = (res == RESULT_X_WIN) ? PLAYER_X : PLAYER_O;
        return (winner == pos.side_to_move()) ? win_in(ply) : loss_in(ply);
    }

    if (ply >= MAX_PLY - 1) {
        ++nodes;
        return Eval::evaluate(pos);
    }

    if (depth <= 0) {
        return qsearch(pos, alpha, beta, ply, 0);
    }

    ++nodes;
    if ((nodes & 1023ULL) == 0) {
        check_limits();
        if (local_stop) return SCORE_ZERO;
    }

    const bool pv_node = (beta - alpha) > 1;
    const Score orig_alpha = alpha;

    alpha = std::max(alpha, loss_in(ply));
    beta = std::min(beta, win_in(ply + 1));
    if (alpha >= beta) return alpha;

    if (ply > 0 && excluded_move == MOVE_NONE) {
        Move win_mv = find_immediate_macro_win(pos);
        if (win_mv != MOVE_NONE) {
            Score ws = win_in(ply + 1);
            if (pv_node) {
                pv_table[ply][0] = win_mv;
                pv_length[ply] = 1;
            }
            tt.store(pos.key(), win_mv, ws, ws, depth, BOUND_EXACT, ply);
            return ws;
        }
    }

    const Key key = pos.key();
    TTEntry tte{};
    bool tt_hit = (excluded_move == MOVE_NONE) && tt.probe(key, tte);
    Move tt_move = MOVE_NONE;
    Score tt_score = SCORE_NONE;

    if (tt_hit) {
        if (tte.best_move != MOVE_NONE && pos.is_legal(tte.best_move)) {
            tt_move = tte.best_move;
        }
        tt_score = TranspositionTable::score_from_tt(tte.score, ply);

        if (!pv_node && tte.depth >= depth) {
            Bound b = tte.bound();
            if (b == BOUND_EXACT) return tt_score;
            if (b == BOUND_LOWER && tt_score >= beta) return tt_score;
            if (b == BOUND_UPPER && tt_score <= alpha) return tt_score;
        }
    }

    const Player stm = pos.side_to_move();
    const uint32_t mhash = macro_state_hash(pos);
    const bool is_endgame = Bitboards::popcount(pos.macro_mask_closed()) >= 4;
    const bool in_danger = has_global_macro_danger(pos);

    Score raw_eval = SCORE_NONE;
    if (tt_hit && tte.static_eval != SCORE_NONE) {
        raw_eval = tte.static_eval;
    } else {
        raw_eval = Eval::evaluate(pos);
    }

    Score static_eval = std::clamp<Score>(raw_eval + tables.get_corr(stm, mhash),
                                          -(SCORE_WIN_MAX_PLY - 1), SCORE_WIN_MAX_PLY - 1);
    Score eval = static_eval;
    if (tt_hit && !is_win_score(tt_score)) {
        Bound b = tte.bound();
        if (b == BOUND_EXACT || (b == BOUND_LOWER && tt_score > eval) || (b == BOUND_UPPER && tt_score < eval)) {
            eval = tt_score;
        }
    }
    eval_stack[ply] = static_eval;

    const bool improving = (ply >= 2 && eval_stack[ply] > eval_stack[ply - 2]);
    const bool tt_tactical = is_move_tactical(pos, tt_move);

    Move prev_move = (ply > 0) ? move_stack[ply - 1] : pos.last_move();
    Move prev2_move = (ply > 1) ? move_stack[ply - 2] : MOVE_NONE;

    if (!pv_node && !in_danger && excluded_move == MOVE_NONE && !is_win_score(beta) && pos.target() != TARGET_FREE) {
        if (depth <= 11) {
            Score rfp_margin = static_cast<Score>(66 * depth - (improving ? 20 : 0) - (cutnode ? 20 : 0));
            if (eval - rfp_margin >= beta) {
                return eval;
            }
        }

        if (depth <= 4 && !is_win_score(alpha)) {
            Score razor_margin = static_cast<Score>(160 * depth + 55);
            if (eval + razor_margin <= alpha) {
                Score q = qsearch(pos, alpha, alpha + 1, ply, 0);
                if (local_stop) return SCORE_ZERO;
                if (q <= alpha) return q;
            }
        }

        if (allow_null && depth >= 3 && ply > 0 && eval >= beta && static_eval >= beta - 30 && !tt_tactical) {
            Depth R = static_cast<Depth>(3 + depth / 3 + std::min<int>((eval - beta) / 100, 4));
            move_stack[ply] = MOVE_NONE;
            pos.make_null_move();
            Score null_score = -negamax(pos, depth - R, -beta, -beta + 1, ply + 1, !cutnode, MOVE_NONE, false);
            pos.unmake_null_move();
            if (local_stop) return SCORE_ZERO;

            if (null_score >= beta) {
                if (is_win_score(null_score)) null_score = beta;
                if (depth < 14) return null_score;
                Score v = negamax(pos, depth - R, beta - 1, beta, ply, false, MOVE_NONE, false);
                if (local_stop) return SCORE_ZERO;
                if (v >= beta) return null_score;
            }
        }
    }

    if (!pv_node && !in_danger && excluded_move == MOVE_NONE && depth >= 5 && !is_win_score(beta)) {
        Score pc_beta = std::min<Score>(SCORE_WIN_MAX_PLY - 1, beta + 160 - (improving ? 30 : 0));
        if (!tt_hit || tte.depth < depth - 3 || tt_score >= pc_beta) {
            MovePicker pc_picker(pos, tables, tt_move, prev_move, prev2_move, ply, true, true);
            bool pc_tac = false;
            Move pcm = MOVE_NONE;
            while ((pcm = pc_picker.next_move(pc_tac)) != MOVE_NONE) {
                move_stack[ply] = pcm;
                pos.make_move(pcm);
                tt.prefetch(pos.key());
                Score pc_score = -qsearch(pos, -pc_beta, -pc_beta + 1, ply + 1, 0);
                if (!local_stop && pc_score >= pc_beta) {
                    pc_score = -negamax(pos, depth - 4, -pc_beta, -pc_beta + 1, ply + 1, !cutnode, MOVE_NONE, false);
                }
                pos.unmake_move();
                if (local_stop) return SCORE_ZERO;
                if (pc_score >= pc_beta) {
                    tt.store(key, pcm, pc_score, raw_eval, static_cast<Depth>(depth - 3), BOUND_LOWER, ply);
                    return pc_score;
                }
            }
        }
    }

    if (depth >= 4 && tt_move == MOVE_NONE && excluded_move == MOVE_NONE) {
        depth -= (depth >= 8 && cutnode) ? 2 : 1;
    }

    const GridInfo gi = pos.grid_info();
    const int prev_macro = (prev_move != MOVE_NONE && prev_move <= MAX_CELLS)
        ? Bitboards::MOVE_TO_MACRO[gi.n][prev_move]
        : -1;
    const int prev2_macro = (prev2_move != MOVE_NONE && prev2_move <= MAX_CELLS)
        ? Bitboards::MOVE_TO_MACRO[gi.n][prev2_move]
        : -1;
    const Move countermove = (prev_move != MOVE_NONE && prev_move <= MAX_CELLS) ? tables.countermoves[prev_move] : MOVE_NONE;

    const uint32_t own_macro_before = (stm == PLAYER_X) ? pos.macro_mask_x() : pos.macro_mask_o();
    const bool singular_reply = (pos.target() != TARGET_FREE) &&
        (Bitboards::popcount((~pos.board_occ(pos.target())) & gi.full_mask) == 1);

    Move best_move = MOVE_NONE;
    Score best_score = -SCORE_INFINITE;
    int moves_searched = 0;
    Move quiets_tried[MAX_MOVES];
    int quiet_count = 0;

    auto search_move = [&](Move m, bool is_tac, int32_t move_score, bool is_killer) -> bool {
        Depth singular_ext = 0;
        if (depth >= 8 && ply > 0 && excluded_move == MOVE_NONE && m == tt_move &&
            tt_hit && tte.depth >= depth - 3 &&
            (tte.bound() == BOUND_LOWER || tte.bound() == BOUND_EXACT) &&
            !is_win_score(tt_score)) {
            Score s_beta = std::max<Score>(-SCORE_WIN_MAX_PLY + 1, tt_score - 2 * depth);
            Depth s_depth = static_cast<Depth>((depth - 1) / 2);
            Score s_score = negamax(pos, s_depth, s_beta - 1, s_beta, ply, cutnode, tt_move, false);
            if (local_stop) return true;
            if (s_score < s_beta) {
                if (is_endgame || ply < depth + 10) {
                    singular_ext = 1;
                }
                if (is_endgame && !pv_node && s_score < s_beta - 90 && ply < MAX_PLY - 16) {
                    singular_ext = 2;
                }
            } else if (s_beta >= beta) {
                best_score = s_beta;
                best_move = m;
                return true;
            } else if (tt_score >= beta) {
                singular_ext = -1;
            }
        }

        move_stack[ply] = m;
        pos.make_move(m);
        tt.prefetch(pos.key());

        uint32_t own_macro_after = (stm == PLAYER_X) ? pos.macro_mask_x() : pos.macro_mask_o();
        bool won_subboard = (own_macro_after != own_macro_before);
        bool gave_free_move = (pos.target() == TARGET_FREE && !pos.is_terminal());

        Depth ext = singular_ext;
        if (ext == 0 && ply < MAX_PLY - 10) {
            if ((singular_reply || (won_subboard && depth <= 5 && (pv_node || in_danger || is_endgame))) && (is_endgame || ply < depth + 6)) {
                ext = 1;
            } else if (in_danger && pv_node && depth <= 5 && (is_endgame || ply < depth + 6)) {
                ext = 1;
            }
        }
        Depth new_depth = depth - 1 + ext;

        Score score = SCORE_ZERO;
        if (moves_searched == 0) {
            score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, false, MOVE_NONE, true);
        } else {
            Depth r = 0;
            if (depth >= 2 && moves_searched >= (pv_node ? 2 : 1) && !won_subboard) {
                int d_idx = std::min<int>(depth, 63);
                int m_idx = std::min<int>(moves_searched, MAX_MOVES);
                int hist = tables.get_history(stm, prev_macro, prev2_macro, m);
                r = static_cast<Depth>(LMR_TABLE[d_idx][m_idx]);
                if (!pv_node) ++r;
                if (!pv_node && cutnode) ++r;
                if (!improving) ++r;
                if (tt_tactical) ++r;
                if (!pv_node && eval + 110 < alpha) ++r;
                if (pv_node) --r;
                if (in_danger) --r;
                if (is_tac) --r;
                if (is_killer) --r;
                if (gave_free_move) --r;
                if (m == countermove) --r;
                r = static_cast<Depth>(r - (hist / 3072));
                if (move_score <= BLUNDER_SCORE_CUTOFF) r += 2;
                if (r > new_depth - 1) r = new_depth - 1;
                if (r < 0) r = 0;
            }

            score = -negamax(pos, new_depth - r, -alpha - 1, -alpha, ply + 1, true, MOVE_NONE, true);
            if (!local_stop && score > alpha && r > 0) {
                bool do_deeper = score > (best_score + 75 + 18 * (new_depth - r)) && (is_endgame || ply < depth + 8);
                bool do_shallower = score < best_score + new_depth;
                Depth adj_depth = new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0);
                if (adj_depth < 1) adj_depth = 1;
                score = -negamax(pos, adj_depth, -alpha - 1, -alpha, ply + 1, !cutnode, MOVE_NONE, true);
            }
            if (!local_stop && score > alpha && score < beta) {
                score = -negamax(pos, new_depth, -beta, -alpha, ply + 1, false, MOVE_NONE, true);
            }
        }

        pos.unmake_move();
        if (local_stop) return true;

        ++moves_searched;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                if (pv_node) {
                    pv_table[ply][0] = m;
                    int child_len = pv_length[ply + 1];
                    if (child_len > 0) {
                        std::memcpy(&pv_table[ply][1], &pv_table[ply + 1][0], static_cast<size_t>(child_len) * sizeof(Move));
                    }
                    pv_length[ply] = child_len + 1;
                }

                if (alpha >= beta) {
                    if (!is_tac && !won_subboard) {
                        tables.update_killer(ply, m);
                        tables.update_counter(prev_move, m);
                        int bonus = depth * depth + depth;
                        tables.update_history(stm, prev_macro, prev2_macro, m, bonus);
                        for (int q = 0; q < quiet_count; ++q) {
                            tables.update_history(stm, prev_macro, prev2_macro, quiets_tried[q], -bonus);
                        }
                    }
                    return true;
                }
            }
        }

        if (!is_tac && !won_subboard && quiet_count < MAX_MOVES) {
            quiets_tried[quiet_count++] = m;
        }
        return false;
    };

    Move skip_tt = MOVE_NONE;
    if (tt_move != MOVE_NONE && excluded_move == MOVE_NONE) {
        skip_tt = tt_move;
        bool tt_killer = (tt_move == tables.killers[ply][0] || tt_move == tables.killers[ply][1]);
        if (search_move(tt_move, tt_tactical, 12000000, tt_killer)) {
            if (local_stop) return SCORE_ZERO;
            if (best_score >= beta) {
                if (depth >= 2 || pv_node || is_win_score(best_score)) {
                    tt.store(key, best_move, best_score, raw_eval, depth, BOUND_LOWER, ply);
                }
                return best_score;
            }
        }
    }

    MovePicker picker(pos, tables, tt_move, prev_move, prev2_move, ply, false, false, skip_tt);
    if (skip_tt == MOVE_NONE && picker.total_count() == 0) {
        return excluded_move != MOVE_NONE ? alpha : SCORE_DRAW;
    }

    bool is_tac = false;
    Move m = MOVE_NONE;
    while ((m = picker.next_move(is_tac)) != MOVE_NONE) {
        if (m == excluded_move) continue;

        bool is_killer = (m == tables.killers[ply][0] || m == tables.killers[ply][1]);
        int32_t m_score = picker.last_score();

        if (!pv_node && !in_danger && moves_searched > 0 && best_score > -SCORE_WIN_MAX_PLY && !is_tac && !is_killer) {
            if (depth <= 11) {
                int lmp_limit = std::max(2, (2 + (depth * depth * 2) / 3) / (improving ? 1 : 2));
                if (moves_searched >= lmp_limit) continue;
            }
            if (depth <= 11 && !is_win_score(alpha)) {
                int lmr_r = LMR_TABLE[std::min<int>(depth, 63)][std::min<int>(moves_searched, MAX_MOVES)];
                int lmr_d = std::max<int>(0, depth - lmr_r);
                if (lmr_d <= 9) {
                    Score fp_margin = static_cast<Score>(65 * lmr_d + 55 + (improving ? 20 : 0));
                    if (eval + fp_margin <= alpha) continue;
                }
            }
            if (depth <= 7) {
                int32_t hist = tables.get_history(stm, prev_macro, prev2_macro, m);
                if (hist < -1024 * depth) continue;
            }
            if (depth <= 6 && m_score <= BLUNDER_SCORE_CUTOFF) {
                continue;
            }
        }

        if (search_move(m, is_tac, m_score, is_killer)) {
            if (local_stop) return SCORE_ZERO;
            break;
        }
    }

    if (moves_searched == 0) {
        return excluded_move != MOVE_NONE ? alpha : SCORE_DRAW;
    }

    if (excluded_move == MOVE_NONE) {
        Bound bound = (best_score >= beta) ? BOUND_LOWER : (best_score > orig_alpha ? BOUND_EXACT : BOUND_UPPER);
        if (depth >= 3 || pv_node || is_win_score(best_score) || (depth == 2 && bound != BOUND_UPPER)) {
            tt.store(key, best_move, best_score, raw_eval, depth, bound, ply);
        }

        if (!in_danger && !is_win_score(best_score) && !is_win_score(static_eval) &&
            (bound == BOUND_EXACT ||
             (bound == BOUND_LOWER && best_score > static_eval) ||
             (bound == BOUND_UPPER && best_score < static_eval))) {
            tables.update_corr(stm, mhash, best_score - raw_eval, std::min<int>(depth + 1, 16));
        }
    }

    return best_score;
}

SearchResult Searcher::search(Position& pos, const SearchLimits& limits, int tid) {
    SearchResult result;
    active_limits = limits;
    thread_id = tid;
    nodes = 0;
    seldepth = 0;
    local_stop = false;
    start_time = std::chrono::steady_clock::now();

    if (tid == 0 && limits.print_info) {
        if (limits.threads <= 1) {
            std::cout << "info Using 1 thread" << std::endl;
        } else {
            std::cout << "info Using " << limits.threads << " threads" << std::endl;
        }
        if (pos.grid_size() == GRID_3X3 && NN3U::is_loaded()) {
            std::cout << "info NN3U Evaluation using " << NN3U::info_string() << std::endl;
        }
    }

    if (pos.is_terminal()) {
        result.best_move = MOVE_NONE;
        result.ponder_move = MOVE_NONE;
        result.score = SCORE_DRAW;
        result.time_ms = elapsed_ms();
        return result;
    }

    MoveList root_all;
    MoveGen::generate_legal(pos, root_all);
    if (root_all.empty()) {
        result.best_move = MOVE_NONE;
        result.time_ms = elapsed_ms();
        return result;
    }

    std::vector<Move> root_moves;
    if (!limits.search_moves.empty()) {
        for (Move cand : limits.search_moves) {
            if (pos.is_legal(cand)) {
                bool dup = false;
                for (Move ex : root_moves) {
                    if (ex == cand) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) root_moves.push_back(cand);
            }
        }
    } else {
        TTEntry init_tte{};
        Move init_tt_mv = MOVE_NONE;
        if (tt.probe(pos.key(), init_tte) && init_tte.best_move != MOVE_NONE && pos.is_legal(init_tte.best_move)) {
            init_tt_mv = init_tte.best_move;
        }
        MovePicker root_picker(pos, tables, init_tt_mv, pos.last_move(), MOVE_NONE, 0, false, false);
        root_moves.reserve(static_cast<size_t>(root_picker.total_count()));
        bool dummy_tac = false;
        Move rm = MOVE_NONE;
        while ((rm = root_picker.next_move(dummy_tac)) != MOVE_NONE) {
            root_moves.push_back(rm);
        }
    }

    if (root_moves.empty()) {
        result.best_move = MOVE_NONE;
        result.time_ms = elapsed_ms();
        return result;
    }

    tables.decay_history();
    if (tid == 0) tt.new_search();

    int max_depth = std::clamp(limits.max_depth, 1, MAX_PLY - 2);
    int multipv = std::clamp(limits.multipv, 1, static_cast<int>(root_moves.size()));
    const bool use_dynamic_tm = (!limits.infinite && limits.soft_time_ms > 0 && limits.hard_time_ms > limits.soft_time_ms && multipv == 1);

    result.best_move = root_moves[0];
    Score prev_best_score = SCORE_ZERO;
    Move prev_best_move = MOVE_NONE;
    int stable_iters = 0;
    int64_t dynamic_soft_ms = limits.soft_time_ms;
    uint64_t root_move_nodes[MAX_CELLS + 1] = {};

    for (int depth = 1; depth <= max_depth; ++depth) {
        if (depth > 1 && local_stop) break;

        seldepth = depth;
        int64_t iter_start_ms = elapsed_ms();

        std::vector<Move> excluded;
        excluded.reserve(static_cast<size_t>(multipv));

        bool iteration_aborted = false;

        for (int mpv = 1; mpv <= multipv; ++mpv) {
            Score alpha = -SCORE_INFINITE;
            Score beta = SCORE_INFINITE;
            Score delta = 25;

            if (depth >= 4 && mpv == 1 && !is_win_score(prev_best_score)) {
                alpha = std::max<Score>(-SCORE_INFINITE, prev_best_score - delta);
                beta = std::min<Score>(SCORE_INFINITE, prev_best_score + delta);
            }

            Move iter_best = MOVE_NONE;
            Score iter_score = -SCORE_INFINITE;
            std::vector<Move> iter_pv;

            while (true) {
                Score cur_alpha = alpha;
                Score cur_beta = beta;
                Score best_sc = -SCORE_INFINITE;
                Move best_mv = MOVE_NONE;
                std::vector<Move> best_pv;

                TTEntry root_tte{};
                Move root_tt_move = MOVE_NONE;
                if (tt.probe(pos.key(), root_tte) && root_tte.best_move != MOVE_NONE && pos.is_legal(root_tte.best_move)) {
                    root_tt_move = root_tte.best_move;
                }

                std::vector<Move> ordered;
                ordered.reserve(root_moves.size());
                if (iter_best != MOVE_NONE && !is_excluded(iter_best, excluded)) {
                    ordered.push_back(iter_best);
                }
                if (mpv == 1 && result.best_move != MOVE_NONE && !is_excluded(result.best_move, excluded) && !is_excluded(result.best_move, ordered)) {
                    ordered.push_back(result.best_move);
                }
                if (root_tt_move != MOVE_NONE && !is_excluded(root_tt_move, excluded) && !is_excluded(root_tt_move, ordered)) {
                    ordered.push_back(root_tt_move);
                }
                for (Move rm : root_moves) {
                    if (!is_excluded(rm, excluded) && !is_excluded(rm, ordered)) {
                        ordered.push_back(rm);
                    }
                }

                const bool root_danger = has_macro_danger(pos);
                int searched = 0;
                for (Move m : ordered) {
                    const uint64_t nodes_before = nodes;
                    const bool m_tac = is_move_tactical(pos, m);
                    move_stack[0] = m;
                    pos.make_move(m);
                    tt.prefetch(pos.key());

                    Score sc = SCORE_ZERO;
                    Depth base_d = static_cast<Depth>(depth - 1);
                    if (searched == 0) {
                        sc = -negamax(pos, base_d, -cur_beta, -cur_alpha, 1, false, MOVE_NONE, true);
                    } else {
                        Depth r = 0;
                        if (depth >= 3 && searched >= 2 && !root_danger) {
                            int d_idx = std::min<int>(depth, 63);
                            int m_idx = std::min<int>(searched, MAX_MOVES);
                            int raw_r = LMR_TABLE[d_idx][m_idx] - (m_tac ? 2 : 0);
                            r = static_cast<Depth>(std::max<int>(0, raw_r));
                            if (r > base_d - 1) r = base_d - 1;
                        }
                        sc = -negamax(pos, static_cast<Depth>(base_d - r), -cur_alpha - 1, -cur_alpha, 1, true, MOVE_NONE, true);
                        if (!local_stop && sc > cur_alpha && r > 0) {
                            sc = -negamax(pos, base_d, -cur_alpha - 1, -cur_alpha, 1, true, MOVE_NONE, true);
                        }
                        if (!local_stop && sc > cur_alpha && sc < cur_beta) {
                            sc = -negamax(pos, base_d, -cur_beta, -cur_alpha, 1, false, MOVE_NONE, true);
                        }
                    }

                    pos.unmake_move();
                    if (m <= MAX_CELLS) {
                        root_move_nodes[m] += (nodes - nodes_before);
                    }
                    if (local_stop && depth > 1) {
                        iteration_aborted = true;
                        break;
                    }

                    ++searched;

                    if (sc > best_sc) {
                        best_sc = sc;
                        best_mv = m;
                        best_pv.clear();
                        best_pv.push_back(m);
                        for (int i = 0; i < pv_length[1]; ++i) {
                            best_pv.push_back(pv_table[1][i]);
                        }
                        if (sc > cur_alpha) {
                            cur_alpha = sc;
                            if (cur_alpha >= cur_beta) break;
                        }
                    }
                }

                if (iteration_aborted) break;

                iter_best = best_mv;
                iter_score = best_sc;
                iter_pv = best_pv;

                if (best_sc <= alpha && alpha > -SCORE_INFINITE) {
                    beta = (alpha + beta) / 2;
                    delta = std::min<Score>(delta + delta / 2 + 5, SCORE_INFINITE);
                    alpha = std::max<Score>(-SCORE_INFINITE, best_sc - delta);
                    if (delta >= 1500) alpha = -SCORE_INFINITE;
                } else if (best_sc >= beta && beta < SCORE_INFINITE) {
                    delta = std::min<Score>(delta + delta / 2 + 5, SCORE_INFINITE);
                    beta = std::min<Score>(SCORE_INFINITE, best_sc + delta);
                    if (delta >= 1500) beta = SCORE_INFINITE;
                } else {
                    break;
                }
            }

            if (iteration_aborted) break;

            if (iter_best != MOVE_NONE) {
                excluded.push_back(iter_best);
                if (mpv == 1) {
                    auto it = std::find(root_moves.begin(), root_moves.end(), iter_best);
                    if (it != root_moves.end() && it != root_moves.begin()) {
                        root_moves.erase(it);
                        root_moves.insert(root_moves.begin(), iter_best);
                    }

                    bool score_dropped = (depth >= 5 && iter_score < prev_best_score - 35);
                    bool move_changed = (prev_best_move != MOVE_NONE && iter_best != prev_best_move);
                    if (move_changed) {
                        stable_iters = 0;
                    } else if (prev_best_move != MOVE_NONE) {
                        ++stable_iters;
                    }

                    if (use_dynamic_tm && depth >= 4) {
                        double factor = 1.0;
                        if (move_changed) {
                            factor *= 1.35;
                        } else if (stable_iters >= 6) {
                            factor *= 0.62;
                        } else if (stable_iters >= 4) {
                            factor *= 0.74;
                        } else if (stable_iters >= 2) {
                            factor *= 0.86;
                        }

                        if (score_dropped) {
                            int drop = prev_best_score - iter_score;
                            factor *= (drop > 120) ? 1.45 : 1.25;
                        } else if (depth >= 6 && std::abs(iter_score - prev_best_score) <= 10) {
                            factor *= 0.92;
                        }

                        if (nodes > 0 && iter_best <= MAX_CELLS) {
                            double best_frac = static_cast<double>(root_move_nodes[iter_best]) / static_cast<double>(nodes);
                            if (best_frac > 0.78 && stable_iters >= 2) {
                                factor *= 0.72;
                            } else if (best_frac < 0.45) {
                                factor *= 1.22;
                            }
                        }

                        int64_t scaled = static_cast<int64_t>(static_cast<double>(limits.soft_time_ms) * factor);
                        int64_t min_soft = std::max<int64_t>(1, (limits.soft_time_ms * 35) / 100);
                        int64_t max_soft = std::min<int64_t>(limits.hard_time_ms, (limits.soft_time_ms * 18) / 10);
                        dynamic_soft_ms = std::clamp<int64_t>(scaled, min_soft, std::max(min_soft, max_soft));
                    }

                    result.best_move = iter_best;
                    result.ponder_move = (iter_pv.size() >= 2) ? iter_pv[1] : MOVE_NONE;
                    result.score = iter_score;
                    result.depth = depth;
                    result.actdepth = std::max(seldepth, depth);
                    result.pv = iter_pv;
                    prev_best_score = iter_score;
                    prev_best_move = iter_best;
                    tt.store(pos.key(), iter_best, iter_score, Eval::evaluate(pos), static_cast<Depth>(depth), BOUND_EXACT, 0);
                }
                if (tid == 0 && limits.print_info) {
                    print_pv_line(depth, mpv, iter_score, pos.side_to_move(), iter_pv);
                }
            }
        }

        if (iteration_aborted) break;

        int64_t now_ms = elapsed_ms();
        int64_t last_iter_ms = now_ms - iter_start_ms;

        if (use_dynamic_tm) {
            if (root_moves.size() == 1 && depth >= 2) {
                break;
            }
            if (depth >= 5 && is_win_score(result.score) && result.score > 0 && stable_iters >= 2) {
                break;
            }
            if (now_ms >= dynamic_soft_ms) {
                break;
            }
            if (depth >= 6 && last_iter_ms > 0 && (now_ms + (last_iter_ms * 15) / 10) > limits.hard_time_ms) {
                break;
            }
            if (depth >= 7 && stable_iters >= 2 && last_iter_ms > 0 &&
                now_ms >= (dynamic_soft_ms * 55) / 100 &&
                (now_ms + (last_iter_ms * 15) / 10) > dynamic_soft_ms) {
                break;
            }
        } else if (!limits.infinite && dynamic_soft_ms > 0 && now_ms >= dynamic_soft_ms) {
            break;
        }

        if (limits.win_moves > 0 && is_win_score(result.score) && result.score > 0) {
            int fm = win_full_moves(result.score);
            if (fm > 0 && fm <= limits.win_moves) break;
        }

        if (limits.max_nodes > 0 && nodes >= limits.max_nodes) {
            break;
        }
    }

    result.nodes = nodes;
    result.actdepth = std::max(seldepth, result.depth);
    result.time_ms = elapsed_ms();
    return result;
}

}