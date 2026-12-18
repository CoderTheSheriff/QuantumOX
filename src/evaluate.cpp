#include "evaluate.h"

#include "nn3u.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>

namespace QuantumOX::Eval {

namespace {

constexpr double E_MIN = 0.00001;
constexpr double E_MAX = 0.99999;

struct GridEvalTables {
    int line_count;
    uint32_t lines[12];
    int cell_line_weight[MAX_MINIBOARDS];
    int total_weight_sum;
    int center_cell;
    bool ready;
};

GridEvalTables GRID_TABLES[6] = {};
double K_TABLE[6] = {0.0, 0.0, 0.0, 588.45, 887.95, 1450.0};
std::atomic<bool> INIT_DONE{false};
std::mutex K_MUTEX;

constexpr int SUB_LINE_SCORE[6][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0},
    {0, 5, 42, 0, 0, 0},
    {0, 4, 16, 48, 0, 0},
    {0, 3, 11, 28, 56, 0}
};

constexpr int MACRO_LINE_SCORE[6][6] = {
    {0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0},
    {0, 32, 260, 0, 0, 0},
    {0, 30, 105, 310, 0, 0},
    {0, 26, 78, 185, 380, 0}
};

void build_grid_tables(int n) {
    GridEvalTables& t = GRID_TABLES[n];
    if (t.ready) return;
    int n2 = n * n;
    int idx = 0;
    for (int r = 0; r < n; ++r) {
        uint32_t m = 0;
        for (int c = 0; c < n; ++c) m |= 1u << (r * n + c);
        t.lines[idx++] = m;
    }
    for (int c = 0; c < n; ++c) {
        uint32_t m = 0;
        for (int r = 0; r < n; ++r) m |= 1u << (r * n + c);
        t.lines[idx++] = m;
    }
    uint32_t d1 = 0, d2 = 0;
    for (int i = 0; i < n; ++i) {
        d1 |= 1u << (i * n + i);
        d2 |= 1u << (i * n + (n - 1 - i));
    }
    t.lines[idx++] = d1;
    t.lines[idx++] = d2;
    t.line_count = idx;

    t.total_weight_sum = 0;
    for (int cell = 0; cell < n2; ++cell) {
        int w = 0;
        uint32_t bit = 1u << cell;
        for (int l = 0; l < t.line_count; ++l) {
            if (t.lines[l] & bit) ++w;
        }
        t.cell_line_weight[cell] = w;
        t.total_weight_sum += w;
    }
    t.center_cell = (n / 2) * n + (n / 2);
    t.ready = true;
}

inline void ensure_tables() {
    if (INIT_DONE.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(K_MUTEX);
    if (INIT_DONE.load(std::memory_order_relaxed)) return;
    Bitboards::init();
    build_grid_tables(3);
    build_grid_tables(4);
    build_grid_tables(5);
    INIT_DONE.store(true, std::memory_order_release);
}

struct LocalSummary {
    int32_t score;
    int own_threats;
    int opp_threats;
    int own_near;
    int opp_near;
    uint32_t own_threat_cells;
    uint32_t opp_threat_cells;
};

inline LocalSummary eval_subboard(uint32_t own, uint32_t opp, int n, const GridEvalTables& t) {
    LocalSummary out{0, 0, 0, 0, 0, 0u, 0u};
    uint32_t occ = own | opp;
    if (occ == 0u) return out;

    if (n == 3) {
        const uint32_t om = own & 0x1FFu;
        const uint32_t em = opp & 0x1FFu;
        const uint32_t own_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[em]) & 0xFFu;
        const uint32_t opp_free = static_cast<uint32_t>(~Bitboards::LINE_OCC_3[om]) & 0xFFu;

        const int own_1 = Bitboards::popcount(static_cast<uint32_t>(Bitboards::LINE_ONE_3[om]) & own_free);
        const int own_2 = Bitboards::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[om]) & own_free);
        const int opp_1 = Bitboards::popcount(static_cast<uint32_t>(Bitboards::LINE_ONE_3[em]) & opp_free);
        const int opp_2 = Bitboards::popcount(static_cast<uint32_t>(Bitboards::LINE_TWO_3[em]) & opp_free);

        out.own_threats = own_2;
        out.opp_threats = opp_2;
        out.own_threat_cells = static_cast<uint32_t>(Bitboards::THREAT_CELLS_3[om]) & ~em;
        out.opp_threat_cells = static_cast<uint32_t>(Bitboards::THREAT_CELLS_3[em]) & ~om;

        const int own_live = own_1 + own_2;
        const int opp_live = opp_1 + opp_2;

        out.score = (own_1 - opp_1) * 5 + (own_2 - opp_2) * 42 + (own_live - opp_live) * 3
                  + (static_cast<int>(Bitboards::CELL_WEIGHT_3[om]) - static_cast<int>(Bitboards::CELL_WEIGHT_3[em])) * 3;

        const int own_fork = Bitboards::popcount(out.own_threat_cells);
        const int opp_fork = Bitboards::popcount(out.opp_threat_cells);
        if (own_fork >= 2) {
            out.score += 68 + 24 * (own_fork - 2);
            if (opp_2 == 0) out.score += 65;
        }
        if (opp_fork >= 2) {
            out.score -= 68 + 24 * (opp_fork - 2);
            if (own_2 == 0) out.score -= 65;
        }
        return out;
    }

    int own_live = 0;
    int opp_live = 0;

    for (int l = 0; l < t.line_count; ++l) {
        uint32_t lm = t.lines[l];
        uint32_t o_bits = own & lm;
        uint32_t e_bits = opp & lm;
        if (o_bits && e_bits) continue;

        if (o_bits) {
            ++own_live;
            int cnt = Bitboards::popcount(o_bits);
            out.score += SUB_LINE_SCORE[n][cnt];
            if (cnt == n - 1) {
                out.own_threat_cells |= (lm & ~o_bits);
                ++out.own_threats;
            } else if (cnt == n - 2 && n >= 4) {
                ++out.own_near;
            }
        } else if (e_bits) {
            ++opp_live;
            int cnt = Bitboards::popcount(e_bits);
            out.score -= SUB_LINE_SCORE[n][cnt];
            if (cnt == n - 1) {
                out.opp_threat_cells |= (lm & ~e_bits);
                ++out.opp_threats;
            } else if (cnt == n - 2 && n >= 4) {
                ++out.opp_near;
            }
        }
    }

    int own_fork = Bitboards::popcount(out.own_threat_cells);
    int opp_fork = Bitboards::popcount(out.opp_threat_cells);
    if (own_fork >= 2) {
        out.score += 68 + 24 * (own_fork - 2);
        if (out.opp_threats == 0) out.score += 65;
    }
    if (opp_fork >= 2) {
        out.score -= 68 + 24 * (opp_fork - 2);
        if (out.own_threats == 0) out.score -= 65;
    }

    out.score += (own_live - opp_live) * 3;

    uint32_t ob = own;
    while (ob) {
        int c = Bitboards::pop_lsb(ob);
        out.score += t.cell_line_weight[c] * 3;
    }
    uint32_t eb = opp;
    while (eb) {
        int c = Bitboards::pop_lsb(eb);
        out.score -= t.cell_line_weight[c] * 3;
    }

    return out;
}

Score evaluate_static(const Position& pos) {
    ensure_tables();

    GameResult res = pos.game_result();
    if (res != RESULT_ONGOING) {
        if (res == RESULT_DRAW) return SCORE_DRAW;
        Player winner = (res == RESULT_X_WIN) ? PLAYER_X : PLAYER_O;
        return (winner == pos.side_to_move()) ? SCORE_WIN : -SCORE_WIN;
    }

    const GridInfo gi = pos.grid_info();
    const int n = gi.n;
    const int n2 = gi.n2;
    const GridEvalTables& t = GRID_TABLES[n];

    const Player stm = pos.side_to_move();
    const uint32_t* own_boards = (stm == PLAYER_X) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (stm == PLAYER_X) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (stm == PLAYER_X) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t opp_macro = (stm == PLAYER_X) ? pos.macro_mask_o() : pos.macro_mask_x();
    const uint32_t draw_macro = pos.macro_mask_draw();
    const uint32_t closed_macro = pos.macro_mask_closed();

    int32_t score = 14;

    int avg_w = std::max(1, t.total_weight_sum / n2);
    int board_importance[MAX_MINIBOARDS];
    int own_live_line_cnt[MAX_MINIBOARDS] = {};
    int opp_live_line_cnt[MAX_MINIBOARDS] = {};
    for (int m = 0; m < n2; ++m) {
        board_importance[m] = (115 * t.cell_line_weight[m]) / avg_w;
    }

    uint32_t own_live_mask = 0u;
    uint32_t opp_live_mask = 0u;
    uint32_t own_macro_threat_boards = 0u;
    uint32_t opp_macro_threat_boards = 0u;
    uint32_t own_macro_near_boards = 0u;
    uint32_t opp_macro_near_boards = 0u;
    int own_macro_threats = 0;
    int opp_macro_threats = 0;
    int own_live_lines = 0;
    int opp_live_lines = 0;

    for (int l = 0; l < t.line_count; ++l) {
        uint32_t lm = t.lines[l];
        bool own_blocked = ((opp_macro | draw_macro) & lm) != 0u;
        bool opp_blocked = ((own_macro | draw_macro) & lm) != 0u;

        if (!own_blocked) {
            ++own_live_lines;
            own_live_mask |= lm;
            uint32_t tmp = lm;
            while (tmp) {
                ++own_live_line_cnt[Bitboards::pop_lsb(tmp)];
            }
            int cnt = Bitboards::popcount(own_macro & lm);
            if (cnt > 0) {
                score += MACRO_LINE_SCORE[n][cnt];
                if (cnt == n - 1) {
                    ++own_macro_threats;
                    own_macro_threat_boards |= (lm & ~own_macro);
                } else if (cnt == n - 2 && n >= 4) {
                    own_macro_near_boards |= (lm & ~own_macro);
                }
            }
        }

        if (!opp_blocked) {
            ++opp_live_lines;
            opp_live_mask |= lm;
            uint32_t tmp = lm;
            while (tmp) {
                ++opp_live_line_cnt[Bitboards::pop_lsb(tmp)];
            }
            int cnt = Bitboards::popcount(opp_macro & lm);
            if (cnt > 0) {
                score -= MACRO_LINE_SCORE[n][cnt];
                if (cnt == n - 1) {
                    ++opp_macro_threats;
                    opp_macro_threat_boards |= (lm & ~opp_macro);
                } else if (cnt == n - 2 && n >= 4) {
                    opp_macro_near_boards |= (lm & ~opp_macro);
                }
            }
        }
    }

    score += (own_live_lines - opp_live_lines) * 14;
    if (own_macro_threats >= 2) score += 340 + 90 * (own_macro_threats - 2);
    if (opp_macro_threats >= 2) score -= 340 + 90 * (opp_macro_threats - 2);

    LocalSummary summaries[MAX_MINIBOARDS];
    uint32_t own_sub_threat_boards = 0u;
    uint32_t opp_sub_threat_boards = 0u;

    for (int m = 0; m < n2; ++m) {
        uint32_t bit = 1u << m;
        int imp = board_importance[m];

        if (own_macro & bit) {
            score += imp + own_live_line_cnt[m] * 18;
            if (m == t.center_cell) score += 25;
            summaries[m] = LocalSummary{0, 0, 0, 0, 0, 0u, 0u};
            continue;
        }
        if (opp_macro & bit) {
            score -= imp + opp_live_line_cnt[m] * 18;
            if (m == t.center_cell) score -= 25;
            summaries[m] = LocalSummary{0, 0, 0, 0, 0, 0u, 0u};
            continue;
        }
        if (draw_macro & bit) {
            summaries[m] = LocalSummary{0, 0, 0, 0, 0, 0u, 0u};
            continue;
        }

        LocalSummary ls = eval_subboard(own_boards[m], opp_boards[m], n, t);
        summaries[m] = ls;
        if (ls.own_threats > 0) own_sub_threat_boards |= bit;
        if (ls.opp_threats > 0) opp_sub_threat_boards |= bit;

        int mult = imp + (own_live_line_cnt[m] + opp_live_line_cnt[m]) * 12;
        if (own_macro_threat_boards & bit) mult += 160;
        if (opp_macro_threat_boards & bit) mult += 160;
        if (own_macro_near_boards & bit) mult += 45;
        if (opp_macro_near_boards & bit) mult += 45;
        if (!((own_live_mask | opp_live_mask) & bit)) mult = (mult * 15) / 100;

        score += (ls.score * mult) / 100;

        if (own_macro_threat_boards & bit) {
            if (ls.own_threats > 0) score += 220;
            else if (ls.own_near > 0) score += 45;
        }
        if (opp_macro_threat_boards & bit) {
            if (ls.opp_threats > 0) score -= 220;
            else if (ls.opp_near > 0) score -= 45;
        }
    }

    uint8_t tgt = pos.target();
    if (tgt == TARGET_FREE) {
        score += (n == 3 ? 48 : (n == 4 ? 58 : 68));
        if ((own_sub_threat_boards & own_macro_threat_boards) != 0u) {
            score += 700;
        } else if (own_sub_threat_boards != 0u) {
            score += 80;
        }
        if ((opp_sub_threat_boards & opp_macro_threat_boards) != 0u) {
            score += 45;
        }
    } else if (!((closed_macro >> tgt) & 1u)) {
        const LocalSummary& ts = summaries[tgt];
        if (ts.own_threats > 0) {
            if (own_macro_threat_boards & (1u << tgt)) score += 620;
            else score += 70;
        } else if (ts.opp_threats >= 2) {
            score -= 50;
        }

        uint32_t empty_tgt = (~(own_boards[tgt] | opp_boards[tgt])) & gi.full_mask;
        int total_empty = Bitboards::popcount(empty_tgt);
        if (total_empty > 0) {
            uint32_t bad_dest = closed_macro | (opp_sub_threat_boards & opp_macro_threat_boards);
            int safe_moves = Bitboards::popcount(empty_tgt & ~bad_dest);
            if (safe_moves == 0) {
                score -= (opp_sub_threat_boards & opp_macro_threat_boards) ? 260 : 75;
            } else if (safe_moves == 1 && total_empty >= 3) {
                score -= 22;
            }
        }
        score += 12;
    }

    Score max_cb = SCORE_WIN_MAX_PLY - 1;
    if (score > max_cb) return max_cb;
    if (score < -max_cb) return -max_cb;
    return score;
}

}

void init() {
    ensure_tables();
    NN3U::load_default();
}

double get_k(GridSize gs) {
    ensure_tables();
    return K_TABLE[static_cast<int>(gs)];
}

double calibrate_k(GridSize gs, int sample_positions, int rollouts_per_pos) {
    ensure_tables();
    (void)sample_positions;
    (void)rollouts_per_pos;
    return K_TABLE[static_cast<int>(gs)];
}

double clamp_expected(double e) {
    return std::clamp(e, E_MIN, E_MAX);
}

Score expected_to_cb(double e, GridSize gs) {
    double ec = clamp_expected(e);
    double k = get_k(gs);
    double raw = k * std::log(ec / (1.0 - ec));
    long rounded = std::lround(raw);
    Score max_cb = SCORE_WIN_MAX_PLY - 1;
    if (rounded > max_cb) return max_cb;
    if (rounded < -max_cb) return -max_cb;
    return static_cast<Score>(rounded);
}

Score scale_nn3u(const Position& pos, Score raw_cb) {
    if (pos.is_terminal() || is_win_score(raw_cb)) return raw_cb;
    const GridInfo gi = pos.grid_info();
    const uint32_t xm = pos.macro_mask_x();
    const uint32_t om = pos.macro_mask_o();
    const uint32_t dm = pos.macro_mask_draw();
    const uint32_t cm = xm | om | dm;

    const int closed = Bitboards::popcount(cm);
    const int won = Bitboards::popcount(xm | om);
    const int drawn = Bitboards::popcount(dm);

    int stones = 0;
    const uint32_t* xd = pos.x_data();
    const uint32_t* od = pos.o_data();
    for (int m = 0; m < gi.n2; ++m) {
        stones += Bitboards::popcount(xd[m] | od[m]);
    }

    const int total_cells = std::max<int>(1, gi.total_cells);
    const int stone_phase = (stones * 128) / total_cells;
    const int macro_phase = (closed * 128) / std::max<int>(1, gi.n2);
    const int phase = (stone_phase * 2 + macro_phase) / 3;

    int32_t scale = 920 + (phase * 260) / 128 + won * 14 - drawn * 32;
    if (pos.target() == TARGET_FREE) {
        scale += 24;
    }

    if (gi.n == 3) {
        const uint32_t x_dead = (om | dm) & 0x1FFu;
        const uint32_t o_dead = (xm | dm) & 0x1FFu;
        const int x_live = Bitboards::popcount(static_cast<uint32_t>(~Bitboards::LINE_OCC_3[x_dead]) & 0xFFu);
        const int o_live = Bitboards::popcount(static_cast<uint32_t>(~Bitboards::LINE_OCC_3[o_dead]) & 0xFFu);
        if (x_live == 0 && o_live == 0) {
            return SCORE_DRAW;
        }
        const bool stm_is_x = (pos.side_to_move() == PLAYER_X);
        const int stm_live = stm_is_x ? x_live : o_live;
        const int opp_live = stm_is_x ? o_live : x_live;
        if (raw_cb > 0 && stm_live == 0) {
            return SCORE_DRAW;
        }
        if (raw_cb < 0 && opp_live == 0) {
            return SCORE_DRAW;
        }
        const int lead_live = (raw_cb >= 0) ? stm_live : opp_live;
        const int trail_live = (raw_cb >= 0) ? opp_live : stm_live;
        if (lead_live == 1) {
            scale = (scale * 88) / 100;
        }
        if (trail_live == 0) {
            scale += 48;
        }
    }

    scale = std::clamp<int32_t>(scale, 512, 1400);
    const int64_t scaled = (static_cast<int64_t>(raw_cb) * scale) / 1024;
    const Score max_cb = SCORE_WIN_MAX_PLY - 1;
    if (scaled > max_cb) return max_cb;
    if (scaled < -max_cb) return -max_cb;
    return static_cast<Score>(scaled);
}

Score evaluate(const Position& pos, int rollouts) {
    (void)rollouts;
    if (pos.grid_size() == GRID_3X3 && NN3U::is_loaded()) {
        return scale_nn3u(pos, NN3U::evaluate(pos));
    }
    return evaluate_static(pos);
}

EvalResult evaluate_detailed(const Position& pos, int rollouts) {
    ensure_tables();
    GridSize gs = pos.grid_size();
    double k = get_k(gs);
    Score cb = (gs == GRID_3X3 && NN3U::is_loaded())
        ? scale_nn3u(pos, NN3U::evaluate(pos))
        : evaluate_static(pos);

    if (pos.is_terminal()) {
        if (pos.game_result() == RESULT_DRAW) {
            return EvalResult{SCORE_DRAW, 0.5, k, 0, rollouts, 0, rollouts};
        }
        bool stm_win = cb > 0;
        return EvalResult{cb, stm_win ? E_MAX : E_MIN, k, stm_win ? rollouts : 0, 0, stm_win ? 0 : rollouts, rollouts};
    }

    double prob = clamp_expected(1.0 / (1.0 + std::exp(-static_cast<double>(cb) / k)));
    int n_r = rollouts > 0 ? rollouts : 1024;
    int est_w = static_cast<int>(std::lround(prob * n_r));
    int est_l = std::max(0, n_r - est_w);
    return EvalResult{cb, prob, k, est_w, 0, est_l, n_r};
}

std::string trace(const Position& pos, int rollouts) {
    ensure_tables();
    std::ostringstream oss;

    if (pos.grid_size() == GRID_3X3 && NN3U::is_loaded()) {
        NN3U::BucketTrace bt;
        if (NN3U::trace_buckets(pos, bt)) {
            const char stm_ch = (pos.side_to_move() == PLAYER_X) ? 'X' : 'O';
            oss << "info NN3U Evaluation using " << NN3U::info_string() << "\n\n\n";
            oss << "NN3U network contributions (Normalized, " << stm_ch << " to move)\n";
            oss << "+------------+------------+\n";
            oss << "|   Bucket   | Evaluation |\n";
            oss << "+------------+------------+\n";

            for (size_t b = 0; b < bt.bucket_cb_stm.size(); ++b) {
                Score cb_x = (pos.side_to_move() == PLAYER_X) ? bt.bucket_cb_stm[b] : -bt.bucket_cb_stm[b];
                double norm = static_cast<double>(cb_x) / 100.0;
                char sign = (norm < 0.0) ? '-' : '+';
                double mag = std::fabs(norm);
                oss << "|  " << std::left << std::setw(10) << b
                    << "|  " << sign << " " << std::right << std::fixed << std::setprecision(2) << std::setw(5) << mag << "   |";
                if (static_cast<int>(b) == bt.active_bucket) {
                    oss << " <-- this bucket is used";
                }
                oss << "\n";
            }
            oss << "+------------+------------+\n\n";

            Score raw_stm = bt.active_cb_stm;
            Score raw_x = (pos.side_to_move() == PLAYER_X) ? raw_stm : -raw_stm;
            Score final_stm = scale_nn3u(pos, raw_stm);
            Score final_x = (pos.side_to_move() == PLAYER_X) ? final_stm : -final_stm;

            auto fmt_signed_double = [](double v) {
                std::ostringstream s;
                s << std::fixed << std::setprecision(2) << (v >= 0.0 ? "+" : "-") << std::fabs(v);
                return s.str();
            };

            std::string raw_stm_str = (raw_stm >= 0 ? "+" : "") + std::to_string(raw_stm);
            std::string raw_x_str = fmt_signed_double(static_cast<double>(raw_x) / 100.0);
            std::string final_x_str = fmt_signed_double(static_cast<double>(final_x) / 100.0);

            oss << "NN3U evaluation" << std::right << std::setw(13) << raw_stm_str << " (side to move, internal units)\n";
            oss << "NN3U evaluation" << std::right << std::setw(13) << raw_x_str << " (X side)\n";
            oss << "Final evaluation" << std::right << std::setw(12) << final_x_str << " (X side) [scaled NN3U]\n";
            return oss.str();
        }
    }

    EvalResult r = evaluate_detailed(pos, rollouts);
    Score x_cb = (pos.side_to_move() == PLAYER_X) ? r.score : -r.score;
    oss << std::fixed << std::setprecision(4);
    oss << "Centiboard (cb) Evaluation (" << static_cast<int>(pos.grid_size()) << "x" << static_cast<int>(pos.grid_size()) << ")\n";
    oss << "Expected E:  " << r.expected << "\n";
    oss << "Calibrated K:" << " " << std::setprecision(2) << r.k_factor << "\n";
    oss << "Eval (STM):  " << (r.score >= 0 ? "+" : "") << r.score << " cb\n";
    oss << "Eval (X):    " << (x_cb >= 0 ? "+" : "") << x_cb << " cb\n";
    return oss.str();
}

}