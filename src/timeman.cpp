#include "timeman.h"

#include <algorithm>

namespace QuantumOX {

void TimeManager::compute_limits(const Position& pos, const TimeParams& params, SearchLimits& limits) {
    int64_t overhead = std::clamp<int64_t>(params.move_overhead_ms, 0, 5000);

    if (params.infinite) {
        limits.infinite = true;
        limits.soft_time_ms = 0;
        limits.hard_time_ms = 0;
        return;
    }

    if (params.movetime_ms > 0) {
        int64_t budget = std::max<int64_t>(1, params.movetime_ms - overhead);
        limits.soft_time_ms = budget;
        limits.hard_time_ms = budget;
        return;
    }

    int64_t my_time = (pos.side_to_move() == PLAYER_X) ? params.xtime_ms : params.otime_ms;
    int64_t my_inc = (pos.side_to_move() == PLAYER_X) ? params.xinc_ms : params.oinc_ms;

    if (my_time <= 0) {
        limits.soft_time_ms = 0;
        limits.hard_time_ms = 0;
        return;
    }

    int64_t usable = std::max<int64_t>(1, my_time - overhead);
    int64_t reserve = std::min<int64_t>(usable / 12, std::max<int64_t>(40, overhead * 2));
    int64_t safe_usable = std::max<int64_t>(1, usable - reserve);

    int played = pos.total_marks();
    int total_est = (pos.grid_size() == GRID_3X3) ? 58 : (pos.grid_size() == GRID_4X4 ? 140 : 280);
    int moves_left = params.mtg;

    if (moves_left <= 0) {
        int rem_plies = std::max(18, total_est - played);
        moves_left = std::clamp((rem_plies + 1) / 2, 10, (pos.grid_size() == GRID_3X3) ? 26 : 36);
    } else {
        moves_left = std::max(1, moves_left);
    }

    int64_t base = safe_usable / static_cast<int64_t>(moves_left);
    int64_t inc_bonus = (my_inc * 75) / 100;
    if (safe_usable < my_inc * 2) {
        inc_bonus = (my_inc * 50) / 100;
    }
    int64_t opt = base + inc_bonus;

    int phase_pct = (played * 100) / total_est;
    if (phase_pct < 12) {
        opt = (opt * 70) / 100;
    } else if (phase_pct >= 20 && phase_pct <= 65) {
        opt = (opt * 115) / 100;
    } else if (phase_pct > 75) {
        opt = (opt * 80) / 100;
    }

    int64_t soft_cap_pct = (params.mtg > 0 && params.mtg <= 3) ? 45 : 22;
    int64_t hard_cap_pct = (params.mtg > 0 && params.mtg <= 3) ? 70 : 45;
    int64_t max_soft = std::max<int64_t>(1, (safe_usable * soft_cap_pct) / 100);
    int64_t max_hard = std::max<int64_t>(1, (safe_usable * hard_cap_pct) / 100);

    limits.soft_time_ms = std::clamp<int64_t>(opt, 1, max_soft);
    limits.hard_time_ms = std::clamp<int64_t>((limits.soft_time_ms * 22) / 10, limits.soft_time_ms, max_hard);
}

}