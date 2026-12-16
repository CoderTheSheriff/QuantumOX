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
    int moves_left = params.mtg;
    int played = pos.total_marks();
    int total_est = (pos.grid_size() == GRID_3X3) ? 54 : (pos.grid_size() == GRID_4X4 ? 136 : 272);

    if (moves_left <= 0) {
        int rem_plies = std::max(14, total_est - played);
        moves_left = std::max(8, (rem_plies + 1) / 2);
    }

    int64_t base = usable / static_cast<int64_t>(moves_left);
    int64_t inc_bonus = (my_inc * 3) / 4;
    int64_t opt = base + inc_bonus;

    int phase_pct = (played * 100) / total_est;
    if (phase_pct >= 20 && phase_pct <= 60) {
        opt = (opt * 115) / 100;
    } else if (phase_pct < 10) {
        opt = (opt * 85) / 100;
    }

    int64_t max_soft = std::max<int64_t>(1, (usable * 3) / 5);
    int64_t max_hard = std::max<int64_t>(1, (usable * 4) / 5);

    limits.soft_time_ms = std::clamp<int64_t>(opt, 1, max_soft);
    limits.hard_time_ms = std::clamp<int64_t>((opt * 11) / 4, limits.soft_time_ms, max_hard);
}

}
