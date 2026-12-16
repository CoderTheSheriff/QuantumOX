#pragma once

#include "search.h"
#include "types.h"
#include "utttn.h"

#include <cstdint>

namespace QuantumOX {

struct TimeParams {
    int64_t xtime_ms = 0;
    int64_t otime_ms = 0;
    int64_t xinc_ms = 0;
    int64_t oinc_ms = 0;
    int64_t movetime_ms = 0;
    int64_t move_overhead_ms = 20;
    int mtg = 0;
    bool infinite = false;
};

class TimeManager {
public:
    static void compute_limits(const Position& pos, const TimeParams& params, SearchLimits& limits);
};

}
