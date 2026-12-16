#pragma once

#include "thread.h"
#include "tt.h"
#include "types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace QuantumOX {

struct BenchResult {
    uint64_t total_nodes = 0;
    int64_t total_time_ms = 0;
    uint64_t nps = 0;
    int positions_run = 0;
};

class Benchmark {
public:
    static const std::vector<std::string>& default_positions();
    static BenchResult run(ThreadPool& pool, TranspositionTable& tt, int depth = 3);
};

}
