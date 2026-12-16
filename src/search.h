#pragma once

#include "move.h"
#include "movepicker.h"
#include "tt.h"
#include "types.h"
#include "utttn.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <vector>

namespace QuantumOX {

struct SearchLimits {
    int max_depth = 64;
    uint64_t max_nodes = 0;
    int64_t soft_time_ms = 0;
    int64_t hard_time_ms = 0;
    int win_moves = 0;
    int multipv = 1;
    int threads = 1;
    bool infinite = false;
    bool print_info = true;
    std::vector<Move> search_moves;
};

struct SearchResult {
    Move best_move = MOVE_NONE;
    Move ponder_move = MOVE_NONE;
    Score score = SCORE_ZERO;
    int depth = 0;
    int actdepth = 0;
    uint64_t nodes = 0;
    int64_t time_ms = 0;
    std::vector<Move> pv;
};

class Searcher {
public:
    Searcher(TranspositionTable& tt_ref, std::atomic<bool>& stop_ref);

    void reset_tables();
    SearchResult search(Position& pos, const SearchLimits& limits, int thread_id = 0);

    inline uint64_t node_count() const { return nodes; }
    inline int max_seldepth() const { return seldepth; }

private:
    TranspositionTable& tt;
    std::atomic<bool>& global_stop;
    SearchTables tables;

    Move pv_table[MAX_PLY + 1][MAX_PLY + 1]{};
    int pv_length[MAX_PLY + 1]{};
    Score eval_stack[MAX_PLY + 1]{};
    Move move_stack[MAX_PLY + 1]{};

    uint64_t nodes;
    int seldepth;
    int thread_id;
    bool local_stop;
    SearchLimits active_limits;
    std::chrono::steady_clock::time_point start_time;

    void check_limits();
    int64_t elapsed_ms() const;
    Score negamax(Position& pos, Depth depth, Score alpha, Score beta, int ply, bool cutnode, Move excluded_move = MOVE_NONE, bool allow_null = true);
    Score qsearch(Position& pos, Score alpha, Score beta, int ply, int qply);
    void print_pv_line(int depth, int mpv_idx, Score score, Player stm, const std::vector<Move>& pv_moves) const;
};

namespace Search {
void init();
}

}