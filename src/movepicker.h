#pragma once

#include "move.h"
#include "movegen.h"
#include "types.h"
#include "utttn.h"

#include <cstdint>

namespace QuantumOX {

inline constexpr int CORR_HIST_SIZE = 16384;
inline constexpr int CORR_HIST_MASK = CORR_HIST_SIZE - 1;
inline constexpr int32_t BLUNDER_SCORE_CUTOFF = -4000000;

struct SearchTables {
    Move killers[MAX_PLY][2];
    Move countermoves[MAX_CELLS + 1];
    int32_t history[2][MAX_CELLS + 1];
    int32_t cont_history[2][MAX_MINIBOARDS][MAX_CELLS + 1];
    int32_t cont_history2[2][MAX_MINIBOARDS][MAX_CELLS + 1];
    int32_t corr_hist[2][CORR_HIST_SIZE];

    void clear();
    void decay_history();
    void update_killer(int ply, Move m);
    void update_history(Player side, int prev_macro, int prev2_macro, Move m, int bonus);
    void update_counter(Move prev_move, Move m);
    int32_t get_history(Player side, int prev_macro, int prev2_macro, Move m) const;
    int32_t get_corr(Player side, uint32_t macro_hash) const;
    void update_corr(Player side, uint32_t macro_hash, int diff, int weight);
};

class MovePicker {
public:
    MovePicker(const Position& pos,
               const SearchTables& tables,
               Move tt_move,
               Move prev_move,
               Move prev2_move,
               int ply,
               bool winning_only = false,
               bool include_macro_blocks = false,
               Move skip_move = MOVE_NONE);

    Move next_move(bool& is_tactical);
    inline int total_count() const { return count; }
    inline int32_t last_score() const { return last_sc; }

private:
    Move moves[MAX_MOVES];
    int32_t scores[MAX_MOVES];
    uint8_t tactical[MAX_MOVES];
    int count;
    int cur;
    int32_t last_sc;
};

}
