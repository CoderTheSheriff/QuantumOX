#pragma once

#include "bitboard.h"
#include "move.h"
#include "types.h"

#include <cstdint>
#include <string>

namespace QuantumOX {

struct StateInfo {
    Key hash;
    Move last_move;
    uint32_t prev_macro_x;
    uint32_t prev_macro_o;
    uint32_t prev_macro_draw;
    uint32_t prev_macro_closed;
    uint8_t prev_target;
    uint8_t prev_result;
    uint16_t prev_fullmove;
};

class Position {
public:
    explicit Position(GridSize gs = GRID_3X3);

    void reset(GridSize gs);
    void reset();

    bool from_utttn(const std::string& utttn);
    std::string to_utttn() const;
    std::string to_string() const;

    bool is_legal(Move m) const;
    void make_move(Move m);
    void unmake_move();
    void make_null_move();
    void unmake_null_move();
    void make_move_fast(int macro, int cell);

    inline bool can_undo() const { return ply_count > 0; }
    inline Move last_move() const { return ply_count > 0 ? history[ply_count - 1].last_move : MOVE_NONE; }

    inline Player side_to_move() const { return side; }
    inline uint8_t target() const { return target_board; }
    inline GridInfo grid_info() const { return grid; }
    inline GridSize grid_size() const { return static_cast<GridSize>(grid.n); }
    inline Key key() const { return hash_key; }
    inline GameResult game_result() const { return result; }
    inline bool is_terminal() const { return result != RESULT_ONGOING; }
    inline int ply() const { return ply_count; }
    inline uint16_t fullmove_number() const { return fullmove; }

    inline uint32_t board_x(int m) const { return x_boards[m]; }
    inline uint32_t board_o(int m) const { return o_boards[m]; }
    inline uint32_t board_occ(int m) const { return x_boards[m] | o_boards[m]; }
    inline const uint32_t* x_data() const { return x_boards; }
    inline const uint32_t* o_data() const { return o_boards; }

    inline uint32_t macro_mask_x() const { return macro_x; }
    inline uint32_t macro_mask_o() const { return macro_o; }
    inline uint32_t macro_mask_draw() const { return macro_draw; }
    inline uint32_t macro_mask_closed() const { return macro_closed; }

    inline int subboard_diff(Player p) const {
        int x_cnt = Bitboards::popcount(macro_x);
        int o_cnt = Bitboards::popcount(macro_o);
        return p == PLAYER_X ? (x_cnt - o_cnt) : (o_cnt - x_cnt);
    }

    inline int total_marks() const {
        int total = 0;
        for (int i = 0; i < grid.n2; ++i) {
            total += Bitboards::popcount(x_boards[i] | o_boards[i]);
        }
        return total;
    }

private:
    alignas(32) uint32_t x_boards[32];
    alignas(32) uint32_t o_boards[32];
    uint32_t macro_x;
    uint32_t macro_o;
    uint32_t macro_draw;
    uint32_t macro_closed;
    Key hash_key;
    GridInfo grid;
    Player side;
    uint8_t target_board;
    GameResult result;
    uint16_t fullmove;
    int ply_count;
    StateInfo history[MAX_PLY]{};

    void recompute_hash();
};

}