#include "movegen.h"

namespace QuantumOX::MoveGen {

int generate_legal(const Position& pos, MoveList& list) {
    list.clear();
    if (pos.is_terminal()) return 0;

    const GridInfo gi = pos.grid_info();
    const uint8_t tgt = pos.target();

    if (tgt != TARGET_FREE) {
        if ((pos.macro_mask_closed() >> tgt) & 1u) return 0;
        uint32_t empty = (~pos.board_occ(tgt)) & gi.full_mask;
        while (empty) {
            int cell = Bitboards::pop_lsb(empty);
            list.push(Bitboards::MC_TO_MOVE[gi.n][tgt][cell]);
        }
        return list.size();
    }

    uint32_t open = Bitboards::open_boards_mask(pos.macro_mask_closed(), gi.full_mask);
    while (open) {
        int m = Bitboards::pop_lsb(open);
        uint32_t empty = (~pos.board_occ(m)) & gi.full_mask;
        while (empty) {
            int cell = Bitboards::pop_lsb(empty);
            list.push(Bitboards::MC_TO_MOVE[gi.n][m][cell]);
        }
    }
    return list.size();
}

int generate_winning_moves(const Position& pos, MoveList& list) {
    list.clear();
    if (pos.is_terminal()) return 0;

    const GridInfo gi = pos.grid_info();
    const Player stm = pos.side_to_move();
    const uint32_t* own = (stm == PLAYER_X) ? pos.x_data() : pos.o_data();
    const uint8_t tgt = pos.target();

    if (tgt != TARGET_FREE) {
        if ((pos.macro_mask_closed() >> tgt) & 1u) return 0;
        uint32_t tc = Bitboards::winning_cells(own[tgt], pos.board_occ(tgt), gi.full_mask, gi.n);
        while (tc) {
            int cell = Bitboards::pop_lsb(tc);
            list.push(Bitboards::MC_TO_MOVE[gi.n][tgt][cell]);
        }
        return list.size();
    }

    uint32_t open = Bitboards::open_boards_mask(pos.macro_mask_closed(), gi.full_mask);
    while (open) {
        int m = Bitboards::pop_lsb(open);
        uint32_t tc = Bitboards::winning_cells(own[m], pos.board_occ(m), gi.full_mask, gi.n);
        while (tc) {
            int cell = Bitboards::pop_lsb(tc);
            list.push(Bitboards::MC_TO_MOVE[gi.n][m][cell]);
        }
    }
    return list.size();
}

int count_legal(const Position& pos) {
    if (pos.is_terminal()) return 0;

    const GridInfo gi = pos.grid_info();
    const uint8_t tgt = pos.target();

    if (tgt != TARGET_FREE) {
        if ((pos.macro_mask_closed() >> tgt) & 1u) return 0;
        return Bitboards::popcount((~pos.board_occ(tgt)) & gi.full_mask);
    }

    uint32_t open = Bitboards::open_boards_mask(pos.macro_mask_closed(), gi.full_mask);
    int total = 0;
    while (open) {
        int m = Bitboards::pop_lsb(open);
        total += Bitboards::popcount((~pos.board_occ(m)) & gi.full_mask);
    }
    return total;
}

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1ULL;
    if (pos.is_terminal()) return 0ULL;
    if (depth == 1) return static_cast<uint64_t>(count_legal(pos));

    MoveList list;
    generate_legal(pos, list);
    uint64_t nodes = 0;
    for (int i = 0; i < list.size(); ++i) {
        pos.make_move(list[i]);
        nodes += perft(pos, depth - 1);
        pos.unmake_move();
    }
    return nodes;
}

}
