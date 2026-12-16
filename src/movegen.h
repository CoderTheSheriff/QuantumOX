#pragma once

#include "move.h"
#include "types.h"
#include "utttn.h"

#include <cstdint>

namespace QuantumOX::MoveGen {

int generate_legal(const Position& pos, MoveList& list);
int generate_winning_moves(const Position& pos, MoveList& list);
int count_legal(const Position& pos);
uint64_t perft(Position& pos, int depth);

}
