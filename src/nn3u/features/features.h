#pragma once

#include "../../types.h"
#include "../../utttn.h"

#include <cstdint>

namespace QuantumOX::NN3U::Features {

inline constexpr int NUM_GRIDS = 3;
inline constexpr int TOTAL_GRID_CELLS = 962;
inline constexpr int TOTAL_GRID_MINIBOARDS = 50;
inline constexpr int MAX_ACTIVE_FEATURES = 1024;

inline constexpr int CELL_OFFSET = 0;
inline constexpr int CELL_PERSPECTIVE_DIM = 2 * TOTAL_GRID_CELLS + 2 * TOTAL_GRID_MINIBOARDS;
inline constexpr int TARGET_LOCAL_OFFSET = CELL_OFFSET + 2 * TOTAL_GRID_CELLS;

inline constexpr int MACRO_OFFSET = CELL_PERSPECTIVE_DIM;
inline constexpr int MACRO_BOARD_DIM = 4 * TOTAL_GRID_MINIBOARDS + NUM_GRIDS + NUM_GRIDS + 2 * 9 * NUM_GRIDS;

inline constexpr int THREAT_OFFSET = MACRO_OFFSET + MACRO_BOARD_DIM;
inline constexpr int LINE_THREATS_DIM = 4 * TOTAL_GRID_MINIBOARDS + 2 * TOTAL_GRID_MINIBOARDS + 4 * NUM_GRIDS + 16 * NUM_GRIDS + 2 * NUM_GRIDS + 2 * NUM_GRIDS;
inline constexpr int EXPECTED_PRIMARY_DIM = THREAT_OFFSET + LINE_THREATS_DIM;

inline constexpr int GRID_CELL_OFFSETS[NUM_GRIDS] = {0, 81, 337};
inline constexpr int GRID_MB_OFFSETS[NUM_GRIDS] = {0, 9, 25};

void extract_both_perspectives_3x3(const Position& pos,
                                   int stm_persp,
                                   int32_t* stm_out,
                                   int& stm_cnt,
                                   int32_t* nstm_out,
                                   int& nstm_cnt);

int extract_perspective_features(const Position& pos, int perspective, int32_t* out);

}
