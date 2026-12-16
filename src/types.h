#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>

namespace QuantumOX {

inline constexpr const char* ENGINE_NAME = "QuantumOX";
#if defined(QUANTUMOX_VERSION)
inline constexpr const char* ENGINE_VERSION = QUANTUMOX_VERSION;
#else
inline constexpr const char* ENGINE_VERSION = "1.0.0";
#endif
inline constexpr const char* ENGINE_AUTHOR = "CoderTheSheriff";

enum GridSize : uint8_t {
    GRID_3X3 = 3,
    GRID_4X4 = 4,
    GRID_5X5 = 5
};

inline constexpr int MAX_N = 5;
inline constexpr int MAX_MINIBOARDS = 25;
inline constexpr int MAX_CELLS = 625;
inline constexpr int MAX_PLY = 640;
inline constexpr uint8_t TARGET_FREE = 255;

enum Player : uint8_t {
    PLAYER_X = 0,
    PLAYER_O = 1,
    PLAYER_NONE = 2
};

constexpr Player operator~(Player p) {
    return p == PLAYER_X ? PLAYER_O : PLAYER_X;
}

enum GameResult : uint8_t {
    RESULT_ONGOING = 0,
    RESULT_X_WIN = 1,
    RESULT_O_WIN = 2,
    RESULT_DRAW = 3
};

using Key = uint64_t;
using Score = int32_t;
using Depth = int16_t;

inline constexpr Score SCORE_ZERO = 0;
inline constexpr Score SCORE_DRAW = 0;
inline constexpr Score SCORE_WIN = 30000;
inline constexpr Score SCORE_WIN_MAX_PLY = SCORE_WIN - MAX_PLY;
inline constexpr Score SCORE_INFINITE = 32000;
inline constexpr Score SCORE_NONE = 32001;

enum Bound : uint8_t {
    BOUND_NONE = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

constexpr bool is_win_score(Score s) {
    return s >= SCORE_WIN_MAX_PLY || s <= -SCORE_WIN_MAX_PLY;
}

constexpr Score win_in(int ply) {
    return SCORE_WIN - ply;
}

constexpr Score loss_in(int ply) {
    return -SCORE_WIN + ply;
}

constexpr int win_full_moves(Score s) {
    int p = s > 0 ? (SCORE_WIN - s) : (SCORE_WIN + s);
    int m = (p + 1) / 2;
    return s > 0 ? m : -m;
}

struct GridInfo {
    uint8_t n;
    uint8_t n2;
    uint16_t total_cells;
    uint32_t full_mask;
};

constexpr GridInfo make_grid_info(GridSize gs) {
    uint8_t n = static_cast<uint8_t>(gs);
    uint8_t n2 = static_cast<uint8_t>(n * n);
    uint16_t total = static_cast<uint16_t>(n2 * n2);
    uint32_t mask = (n2 == 32) ? 0xFFFFFFFFu : ((1u << n2) - 1u);
    return GridInfo{n, n2, total, mask};
}

constexpr GridSize grid_size_from_int(int n) {
    if (n == 4) return GRID_4X4;
    if (n == 5) return GRID_5X5;
    return GRID_3X3;
}

struct PRNG {
    uint64_t s;

    constexpr explicit PRNG(uint64_t seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    constexpr uint64_t next64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline uint64_t fast64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }

    inline uint32_t fast32() {
        return static_cast<uint32_t>(fast64() >> 32);
    }

    inline uint32_t bounded(uint32_t range) {
        return static_cast<uint32_t>((static_cast<uint64_t>(fast32()) * range) >> 32);
    }
};

}