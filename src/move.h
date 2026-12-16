#pragma once

#include "types.h"

#include <cctype>
#include <string>

namespace QuantumOX {

using Move = uint16_t;

inline constexpr Move MOVE_NONE = 0;
inline constexpr int MAX_MOVES = MAX_CELLS;

constexpr Move make_move_from_rc(int global_row, int global_col, int n2) {
    return static_cast<Move>(global_row * n2 + global_col + 1);
}

constexpr Move make_move_from_mc(int macro, int cell, int n) {
    int mr = macro / n;
    int mc = macro % n;
    int lr = cell / n;
    int lc = cell % n;
    int gr = mr * n + lr;
    int gc = mc * n + lc;
    return static_cast<Move>(gr * (n * n) + gc + 1);
}

constexpr void decode_move(Move m, int n, int& macro, int& cell) {
    int idx = static_cast<int>(m) - 1;
    int n2 = n * n;
    int gr = idx / n2;
    int gc = idx % n2;
    macro = (gr / n) * n + (gc / n);
    cell = (gr % n) * n + (gc % n);
}

constexpr int move_macro(Move m, int n) {
    int idx = static_cast<int>(m) - 1;
    int n2 = n * n;
    int gr = idx / n2;
    int gc = idx % n2;
    return (gr / n) * n + (gc / n);
}

constexpr int move_cell(Move m, int n) {
    int idx = static_cast<int>(m) - 1;
    int n2 = n * n;
    int gr = idx / n2;
    int gc = idx % n2;
    return (gr % n) * n + (gc % n);
}

inline std::string move_to_string(Move m) {
    if (m == MOVE_NONE) return "0000";
    return std::to_string(m);
}

inline Move string_to_move(const std::string& s, int total_cells) {
    if (s.empty() || s == "0000") return MOVE_NONE;
    int val = 0;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return MOVE_NONE;
        val = val * 10 + (c - '0');
        if (val > total_cells) return MOVE_NONE;
    }
    if (val < 1 || val > total_cells) return MOVE_NONE;
    return static_cast<Move>(val);
}

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;

    inline void clear() { count = 0; }
    inline void push(Move m) { moves[count++] = m; }
    inline int size() const { return count; }
    inline bool empty() const { return count == 0; }
    inline Move& operator[](int i) { return moves[i]; }
    inline Move operator[](int i) const { return moves[i]; }
    inline Move* begin() { return moves; }
    inline Move* end() { return moves + count; }
    inline const Move* begin() const { return moves; }
    inline const Move* end() const { return moves + count; }
};

}
