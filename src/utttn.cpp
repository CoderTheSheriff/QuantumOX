#include "utttn.h"

#include <cstring>
#include <iomanip>
#include <sstream>
#include <vector>

namespace QuantumOX {

Position::Position(GridSize gs) {
    Bitboards::init();
    reset(gs);
}

void Position::reset(GridSize gs) {
    grid = make_grid_info(gs);
    std::memset(x_boards, 0, sizeof(x_boards));
    std::memset(o_boards, 0, sizeof(o_boards));
    macro_x = 0;
    macro_o = 0;
    macro_draw = 0;
    macro_closed = 0;
    side = PLAYER_X;
    target_board = TARGET_FREE;
    result = RESULT_ONGOING;
    fullmove = 1;
    ply_count = 0;
    recompute_hash();
}

void Position::reset() {
    reset(static_cast<GridSize>(grid.n));
}

void Position::recompute_hash() {
    Key h = Bitboards::ZOBRIST_GRID[grid.n];
    for (int m = 0; m < grid.n2; ++m) {
        uint32_t xb = x_boards[m];
        while (xb) {
            int c = Bitboards::pop_lsb(xb);
            Move mv = Bitboards::MC_TO_MOVE[grid.n][m][c];
            h ^= Bitboards::ZOBRIST_CELL[PLAYER_X][mv - 1];
        }
        uint32_t ob = o_boards[m];
        while (ob) {
            int c = Bitboards::pop_lsb(ob);
            Move mv = Bitboards::MC_TO_MOVE[grid.n][m][c];
            h ^= Bitboards::ZOBRIST_CELL[PLAYER_O][mv - 1];
        }
    }
    int tidx = (target_board == TARGET_FREE) ? MAX_MINIBOARDS : target_board;
    h ^= Bitboards::ZOBRIST_TARGET[tidx];
    if (side == PLAYER_O) h ^= Bitboards::ZOBRIST_SIDE;
    hash_key = h;
}

bool Position::from_utttn(const std::string& utttn) {
    std::istringstream iss(utttn);
    std::string board_part, turn_part, target_part, move_part;
    if (!(iss >> board_part >> turn_part >> target_part >> move_part)) return false;

    std::vector<std::string> rows;
    {
        std::string cur;
        for (char ch : board_part) {
            if (ch == '/') {
                rows.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(ch);
            }
        }
        rows.push_back(cur);
    }

    GridSize gs;
    if (rows.size() == 9) gs = GRID_3X3;
    else if (rows.size() == 16) gs = GRID_4X4;
    else if (rows.size() == 25) gs = GRID_5X5;
    else return false;

    GridInfo gi = make_grid_info(gs);
    alignas(32) uint32_t nx[32] = {};
    alignas(32) uint32_t no[32] = {};

    for (int gr = 0; gr < gi.n2; ++gr) {
        const std::string& row = rows[gr];
        int gc = 0;
        size_t i = 0;
        while (i < row.size()) {
            char ch = row[i];
            if (ch == 'X' || ch == 'x') {
                if (gc >= gi.n2) return false;
                int macro = (gr / gi.n) * gi.n + (gc / gi.n);
                int cell = (gr % gi.n) * gi.n + (gc % gi.n);
                nx[macro] |= (1u << cell);
                ++gc;
                ++i;
            } else if (ch == 'O' || ch == 'o') {
                if (gc >= gi.n2) return false;
                int macro = (gr / gi.n) * gi.n + (gc / gi.n);
                int cell = (gr % gi.n) * gi.n + (gc % gi.n);
                no[macro] |= (1u << cell);
                ++gc;
                ++i;
            } else if (ch >= '0' && ch <= '9') {
                int skip = 0;
                while (i < row.size() && row[i] >= '0' && row[i] <= '9') {
                    skip = skip * 10 + (row[i] - '0');
                    ++i;
                }
                if (skip <= 0 || gc + skip > gi.n2) return false;
                gc += skip;
            } else {
                return false;
            }
        }
        if (gc != gi.n2) return false;
    }

    Player p;
    std::string turn_clean = turn_part;
    bool turn_starred = false;
    if (!turn_clean.empty() && turn_clean.back() == '*') {
        turn_starred = true;
        turn_clean.pop_back();
    }
    if (turn_clean == "x" || turn_clean == "X") p = PLAYER_X;
    else if (turn_clean == "o" || turn_clean == "O") p = PLAYER_O;
    else return false;

    uint8_t tgt = TARGET_FREE;
    if (target_part != "-") {
        std::string num_str = target_part;
        if (!num_str.empty() && num_str.back() == '*') num_str.pop_back();
        if (num_str.empty()) return false;
        int v = 0;
        for (char c : num_str) {
            if (c < '0' || c > '9') return false;
            v = v * 10 + (c - '0');
        }
        if (v < 1 || v > gi.n2) return false;
        tgt = static_cast<uint8_t>(v - 1);
    }

    int fm = 0;
    for (char c : move_part) {
        if (c < '0' || c > '9') return false;
        fm = fm * 10 + (c - '0');
    }

    grid = gi;
    std::memcpy(x_boards, nx, sizeof(x_boards));
    std::memcpy(o_boards, no, sizeof(o_boards));
    macro_x = 0;
    macro_o = 0;
    macro_draw = 0;
    for (int m = 0; m < grid.n2; ++m) {
        if (Bitboards::has_won(x_boards[m], grid.n)) {
            macro_x |= (1u << m);
        } else if (Bitboards::has_won(o_boards[m], grid.n)) {
            macro_o |= (1u << m);
        } else if ((x_boards[m] | o_boards[m]) == grid.full_mask) {
            macro_draw |= (1u << m);
        }
    }
    macro_closed = macro_x | macro_o | macro_draw;

    if (Bitboards::has_won(macro_x, grid.n)) result = RESULT_X_WIN;
    else if (Bitboards::has_won(macro_o, grid.n)) result = RESULT_O_WIN;
    else if (macro_closed == grid.full_mask) result = RESULT_DRAW;
    else result = RESULT_ONGOING;

    if (result != RESULT_ONGOING) {
        tgt = TARGET_FREE;
        if (turn_starred) {
            p = (result == RESULT_X_WIN) ? PLAYER_O : PLAYER_X;
        }
    } else if (tgt != TARGET_FREE && ((macro_closed >> tgt) & 1u)) {
        tgt = TARGET_FREE;
    }

    side = p;
    target_board = tgt;
    fullmove = static_cast<uint16_t>(fm);
    ply_count = 0;
    recompute_hash();
    return true;
}

std::string Position::to_utttn() const {
    std::ostringstream oss;
    for (int gr = 0; gr < grid.n2; ++gr) {
        if (gr > 0) oss << '/';
        int empty = 0;
        for (int gc = 0; gc < grid.n2; ++gc) {
            int macro = (gr / grid.n) * grid.n + (gc / grid.n);
            int cell = (gr % grid.n) * grid.n + (gc % grid.n);
            bool has_x = (x_boards[macro] >> cell) & 1u;
            bool has_o = (o_boards[macro] >> cell) & 1u;
            if (has_x || has_o) {
                if (empty > 0) {
                    oss << empty;
                    empty = 0;
                }
                oss << (has_x ? 'X' : 'O');
            } else {
                ++empty;
            }
        }
        if (empty > 0) oss << empty;
    }
    oss << ' ';
    if (result == RESULT_X_WIN) {
        oss << "x*";
    } else if (result == RESULT_O_WIN) {
        oss << "o*";
    } else {
        oss << (side == PLAYER_X ? 'x' : 'o');
    }
    oss << ' ';
    if (result != RESULT_ONGOING || target_board == TARGET_FREE) {
        oss << '-';
    } else {
        oss << (static_cast<int>(target_board) + 1);
    }
    oss << ' ' << fullmove;
    return oss.str();
}

std::string Position::to_string() const {
    std::ostringstream oss;
    oss << "\n";
    auto print_sep = [&]() {
        for (int mc = 0; mc < grid.n; ++mc) {
            oss << ' ';
            for (int lc = 0; lc < grid.n; ++lc) oss << "+---";
            oss << '+';
        }
        oss << '\n';
    };

    for (int mr = 0; mr < grid.n; ++mr) {
        for (int lr = 0; lr < grid.n; ++lr) {
            print_sep();
            for (int mc = 0; mc < grid.n; ++mc) {
                int macro = mr * grid.n + mc;
                oss << ' ';
                for (int lc = 0; lc < grid.n; ++lc) {
                    int cell = lr * grid.n + lc;
                    char ch = ' ';
                    if ((x_boards[macro] >> cell) & 1u) ch = 'X';
                    else if ((o_boards[macro] >> cell) & 1u) ch = 'O';
                    oss << "| " << ch << ' ';
                }
                oss << '|';
            }
            oss << '\n';
        }
        print_sep();
    }
    oss << "\nUTTTN: " << to_utttn() << "\n";
    oss << "Key: " << std::hex << std::uppercase << std::setw(16) << std::setfill('0') << hash_key << std::dec << "\n";
    return oss.str();
}

bool Position::is_legal(Move m) const {
    if (result != RESULT_ONGOING) return false;
    if (m < 1 || m > grid.total_cells) return false;
    int macro = Bitboards::MOVE_TO_MACRO[grid.n][m];
    int cell = Bitboards::MOVE_TO_CELL[grid.n][m];
    if (target_board != TARGET_FREE && macro != target_board) return false;
    if ((macro_closed >> macro) & 1u) return false;
    if (((x_boards[macro] | o_boards[macro]) >> cell) & 1u) return false;
    return true;
}

void Position::make_move(Move m) {
    StateInfo& st = history[ply_count++];
    st.hash = hash_key;
    st.last_move = m;
    st.prev_macro_x = macro_x;
    st.prev_macro_o = macro_o;
    st.prev_macro_draw = macro_draw;
    st.prev_macro_closed = macro_closed;
    st.prev_target = target_board;
    st.prev_result = static_cast<uint8_t>(result);
    st.prev_fullmove = fullmove;

    int old_tidx = (target_board == TARGET_FREE) ? MAX_MINIBOARDS : target_board;
    hash_key ^= Bitboards::ZOBRIST_TARGET[old_tidx];

    int macro = Bitboards::MOVE_TO_MACRO[grid.n][m];
    int cell = Bitboards::MOVE_TO_CELL[grid.n][m];
    uint32_t bit = 1u << cell;

    hash_key ^= Bitboards::ZOBRIST_CELL[side][m - 1];

    if (side == PLAYER_X) {
        x_boards[macro] |= bit;
        if (Bitboards::has_won(x_boards[macro], grid.n)) {
            macro_x |= (1u << macro);
            macro_closed |= (1u << macro);
            if (Bitboards::has_won(macro_x, grid.n)) {
                result = RESULT_X_WIN;
            } else if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        } else if ((x_boards[macro] | o_boards[macro]) == grid.full_mask) {
            macro_draw |= (1u << macro);
            macro_closed |= (1u << macro);
            if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        }
        if (fullmove == 0) fullmove = 1;
    } else {
        o_boards[macro] |= bit;
        if (Bitboards::has_won(o_boards[macro], grid.n)) {
            macro_o |= (1u << macro);
            macro_closed |= (1u << macro);
            if (Bitboards::has_won(macro_o, grid.n)) {
                result = RESULT_O_WIN;
            } else if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        } else if ((x_boards[macro] | o_boards[macro]) == grid.full_mask) {
            macro_draw |= (1u << macro);
            macro_closed |= (1u << macro);
            if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        }
        ++fullmove;
    }

    target_board = (result != RESULT_ONGOING || ((macro_closed >> cell) & 1u))
        ? TARGET_FREE
        : static_cast<uint8_t>(cell);
    int new_tidx = (target_board == TARGET_FREE) ? MAX_MINIBOARDS : target_board;
    hash_key ^= Bitboards::ZOBRIST_TARGET[new_tidx];

    side = ~side;
    hash_key ^= Bitboards::ZOBRIST_SIDE;
}

void Position::unmake_move() {
    if (ply_count <= 0) return;
    const StateInfo& st = history[--ply_count];
    side = ~side;
    if (st.last_move != MOVE_NONE) {
        int macro = Bitboards::MOVE_TO_MACRO[grid.n][st.last_move];
        int cell = Bitboards::MOVE_TO_CELL[grid.n][st.last_move];
        uint32_t mask = ~(1u << cell);
        if (side == PLAYER_X) x_boards[macro] &= mask;
        else o_boards[macro] &= mask;
    }

    hash_key = st.hash;
    macro_x = st.prev_macro_x;
    macro_o = st.prev_macro_o;
    macro_draw = st.prev_macro_draw;
    macro_closed = st.prev_macro_closed;
    target_board = st.prev_target;
    result = static_cast<GameResult>(st.prev_result);
    fullmove = st.prev_fullmove;
}

void Position::make_null_move() {
    StateInfo& st = history[ply_count++];
    st.hash = hash_key;
    st.last_move = MOVE_NONE;
    st.prev_macro_x = macro_x;
    st.prev_macro_o = macro_o;
    st.prev_macro_draw = macro_draw;
    st.prev_macro_closed = macro_closed;
    st.prev_target = target_board;
    st.prev_result = static_cast<uint8_t>(result);
    st.prev_fullmove = fullmove;

    int old_tidx = (target_board == TARGET_FREE) ? MAX_MINIBOARDS : target_board;
    hash_key ^= Bitboards::ZOBRIST_TARGET[old_tidx];
    target_board = TARGET_FREE;
    hash_key ^= Bitboards::ZOBRIST_TARGET[MAX_MINIBOARDS];
    side = ~side;
    hash_key ^= Bitboards::ZOBRIST_SIDE;
}

void Position::unmake_null_move() {
    if (ply_count <= 0) return;
    const StateInfo& st = history[--ply_count];
    side = ~side;
    hash_key = st.hash;
    target_board = st.prev_target;
    fullmove = st.prev_fullmove;
}

void Position::make_move_fast(int macro, int cell) {
    uint32_t bit = 1u << cell;
    if (side == PLAYER_X) {
        x_boards[macro] |= bit;
        if (Bitboards::has_won(x_boards[macro], grid.n)) {
            macro_x |= (1u << macro);
            macro_closed |= (1u << macro);
            if (Bitboards::has_won(macro_x, grid.n)) {
                result = RESULT_X_WIN;
            } else if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        } else if ((x_boards[macro] | o_boards[macro]) == grid.full_mask) {
            macro_draw |= (1u << macro);
            macro_closed |= (1u << macro);
            if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        }
    } else {
        o_boards[macro] |= bit;
        if (Bitboards::has_won(o_boards[macro], grid.n)) {
            macro_o |= (1u << macro);
            macro_closed |= (1u << macro);
            if (Bitboards::has_won(macro_o, grid.n)) {
                result = RESULT_O_WIN;
            } else if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        } else if ((x_boards[macro] | o_boards[macro]) == grid.full_mask) {
            macro_draw |= (1u << macro);
            macro_closed |= (1u << macro);
            if (macro_closed == grid.full_mask) {
                result = RESULT_DRAW;
            }
        }
    }
    target_board = (result != RESULT_ONGOING || ((macro_closed >> cell) & 1u))
        ? TARGET_FREE
        : static_cast<uint8_t>(cell);
    side = ~side;
}

}
