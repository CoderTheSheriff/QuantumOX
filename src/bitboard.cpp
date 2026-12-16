#include "bitboard.h"

#include <atomic>

namespace QuantumOX::Bitboards {

uint8_t WIN_TABLE_3[512];
uint8_t WIN_TABLE_4[65536];
uint16_t THREAT_CELLS_3[512];
uint16_t THREAT_CELLS_4[65536];
uint8_t LINE_OCC_3[512];
uint8_t LINE_ONE_3[512];
uint8_t LINE_TWO_3[512];
uint8_t CELL_WEIGHT_3[512];
alignas(32) uint32_t WIN_MASKS_3[8];
alignas(32) uint32_t WIN_MASKS_4[16];
alignas(32) uint32_t WIN_MASKS_5[16];

Key ZOBRIST_CELL[2][MAX_CELLS];
Key ZOBRIST_TARGET[MAX_MINIBOARDS + 1];
Key ZOBRIST_SIDE;
Key ZOBRIST_GRID[6];

Move MC_TO_MOVE[6][MAX_MINIBOARDS][MAX_MINIBOARDS];
uint8_t MOVE_TO_MACRO[6][MAX_CELLS + 1];
uint8_t MOVE_TO_CELL[6][MAX_CELLS + 1];

namespace {

std::atomic<bool> initialized{false};

void build_win_masks(int n, uint32_t* out, int pad_size) {
    int idx = 0;
    for (int r = 0; r < n; ++r) {
        uint32_t m = 0;
        for (int c = 0; c < n; ++c) m |= 1u << (r * n + c);
        out[idx++] = m;
    }
    for (int c = 0; c < n; ++c) {
        uint32_t m = 0;
        for (int r = 0; r < n; ++r) m |= 1u << (r * n + c);
        out[idx++] = m;
    }
    uint32_t d1 = 0, d2 = 0;
    for (int i = 0; i < n; ++i) {
        d1 |= 1u << (i * n + i);
        d2 |= 1u << (i * n + (n - 1 - i));
    }
    out[idx++] = d1;
    out[idx++] = d2;
    while (idx < pad_size) out[idx++] = 0xFFFFFFFFu;
}

}

void init() {
    if (initialized.exchange(true)) return;

    build_win_masks(3, WIN_MASKS_3, 8);
    build_win_masks(4, WIN_MASKS_4, 16);
    build_win_masks(5, WIN_MASKS_5, 16);

    static constexpr uint8_t CELL_W3[9] = {3, 2, 3, 2, 4, 2, 3, 2, 3};

    for (uint32_t mask = 0; mask < 512; ++mask) {
        uint8_t w = 0;
        uint16_t tc = 0;
        uint8_t locc = 0;
        uint8_t lone = 0;
        uint8_t ltwo = 0;
        for (int i = 0; i < 8; ++i) {
            uint32_t lm = WIN_MASKS_3[i];
            uint32_t bits = mask & lm;
            if (bits != 0u) {
                locc |= static_cast<uint8_t>(1u << i);
                int cnt = std::popcount(bits);
                if (cnt == 1) {
                    lone |= static_cast<uint8_t>(1u << i);
                } else if (cnt == 2) {
                    ltwo |= static_cast<uint8_t>(1u << i);
                    tc |= static_cast<uint16_t>(lm & ~bits);
                } else if (cnt == 3) {
                    w = 1;
                }
            }
        }
        uint8_t cw = 0;
        for (int c = 0; c < 9; ++c) {
            if ((mask >> c) & 1u) cw += CELL_W3[c];
        }
        WIN_TABLE_3[mask] = w;
        THREAT_CELLS_3[mask] = tc;
        LINE_OCC_3[mask] = locc;
        LINE_ONE_3[mask] = lone;
        LINE_TWO_3[mask] = ltwo;
        CELL_WEIGHT_3[mask] = cw;
    }

    for (uint32_t mask = 0; mask < 65536; ++mask) {
        uint8_t w = 0;
        uint16_t tc = 0;
        for (int i = 0; i < 10; ++i) {
            uint32_t lm = WIN_MASKS_4[i];
            uint32_t rem = lm & ~mask;
            if (rem == 0u) {
                w = 1;
            } else if ((rem & (rem - 1u)) == 0u) {
                tc |= static_cast<uint16_t>(rem);
            }
        }
        WIN_TABLE_4[mask] = w;
        THREAT_CELLS_4[mask] = tc;
    }

    PRNG rng(0x517CC1B727220A95ULL);
    for (int p = 0; p < 2; ++p) {
        for (int c = 0; c < MAX_CELLS; ++c) {
            ZOBRIST_CELL[p][c] = rng.next64();
        }
    }
    for (int t = 0; t <= MAX_MINIBOARDS; ++t) {
        ZOBRIST_TARGET[t] = rng.next64();
    }
    ZOBRIST_SIDE = rng.next64();
    for (int g = 0; g < 6; ++g) {
        ZOBRIST_GRID[g] = rng.next64();
    }

    for (int n = 3; n <= 5; ++n) {
        int n2 = n * n;
        MOVE_TO_MACRO[n][0] = 0;
        MOVE_TO_CELL[n][0] = 0;
        for (int macro = 0; macro < n2; ++macro) {
            for (int cell = 0; cell < n2; ++cell) {
                Move m = make_move_from_mc(macro, cell, n);
                MC_TO_MOVE[n][macro][cell] = m;
                MOVE_TO_MACRO[n][m] = static_cast<uint8_t>(macro);
                MOVE_TO_CELL[n][m] = static_cast<uint8_t>(cell);
            }
        }
    }
}

}