#pragma once

#include "move.h"
#include "types.h"

#include <cstddef>
#include <cstdint>

namespace QuantumOX {

inline constexpr size_t MAX_HASH_MIB = 33554432ULL;

struct TTEntry {
    Key key;
    Move best_move;
    int16_t score;
    int16_t static_eval;
    int8_t depth;
    uint8_t gen_bound;

    inline Bound bound() const { return static_cast<Bound>(gen_bound & 0x03u); }
    inline uint8_t generation() const { return static_cast<uint8_t>(gen_bound >> 2); }
};

struct alignas(64) TTCluster {
    TTEntry entries[4];
};

class TranspositionTable {
public:
    TranspositionTable();
    ~TranspositionTable();

    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(size_t mb, int num_threads = 1);
    void clear(int num_threads = 1);
    void new_search();

    bool probe(Key key, TTEntry& out) const;
    void store(Key key, Move move, Score score, Score eval, Depth depth, Bound bound, int ply);
    int hashfull() const;
    void prefetch(Key key) const;

    inline size_t size_mb() const { return current_mb; }

    static inline Score score_to_tt(Score s, int ply) {
        if (s >= SCORE_WIN_MAX_PLY) return s + ply;
        if (s <= -SCORE_WIN_MAX_PLY) return s - ply;
        return s;
    }

    static inline Score score_from_tt(Score s, int ply) {
        if (s >= SCORE_WIN_MAX_PLY) return s - ply;
        if (s <= -SCORE_WIN_MAX_PLY) return s + ply;
        return s;
    }

private:
    TTCluster* table;
    size_t cluster_count;
    size_t alloc_bytes;
    size_t mask;
    size_t current_mb;
    uint8_t generation;
    bool using_mmap;

    void release();
};

}
