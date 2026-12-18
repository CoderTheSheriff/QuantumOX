#include "tt.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace QuantumOX {

TranspositionTable::TranspositionTable()
    : table(nullptr), cluster_count(0), alloc_bytes(0), mask(0), current_mb(0), generation(0), using_mmap(false) {
    resize(16, 1);
}

TranspositionTable::~TranspositionTable() {
    release();
}

void TranspositionTable::release() {
    if (!table) return;
#if defined(__linux__)
    if (using_mmap) {
        munmap(table, alloc_bytes);
    } else {
        std::free(table);
    }
#elif defined(_WIN32)
    if (using_mmap) {
        VirtualFree(table, 0, MEM_RELEASE);
    } else {
        _aligned_free(table);
    }
#else
    std::free(table);
#endif
    table = nullptr;
    cluster_count = 0;
    alloc_bytes = 0;
    mask = 0;
    current_mb = 0;
    using_mmap = false;
}

void TranspositionTable::resize(size_t mb, int num_threads) {
    if (mb < 1) mb = 1;
    if (mb > MAX_HASH_MIB) mb = MAX_HASH_MIB;

    size_t bytes = mb * 1024ULL * 1024ULL;
    size_t clusters = bytes / sizeof(TTCluster);
    size_t pow2 = 1;
    while ((pow2 << 1) <= clusters) pow2 <<= 1;
    if (pow2 < 1024) pow2 = 1024;

    release();

    size_t req_bytes = pow2 * sizeof(TTCluster);
    void* ptr = nullptr;
    bool mapped = false;

#if defined(__linux__)
    ptr = mmap(nullptr, req_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr != MAP_FAILED && ptr != nullptr) {
        mapped = true;
#if defined(MADV_HUGEPAGE)
        madvise(ptr, req_bytes, MADV_HUGEPAGE);
#endif
    } else {
        ptr = nullptr;
        if (posix_memalign(&ptr, 64, req_bytes) != 0) {
            ptr = nullptr;
        }
    }
#elif defined(_WIN32)
    ptr = VirtualAlloc(nullptr, req_bytes, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
    if (ptr) {
        mapped = true;
    } else {
        ptr = VirtualAlloc(nullptr, req_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (ptr) {
            mapped = true;
        } else {
            ptr = _aligned_malloc(req_bytes, 64);
        }
    }
#else
    if (posix_memalign(&ptr, 64, req_bytes) != 0) {
        ptr = nullptr;
    }
#endif

    if (!ptr) return;

    table = static_cast<TTCluster*>(ptr);
    cluster_count = pow2;
    alloc_bytes = req_bytes;
    mask = pow2 - 1;
    current_mb = mb;
    generation = 0;
    using_mmap = mapped;
    clear(num_threads);
}

void TranspositionTable::clear(int num_threads) {
    if (!table || cluster_count == 0) return;

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    int workers = std::clamp(num_threads, 1, std::min(hw, 64));

    if (workers == 1 || cluster_count < 65536) {
        std::memset(table, 0, cluster_count * sizeof(TTCluster));
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    size_t chunk = cluster_count / static_cast<size_t>(workers);

    for (int t = 0; t < workers; ++t) {
        size_t start = static_cast<size_t>(t) * chunk;
        size_t count = (t == workers - 1) ? (cluster_count - start) : chunk;
        try {
            pool.emplace_back([this, start, count]() {
                std::memset(table + start, 0, count * sizeof(TTCluster));
            });
        } catch (...) {
            std::memset(table + start, 0, count * sizeof(TTCluster));
        }
    }
    for (auto& th : pool) {
        if (th.joinable()) th.join();
    }
}

void TranspositionTable::new_search() {
    generation = static_cast<uint8_t>((generation + 1) & 0x3Fu);
}

void TranspositionTable::prefetch(Key key) const {
    if (!table) return;
#if defined(_MSC_VER)
    _mm_prefetch(reinterpret_cast<const char*>(&table[key & mask]), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&table[key & mask]);
#endif
}

bool TranspositionTable::probe(Key key, TTEntry& out) const {
    if (!table) return false;
    const TTCluster& c = table[key & mask];
    for (int i = 0; i < 4; ++i) {
        const TTEntry& e = c.entries[i];
        if (e.key == key && e.bound() != BOUND_NONE) {
            out = e;
            return true;
        }
    }
    return false;
}

void TranspositionTable::store(Key key, Move move, Score score, Score eval, Depth depth, Bound bound, int ply) {
    if (!table) return;
    TTCluster& c = table[key & mask];

    TTEntry* replace = &c.entries[0];
    int worst_quality = 1000000;

    for (int i = 0; i < 4; ++i) {
        TTEntry& e = c.entries[i];
        if (e.key == key || e.bound() == BOUND_NONE) {
            replace = &e;
            break;
        }
        int age = (64 + static_cast<int>(generation) - static_cast<int>(e.generation())) & 0x3F;
        int quality = static_cast<int>(e.depth) - age * 8;
        if (quality < worst_quality) {
            worst_quality = quality;
            replace = &e;
        }
    }

    const bool same_key = (replace->key == key);
    if (same_key && move == MOVE_NONE) {
        move = replace->best_move;
    }

    if (bound != BOUND_EXACT && replace->bound() != BOUND_NONE && replace->generation() == generation) {
        if (same_key && replace->depth > depth + 2) {
            return;
        }
        if (!same_key && depth <= 1 && replace->depth >= depth + 3) {
            return;
        }
    }

    Score tt_score = score_to_tt(score, ply);
    if (tt_score > SCORE_INFINITE) tt_score = SCORE_INFINITE;
    if (tt_score < -SCORE_INFINITE) tt_score = -SCORE_INFINITE;

    int16_t clamped_eval = static_cast<int16_t>(std::clamp<Score>(eval, -SCORE_INFINITE, SCORE_INFINITE));
    int8_t clamped_depth = static_cast<int8_t>(std::clamp<int>(depth, -128, 127));

    replace->key = key;
    replace->best_move = move;
    replace->score = static_cast<int16_t>(tt_score);
    replace->static_eval = clamped_eval;
    replace->depth = clamped_depth;
    replace->gen_bound = static_cast<uint8_t>((generation << 2) | (static_cast<uint8_t>(bound) & 0x03u));
}

int TranspositionTable::hashfull() const {
    if (!table || cluster_count == 0) return 0;
    size_t sample = std::min<size_t>(cluster_count, 250);
    int used = 0;
    for (size_t i = 0; i < sample; ++i) {
        for (int j = 0; j < 4; ++j) {
            const TTEntry& e = table[i].entries[j];
            if (e.bound() != BOUND_NONE && e.generation() == generation) {
                ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample * 4ULL));
}

}