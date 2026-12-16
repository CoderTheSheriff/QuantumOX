#pragma once

#include "search.h"
#include "tt.h"
#include "types.h"
#include "utttn.h"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace QuantumOX {

inline constexpr int MAX_THREADS = 1024;

class ThreadPool {
public:
    explicit ThreadPool(TranspositionTable& tt_ref);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void set_thread_count(int n);
    inline int thread_count() const { return num_threads; }

    void clear_tables();
    void start_search(const Position& pos, const SearchLimits& limits, std::function<void(const SearchResult&)> on_complete = nullptr);
    SearchResult search_sync(const Position& pos, const SearchLimits& limits);
    void halt();
    void wait();
    bool is_searching() const;

    uint64_t total_nodes() const;

private:
    struct Worker {
        std::unique_ptr<Searcher> searcher;
        std::unique_ptr<Position> pos_copy;
        std::thread handle;
        int id = 0;
    };

    TranspositionTable& tt;
    std::atomic<bool> stop_flag;
    std::atomic<bool> searching;
    int num_threads;

    mutable std::mutex pool_mutex;
    std::vector<std::unique_ptr<Worker>> workers;
    std::thread coordinator;
    SearchResult last_result;

    void bind_thread_numa(std::thread& th, int tid, int total_active);
    void run_smp_search(const Position& root_pos, const SearchLimits& limits, std::function<void(const SearchResult&)> on_complete);
};

}
