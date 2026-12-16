#include "thread.h"

#include <algorithm>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
  #if defined(__MINGW32__) && defined(__GLIBCXX__)
  #include <pthread.h>
  #endif
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace QuantumOX {

ThreadPool::ThreadPool(TranspositionTable& tt_ref)
    : tt(tt_ref), stop_flag(false), searching(false), num_threads(1) {
    set_thread_count(1);
}

ThreadPool::~ThreadPool() {
    halt();
    wait();
}

void ThreadPool::set_thread_count(int n) {
    halt();
    wait();

    std::lock_guard<std::mutex> lock(pool_mutex);
    num_threads = std::clamp(n, 1, MAX_THREADS);
    workers.clear();
    workers.reserve(static_cast<size_t>(num_threads));
    for (int i = 0; i < num_threads; ++i) {
        auto w = std::make_unique<Worker>();
        w->id = i;
        w->searcher = std::make_unique<Searcher>(tt, stop_flag);
        w->pos_copy = std::make_unique<Position>(GRID_3X3);
        workers.push_back(std::move(w));
    }
}

void ThreadPool::clear_tables() {
    std::lock_guard<std::mutex> lock(pool_mutex);
    for (auto& w : workers) {
        if (w && w->searcher) w->searcher->reset_tables();
    }
}

void ThreadPool::bind_thread_numa(std::thread& th, int tid, int total_active) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 1 || total_active > hw) return;

#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(tid % hw, &cpuset);
    pthread_setaffinity_np(th.native_handle(), sizeof(cpu_set_t), &cpuset);
#elif defined(_WIN32)
    if (tid < 64) {
        HANDLE hThread = nullptr;
        #if defined(__MINGW32__) && defined(_POSIX_THREADS)
            hThread = pthread_gethandle(th.native_handle());
        #else
            hThread = th.native_handle();
        #endif
        if (hThread) {
            SetThreadAffinityMask(hThread, static_cast<DWORD_PTR>(1ULL << (tid % hw)));
        }
    }
#else
    (void)th;
    (void)tid;
#endif
}

void ThreadPool::run_smp_search(const Position& root_pos, const SearchLimits& limits, std::function<void(const SearchResult&)> on_complete) {
    stop_flag.store(false, std::memory_order_relaxed);

    int active = 1;
    {
        std::lock_guard<std::mutex> lock(pool_mutex);
        active = std::max(1, static_cast<int>(workers.size()));
    }

    SearchLimits main_limits = limits;
    main_limits.threads = active;

    SearchLimits helper_limits = limits;
    helper_limits.print_info = false;
    helper_limits.multipv = 1;
    helper_limits.soft_time_ms = 0;
    helper_limits.hard_time_ms = 0;
    helper_limits.max_nodes = 0;
    helper_limits.infinite = true;
    helper_limits.threads = active;

    if (root_pos.is_terminal()) {
        SearchResult res = workers[0]->searcher->search(*workers[0]->pos_copy = root_pos, main_limits, 0);
        last_result = res;
        searching.store(false, std::memory_order_release);
        if (on_complete) on_complete(res);
        return;
    }

    int spawned = 1;
    for (int i = 1; i < active; ++i) {
        *workers[i]->pos_copy = root_pos;
        Worker* w = workers[i].get();
        SearchLimits hlim = helper_limits;
        if ((i & 1) == 1 && hlim.max_depth < MAX_PLY - 3) {
            hlim.max_depth += 1;
        }
        try {
            w->handle = std::thread([w, hlim]() {
                w->searcher->search(*w->pos_copy, hlim, w->id);
            });
            bind_thread_numa(w->handle, i, active);
            ++spawned;
        } catch (...) {
            break;
        }
    }

    main_limits.threads = spawned;
    *workers[0]->pos_copy = root_pos;
    SearchResult res = workers[0]->searcher->search(*workers[0]->pos_copy, main_limits, 0);

    stop_flag.store(true, std::memory_order_release);

    for (int i = 1; i < active; ++i) {
        if (workers[i]->handle.joinable()) {
            workers[i]->handle.join();
        }
    }

    uint64_t sum_nodes = 0;
    int max_act = res.actdepth;
    for (int i = 0; i < spawned; ++i) {
        sum_nodes += workers[i]->searcher->node_count();
        max_act = std::max(max_act, workers[i]->searcher->max_seldepth());
    }
    res.nodes = sum_nodes;
    res.actdepth = max_act;
    last_result = res;

    searching.store(false, std::memory_order_release);
    if (on_complete) on_complete(res);
}

void ThreadPool::start_search(const Position& pos, const SearchLimits& limits, std::function<void(const SearchResult&)> on_complete) {
    halt();
    wait();

    searching.store(true, std::memory_order_release);
    coordinator = std::thread([this, pos, limits, on_complete = std::move(on_complete)]() {
        run_smp_search(pos, limits, on_complete);
    });
}

SearchResult ThreadPool::search_sync(const Position& pos, const SearchLimits& limits) {
    halt();
    wait();

    searching.store(true, std::memory_order_release);
    run_smp_search(pos, limits, nullptr);
    return last_result;
}

void ThreadPool::halt() {
    stop_flag.store(true, std::memory_order_release);
}

void ThreadPool::wait() {
    if (coordinator.joinable()) {
        coordinator.join();
    }
}

bool ThreadPool::is_searching() const {
    return searching.load(std::memory_order_acquire);
}

uint64_t ThreadPool::total_nodes() const {
    std::lock_guard<std::mutex> lock(pool_mutex);
    uint64_t sum = 0;
    for (const auto& w : workers) {
        if (w && w->searcher) sum += w->searcher->node_count();
    }
    return sum;
}

}