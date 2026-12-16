#include "benchmark.h"

#include "utttn.h"

#include <chrono>
#include <iostream>

namespace QuantumOX {

const std::vector<std::string>& Benchmark::default_positions() {
    static const std::vector<std::string> positions = {
        "9/9/9/9/9/9/9/9/9 x - 0",
        "9/9/9/9/4X4/9/9/9/9 o 5* 1",
        "9/3X3O1/9/4OX3/1O2X4/3X5/9/1O7/9 x - 5",
        "2X6/1O7/9/3XO4/4X4/5O3/9/6X2/7O1 x 9* 4",
        "X2O5/1X2O4/2X6/3X5/4O4/5X3/6O2/7X1/8O o - 6",
        "XX1OO4/2O1X4/1X2O4/3XX4/4OO3/3O1X3/6XX1/6O2/7O1 x 4* 10",
        "2OXO1OXX/2OXO3O/1X2X2XX/X6X1/O1XX5/O2X1OOO1/1OO1OX2O/OX2OX3/X3O1X2 x 6* 19",
        "6O2/1X2O4/4X3X/1X7/2O6/3O1X1XO/4OX2X/X4XO2/2O1O1XO1 o 3* 11",
        "3X1OOOX/OX2OO1O1/O3X3X/XX2X2X1/2O5O/3O1X1XO/4OX2X/X1X2XO2/2O1O1XO1 x 6* 18",
        "2OXO1OXX/X1OXOX1XO/1XOXXX1XX/XO2O2XO/O1XX2X2/O1OX1OOO1/OOO1OXXOO/OX2OX3/X3O1X2 x 9* 26",
        "6O2/1X2O4/8X/1X7/2O6/3O1X3/5X3/X5O2/7O1 x 6* 7",
        "6OX1/2OXO4/1X6X/X8/O1XX5/O4O1O1/4OX2O/OX7/6X2 x 6* 11",
        "2OXO1OXX/2OXOX2O/1X2XX1XX/XO5XO/O1XX2X2/O2X1OOO1/1OO1OX1OO/OX2OX3/X3O1X2 x 3* 22",
        "3X2OO1/OX2O4/O3X3X/XX7/2O5O/3O1X1XO/4OX2X/X1X2XO2/2O1O1XO1 x 6* 15",
        "3X1OOOX/OX2OO1O1/OX1XX2OX/XXXOX2X1/2O4XO/3O1X1XO/1O2OX2X/XOXO1XO2/2OXO1XO1 x 5* 23",
        "6O2/1X2O4/4X3X/1X7/2O6/3O1X1X1/4OX3/X4XO2/4O2O1 o 6* 9",
        "3X1OOOX/OX2O2O1/O3X3X/XX2X2X1/2O5O/3O1X1XO/4OX2X/X1X2XO2/2O1O1XO1 o 2* 17",
        "7X1/4O4/8X/9/2XX5/O4O1O1/5X2O/OX7/6X2 o 3* 7",
        "2OXO1OXX/X1OXOX1XO/1X1XXX1XX/XO2O2XO/O1XX2X2/O1OX1OOO1/OOO1OXXOO/OX2OX3/X3O1X2 o 1* 25",
        "4O1OX1/2OXO4/1X2X3X/X6X1/O1XX5/O4OOO1/4OX2O/OX3X3/X3O1X2 o 7* 14",
        "6O2/1X2O4/8X/1X7/9/3O1X3/5X3/X5O2/7O1 o 4* 6",
        "6O2/1X2O4/4X3X/1X7/2O6/3O1X1XO/4OX3/X4XO2/2O1O1XO1 x 9* 11",
        "6O2/1X2O4/4X3X/1X7/2O6/3O1X1XO/4OX3/X4XO2/4O1XO1 o 7* 10",
        "7X1/4O4/8X/9/3X5/O4O3/8O/OX7/6X2 x 4* 6",
        "2OXO1OXX/2OXOX2O/1X2XX1XX/XO5X1/O1XX2X2/O2X1OOO1/1OO1OX1OO/OX2OX3/X3O1X2 o 6* 21",
        "2OXO1OXX/2OXOX1XO/1X1XXX1XX/XO2O2XO/O1XX2X2/O2X1OOO1/OOO1OX1OO/OX2OX3/X3O1X2 x 1* 24",
        "3X1OOOX/OX2OO1O1/O3X3X/XX1OX2X1/2O4XO/3O1X1XO/4OX2X/X1X2XO2/2O1O1XO1 x 1* 19",
        "6O2/1X2O4/4X3X/1X7/2O6/3O1X1XO/4OX3/X4XO2/4O2O1 x 9* 10",
        "2OXO1OX1/2OXO4/1X2X2XX/X6X1/O1XX5/O2X1OOO1/1OO1OX2O/OX2OX3/X3O1X2 x 3* 18",
        "3X1OOOX/OX2OO1O1/OX2X3X/XX1OX2X1/2O4XO/3O1X1XO/4OX2X/X1XO1XO2/2O1O1XO1 x 4* 20",
        "9/4O4/8X/1X7/9/5X3/5X3/6O2/7O1 o 3* 4",
        "X2X1OOOX/OX2OO1O1/OXOXX2OX/XXXOX2X1/2O4XO/3OXX1XO/1O1OOX2X/XOXO1XO2/2OXO1XO1 x 9* 25",
        "4O1OX1/2OXO4/1X2X3X/X6X1/O1XX5/O4O1O1/4OX2O/OX7/6X2 o 8* 12",
        "4O1OX1/2OXO4/1X2X2XX/X6X1/O1XX5/O4OOO1/2O1OX2O/OX3X3/X3O1X2 o 8* 15",
        "2OXO1OXX/X1OXOX1XO/1XOXXX1XX/XO2OO1XO/OXXXXOX2/O1OX1OOO1/OOO1OXXOO/OX2OX1O1/X3O1X1X x 6* 29",
        "3X1OOOX/OX2OO1O1/OX2X2OX/XXXOX2X1/2O4XO/3O1X1XO/4OX2X/X1XO1XO2/2OXO1XO1 o 7* 21",
        "6O2/1X2O4/8X/1X7/9/3O1X3/5X3/6O2/7O1 x 7* 6",
        "3X1OOOX/OX2OO1O1/O3X3X/XX2X2X1/2O4XO/3O1X1XO/4OX2X/X1X2XO2/2O1O1XO1 o 5* 18",
        "2OXO1OXX/2OXO3O/1X2XX1XX/XO5X1/O1XX2X2/O2X1OOO1/1OO1OX2O/OX2OX3/X3O1X2 x 9* 20",
        "2OXO1OXX/X1OXOX1XO/1X1XXX1XX/XO2O2XO/O1XX2X2/O2X1OOO1/OOO1OX1OO/OX2OX3/X3O1X2 o 4* 24",
        "6OX1/4O4/8X/9/2XX5/O4O1O1/5X2O/OX7/6X2 x 1* 8",
        "6O2/1X2O4/4X3X/1X7/2O6/3O1X1X1/4OX3/X5O2/4O2O1 x 8* 9",
        "3X2OO1/OX2O4/4X3X/1X7/2O6/3O1X1XO/4OX2X/X4XO2/2O1O1XO1 x 4* 13",
        "2OXO1OXX/2OXOX1XO/1X2XX1XX/XO5XO/O1XX2X2/O2X1OOO1/1OO1OX1OO/OX2OX3/X3O1X2 o 5* 22",
        "2OXO1OXX/2OXO3O/1X2X2XX/XO5X1/O1XX2X2/O2X1OOO1/1OO1OX2O/OX2OX3/X3O1X2 x 2* 20",
        "6OX1/2OXO4/1X6X/X6X1/O1XX5/O4O1O1/4OX2O/OX7/6X2 o 2* 11",
        "6OX1/3XO4/1X6X/9/2XX5/O4O1O1/4OX2O/OX7/6X2 o 4* 9",
        "3X1OOOX/OX2OO1O1/OX2X2OX/XXXOX2X1/2O4XO/3O1X1XO/1O2OX2X/X1XO1XO2/2OXO1XO1 x 2* 22",
        "2OXO1OXX/2OXOX1XO/1X1XXX1XX/XO2O2XO/O1XX2X2/O2X1OOO1/1OO1OX1OO/OX2OX3/X3O1X2 o 7* 23",
        "6O2/1X2O4/8X/1X7/2O6/3O1X1X1/5X3/X5O2/7O1 o 8* 7"
    };
    return positions;
}



BenchResult Benchmark::run(ThreadPool& pool, TranspositionTable& tt, int depth) {
    BenchResult out;
    const auto& positions = default_positions();
    const int total = static_cast<int>(positions.size());

    int threads = pool.thread_count();
    if (threads <= 1) {
        std::cout << "info Using 1 thread" << std::endl;
    } else {
        std::cout << "info Using " << threads << " threads" << std::endl;
    }

    auto t0 = std::chrono::steady_clock::now();

    for (int i = 0; i < total; ++i) {
        Position pos;
        if (!pos.from_utttn(positions[i])) continue;

        std::cout << "\nPosition " << (i + 1) << ": " << (i + 1) << "/" << total
                  << " (" << pos.to_utttn() << ")" << std::endl;

        tt.clear(threads);
        pool.clear_tables();

        SearchLimits lim;
        lim.max_depth = depth;
        lim.threads = threads;
        lim.print_info = true;

        SearchResult sr = pool.search_sync(pos, lim);

        std::cout << "best " << move_to_string(sr.best_move);
        if (sr.best_move != MOVE_NONE && sr.ponder_move != MOVE_NONE) {
            std::cout << " pred " << move_to_string(sr.ponder_move);
        }
        std::cout << std::endl;

        out.total_nodes += sr.nodes;
        ++out.positions_run;
    }

    auto t1 = std::chrono::steady_clock::now();
    out.total_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    int64_t safe_ms = out.total_time_ms > 0 ? out.total_time_ms : 1;
    out.nps = (out.total_nodes * 1000ULL) / static_cast<uint64_t>(safe_ms);

    std::cout << "\n===========================\n"
              << "Total time (ms) : " << out.total_time_ms << "\n"
              << "Nodes searched  : " << out.total_nodes << "\n"
              << "Nodes/second    : " << out.nps << std::endl;

    return out;
}

}
