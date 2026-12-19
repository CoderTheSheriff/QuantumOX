#include "benchmark.h"

#include "utttn.h"

#include <chrono>
#include <iostream>

namespace QuantumOX {

const std::vector<std::string>& Benchmark::default_positions() {
    static const std::vector<std::string> positions = {
        "XO5O1/XO3O1OX/1O1XXX1XO/3XXX2O/1XX4OX/1XOO2OX1/2X1OXO1O/O1XOOOO2/OOXX2X1X x - 23",
        "3X2OO1/O2O1OX2/1X3X1XX/1O3O2X/XX6X/O6O1/1XX2X1XO/5O3/5OO2 o 3 14",
        "3X3O1/O2O2X2/5X2X/1O3O3/XX7/O8/1XX5O/9/6O2 x 3 9",
        "3X2OO1/O2O2X2/5X1XX/1O3O2X/XX7/O8/1XX5O/5O3/6O2 x 1 11",
        "4XO3/9/3XX1XXX/9/9/1X1O5/1O2OO2O/3O3X1/1X2OX2O o 7 10",
        "9/9/1X3O2O/5XOX1/5X2O/9/9/7OX/4O3X x 8 7",
        "2X1X1O2/2O1O2O1/7X1/3X2X2/2OX2X2/1O1X5/1O3X3/4O4/9 o 1 9",
        "4XO3/9/4X2XX/9/9/1X1O5/4OO2O/3O3X1/1X2OX2O x 3 9",
        "5X3/5O1X1/OX1X1OO1O/4OXOX1/2O2X2O/X6X1/XOO1X4/O5XOX/XX1OOO2X x 6 17",
        "9/9/4X3X/9/9/1X1O5/4OO3/3O3X1/1X6O x 2 6",
        "XO5O1/X4O1OX/1O1XXX1X1/3XX3O/1X5OX/2OO3X1/2X1OXO1O/O2O1O3/OOXX2X2 x 4 18",
        "9/2O6/7X1/6X2/2OX2X2/1O7/5X3/4O4/9 o 3 5",
        "8O/1OX6/1O4X1X/3X2X2/9/6O2/2X3O2/8O/O1X6 x 8 8",
        "1X1X2OO1/OXOO1OX2/1X3XOXX/1O1O1O2X/XXOX4X/O6OX/XXX2X1XO/5O1O1/5OO2 o 2 19",
        "9/5O1X1/OX1X1O2O/4OXOX1/5X2O/X6X1/XOO1X4/O6OX/X2OO3X x 2 14",
        "3X3O1/O2O2X2/5X2X/1O7/XX7/O8/1XX5O/9/6O2 o 5 8",
        "9/X1OOX4/9/7X1/2O4X1/1X1OO2X1/1O1X5/5O3/X2O5 x 7 9",
        "4XO3/9/3XX1XXX/9/9/1X1O5/OO2OO2O/3O3X1/1X2OX2O x 1 11",
        "4XO3/9/4X1XXX/9/9/1X1O5/4OO2O/3O3X1/1X2OX2O o 7 9",
        "7O1/6X2/5X2X/1O7/9/9/2X5O/9/6O2 x 2 5",
        "XO5O1/XO3O1OX/1O1XXX1X1/3XX3O/1XX4OX/2OO2OX1/2X1OXO1O/O1XO1O3/OOXX2X2 x 5 20",
        "9/2XO4X/2X6/3O3X1/XXO1O1OXO/2OX3X1/2O2O3/6X1O/9 x 3 11",
        "1X1X2OOX/OXOOOOX1O/1X3XOXX/OO1OOO2X/XXOXX3X/O1X4OX/XXX2X1XO/3X1O1O1/5OO2 o 4 23",
        "XO4XO1/XO3OXOX/1O1XXX1XO/3XXX2O/1XX4OX/1XOO2OX1/2X1OXOOO/O1XOOOO2/OOXX2X1X o 4 24",
        "3X3O1/O2O2X2/5X1XX/1O3O2X/XX7/O8/1XX5O/5O3/6O2 o 3 10",
        "1X1X2OOX/OXOOOOXXO/1X3XOXX/OOOOOO2X/XXOXX3X/O1X4OX/XXXXOX1XO/3XOO1O1/5OO2 x - 26",
        "1X2XO3/1O1OOO3/3XX1XXX/1X1XXX3/9/1X1O3X1/OO2OO2O/3OO2XO/1X2OX2O x 6 17",
        "2X1X1O2/O1OOO2O1/7XX/1XOX2X2/X1OX2X2/1O1X5/1O3X3/4O4/7O1 x 8 13",
        "XO5O1/X6OX/1O2XX1X1/3XX3O/1X5OX/2OO5/2X2XO1O/3O1O3/OOXX2X2 o 2 15",
        "2X1X1O2/O1O1O2O1/7X1/1X1X2X2/2OX2X2/1O1X5/1O3X3/4O4/9 o 2 10",
        "9/5O3/OX3O2O/5XOX1/5X2O/7X1/X1O1X4/7OX/X2OO3X x 3 11",
        "XXO1XO3/1OXOOO3/3XX1XXX/1X1XXXO2/OXX3O1X/1X1O2OX1/OOX1OO2O/XOOOO2XO/OXX1OX2O x - 25",
        "XXXOX1O2/O1OOO2O1/5O1XX/1XOX2X2/X1OX2X1O/OO1X2X2/OO3X1X1/4OX3/7O1 x 7 18",
        "9/2XO4X/2X6/3O3X1/XXO1O1OXO/2OX3X1/2O6/6X1O/9 o 8 10",
        "4OO1X1/X1OOX4/2OX2X2/7X1/2O4X1/1X1OO2X1/XOOX3X1/5O3/X1OO5 x 9 14",
        "1X1X2OOX/OXOOOOX1O/1X3XOXX/OO1OOO2X/XXOXX3X/O1X4OX/XXX2X1XO/5O1O1/5OO2 x - 23",
        "3X2OO1/O1OO1OX2/1X3XOXX/1O3O2X/XX1X4X/O6OX/XXX2X1XO/5O1O1/5OO2 o 4 17",
        "3X2OO1/O2O2X2/1X3X1XX/1O3O2X/XX7/O8/1XX5O/5O3/5OO2 x 9 12",
        "XO4XO1/XO3O1OX/1O1XXX1XO/3XXX2O/1XX4OX/1XOO2OX1/2X1OXOOO/O1XOOOO2/OOXX2X1X x - 24",
        "5X3/5OXX1/OX1X1OO1O/4OXOX1/2O2X2O/X4XXX1/XOO1X3O/OO4XOX/XX1OOO2X o 4 19",
        "8O/1OX6/1O4X1X/3X2X2/9/6O2/2X3O2/8O/O1X1X4 o 8 8",
        "3X2OO1/O2O2X2/1X3X1XX/1O3O2X/XX7/O8/1XX5O/5O3/6O2 o 8 11",
        "1X2XO3/1OXOOO3/3XX1XXX/1X1XXXO2/OXX3O1X/1X1O2OX1/OOX1OO2O/3OO2XO/OX2OX2O x 7 22",
        "5X3/5O1X1/OX1X1OO1O/4OXOX1/5X2O/X6X1/XOO1X4/O5XOX/XX1OOO2X o 4 16",
        "1X2XO3/9/3XX1XXX/9/9/1X1O5/OO2OO2O/3O3X1/1X2OX2O o 2 11",
        "XO4XO1/XO3OXOX/1O1XXX1XO/1X1XXX2O/OXX4OX/1XOO2OX1/2X1OXOOO/O1XOOOO2/OOXX2X1X o - 25",
        "1X2XO3/1OXOOO3/3XX1XXX/1X1XXXO2/O1X3O1X/1X1O2OX1/OOX1OO2O/3OO2XO/1X2OX2O x 4 21",
        "4XO3/2XOO2XX/2X5X/3OX2X1/XXO1O1OXO/2OX3X1/1OO2O3/6X1O/6X1O o 5 15",
        "4O4/X1OOX4/2OX5/7X1/2O4X1/1X1OO2X1/XO1X3X1/5O3/X2O5 o 7 11",
        "XO5O1/X4O1OX/1O1XXX1X1/3XX3O/1X5OX/2OO3X1/2X1OXO1O/3O1O3/OOXX2X2 o 7 17",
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
