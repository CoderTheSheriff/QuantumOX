#include "u3p.h"

#include "benchmark.h"
#include "bitboard.h"
#include "evaluate.h"
#include "nn3u.h"
#include "movegen.h"
#include "search.h"
#include "thread.h"
#include "timeman.h"
#include "tt.h"
#include "types.h"
#include "utttn.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <csignal>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <sys/wait.h>
#include <unistd.h>
#elif defined(__linux__)
#include <csignal>
#include <fcntl.h>
#include <limits.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace QuantumOX::U3P {

namespace {

struct EngineOptions {
    GridSize grid_support = GRID_3X3;
    int threads = 1;
    size_t hash_mb = 16;
    int move_overhead = 20;
    int multipv = 1;
    std::string endgame_tb_path;
    std::string eval_file = NN3U::DEFAULT_EVAL_FILE;
};

struct DatagenConfig {
    int threads = 1;
    uint64_t nodes = 5000;
    uint64_t positions = 1000;
    bool has_positions = false;
    uint64_t games = 0;
    bool has_games = false;
    size_t hash_mb = 16;
    std::string output_path;
    std::string book_path;
    std::string filter_input_path;
    std::string resume_path;
    GridSize grid = GRID_3X3;
    bool write_utttn = false;
    bool strict_utttn = false;
    bool plain_utttn = false;
    int rand_plies_min = 0;
    int rand_plies_max = 0;
    int min_fullmove = 0;
    int max_fullmove = 0;
    bool dedup = false;
    uint64_t verify_nodes = 0;
    int max_score_cb = 0;
    int max_uncontested = 0;
    bool merge_output = false;
    bool show_help = false;
};

#pragma pack(push, 1)
struct DatagenGameHeader {
    char magic[4];
    uint16_t version;
    uint8_t grid_n;
    uint8_t wdl;
    uint32_t num_plies;
    uint64_t seed;
};

struct DatagenPlyPrefix {
    uint16_t move;
    int16_t score_cb;
    uint8_t side;
    uint8_t target;
    uint32_t macro_x;
    uint32_t macro_o;
    uint32_t macro_draw;
};
#pragma pack(pop)

struct RecordedPly {
    DatagenPlyPrefix prefix;
    uint32_t x_boards[MAX_MINIBOARDS];
    uint32_t o_boards[MAX_MINIBOARDS];
    std::string utttn;
};

struct CandidateEntry {
    std::string utttn;
    std::string suffix;
    int source_idx = 0;
};

std::string grid_to_string(GridSize gs) {
    if (gs == GRID_4X4) return "4x4";
    if (gs == GRID_5X5) return "5x5";
    return "3x3";
}

bool parse_grid_string(const std::string& s, GridSize& out) {
    std::string v = s;
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
        v = v.substr(1, v.size() - 2);
    }
    if (v == "3x3" || v == "3") {
        out = GRID_3X3;
        return true;
    }
    if (v == "4x4" || v == "4") {
        out = GRID_4X4;
        return true;
    }
    if (v == "5x5" || v == "5") {
        out = GRID_5X5;
        return true;
    }
    return false;
}

bool parse_int64(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    size_t idx = 0;
    try {
        long long val = std::stoll(s, &idx, 10);
        if (idx != s.size()) return false;
        out = static_cast<int64_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_plies_range(const std::string& s, int& out_min, int& out_max) {
    size_t dash = s.find('-');
    if (dash == std::string::npos) {
        int64_t v = 0;
        if (!parse_int64(s, v) || v < 0) return false;
        out_min = static_cast<int>(v);
        out_max = static_cast<int>(v);
        return true;
    }
    int64_t lo = 0;
    int64_t hi = 0;
    if (!parse_int64(s.substr(0, dash), lo) || !parse_int64(s.substr(dash + 1), hi)) return false;
    if (lo < 0 || hi < 0) return false;
    if (lo > hi) std::swap(lo, hi);
    out_min = static_cast<int>(lo);
    out_max = static_cast<int>(hi);
    return true;
}

std::filesystem::path get_executable_dir() {
    namespace fs = std::filesystem;
#if defined(_WIN32)
    std::wstring buf(32768, L'\0');
    DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (len > 0 && len < buf.size()) {
        buf.resize(len);
        return fs::path(buf).parent_path();
    }
#elif defined(__linux__)
    std::string buf(PATH_MAX, '\0');
    ssize_t len = readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (len > 0) {
        buf.resize(static_cast<size_t>(len));
        return fs::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            std::error_code ec;
            fs::path p = fs::weakly_canonical(fs::path(buf.c_str()), ec);
            if (!ec) return p.parent_path();
            return fs::path(buf.c_str()).parent_path();
        }
    }
#endif
    std::error_code ec;
    return fs::current_path(ec);
}

struct SleepInhibitor {
#if defined(_WIN32)
    bool active = false;
    SleepInhibitor() {
        EXECUTION_STATE prev = SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED);
        if (prev == 0) {
            prev = SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        }
        active = (prev != 0);
    }
    ~SleepInhibitor() {
        if (active) {
            SetThreadExecutionState(ES_CONTINUOUS);
        }
    }
#elif defined(__APPLE__)
    pid_t child_pid = -1;
    SleepInhibitor() {
        pid_t self_pid = getpid();
        pid_t pid = fork();
        if (pid == 0) {
            int devnull = open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                dup2(devnull, STDIN_FILENO);
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                if (devnull > 2) close(devnull);
            }
            std::string pid_str = std::to_string(self_pid);
            char arg0[] = "caffeinate";
            char arg1[] = "-i";
            char arg2[] = "-w";
            char* argv[] = {arg0, arg1, arg2, pid_str.data(), nullptr};
            execvp("caffeinate", argv);
            _exit(127);
        }
        if (pid > 0) child_pid = pid;
    }
    ~SleepInhibitor() {
        if (child_pid > 0) {
            kill(child_pid, SIGTERM);
            waitpid(child_pid, nullptr, 0);
        }
    }
#elif defined(__linux__)
    pid_t child_pid = -1;
    SleepInhibitor() {
        pid_t pid = fork();
        if (pid == 0) {
            int devnull = open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                dup2(devnull, STDIN_FILENO);
                dup2(devnull, STDOUT_FILENO);
                dup2(devnull, STDERR_FILENO);
                if (devnull > 2) close(devnull);
            }
            char arg0[] = "systemd-inhibit";
            char arg1[] = "--what=sleep:idle";
            char arg2[] = "--who=QuantumOX";
            char arg3[] = "--why=datagen";
            char arg4[] = "--mode=block";
            char arg5[] = "sleep";
            char arg6[] = "infinity";
            char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6, nullptr};
            execvp("systemd-inhibit", argv);
            _exit(127);
        }
        if (pid > 0) child_pid = pid;
    }
    ~SleepInhibitor() {
        if (child_pid > 0) {
            kill(child_pid, SIGTERM);
            waitpid(child_pid, nullptr, 0);
        }
    }
#else
    SleepInhibitor() = default;
    ~SleepInhibitor() = default;
#endif
    SleepInhibitor(const SleepInhibitor&) = delete;
    SleepInhibitor& operator=(const SleepInhibitor&) = delete;
};

bool is_book_mode(const DatagenConfig& cfg) {
    return cfg.strict_utttn || cfg.plain_utttn;
}

std::string resolve_input_path(const std::string& raw, const std::string& default_subdir = "") {
    namespace fs = std::filesystem;
    fs::path p(raw);
    if (p.is_absolute()) return p.string();
    std::error_code ec;
    if (fs::exists(p, ec)) return p.string();
    fs::path exe_dir = get_executable_dir();
    fs::path exe_rel = exe_dir / p;
    if (fs::exists(exe_rel, ec)) return exe_rel.string();
    if (!default_subdir.empty() && (!p.has_parent_path() || p.parent_path().empty())) {
        fs::path cwd_sub = fs::path(default_subdir) / p;
        if (fs::exists(cwd_sub, ec)) return cwd_sub.string();
        fs::path exe_sub = exe_dir / default_subdir / p;
        if (fs::exists(exe_sub, ec)) return exe_sub.string();
        return exe_sub.string();
    }
    return exe_rel.string();
}

std::string resolve_datagen_filename(const std::string& base,
                                     int tid,
                                     int total_threads,
                                     const std::string& default_ext,
                                     bool force_ext,
                                     bool is_book) {
    namespace fs = std::filesystem;
    fs::path exe_dir = get_executable_dir();
    const std::string default_dir = is_book ? "books" : "data";
    const std::string default_stem = is_book ? "book" : "dataset";
    if (base.empty()) {
        fs::path dir = exe_dir / default_dir;
        if (tid < 0 || total_threads <= 1) {
            return (dir / (default_stem + default_ext)).string();
        }
        return (dir / (default_stem + "_t" + std::to_string(tid) + default_ext)).string();
    }
    std::error_code ec;
    fs::path p(base);
    bool trailing_sep = (!base.empty() && (base.back() == '/' || base.back() == '\\'));
    if (!p.is_absolute()) {
        fs::path direct = exe_dir / p;
        if (trailing_sep || fs::is_directory(direct, ec)) {
            p = direct;
        } else if (!p.has_parent_path() || p.parent_path().empty()) {
            p = exe_dir / default_dir / p;
        } else {
            p = direct;
        }
    }
    if (fs::is_directory(p, ec) || trailing_sep) {
        if (tid < 0 || total_threads <= 1) {
            return (p / (default_stem + default_ext)).string();
        }
        return (p / (default_stem + "_t" + std::to_string(tid) + default_ext)).string();
    }
    fs::path parent = p.parent_path();
    std::string stem = p.stem().string();
    std::string ext = force_ext ? default_ext : p.extension().string();
    if (ext.empty()) ext = default_ext;
    if (tid < 0 || total_threads <= 1) {
        return (parent / (stem + ext)).string();
    }
    return (parent / (stem + "_t" + std::to_string(tid) + ext)).string();
}

void ensure_parent_dir(const std::string& fname) {
    namespace fs = std::filesystem;
    try {
        fs::path fp(fname);
        if (fp.has_parent_path() && !fp.parent_path().empty()) {
            std::error_code ec;
            fs::create_directories(fp.parent_path(), ec);
        }
    } catch (...) {}
}

void print_datagen_help() {
    std::cout
        << "QuantumOX datagen options:\n"
        << "  --grid <3x3|4x4|5x5>       Board grid size (default: current GridSupport)\n"
        << "  --threads <N>              Worker threads (default: 1, max: " << MAX_THREADS << ")\n"
        << "  --nodes <N>                Search nodes per move during self-play (default: 5000)\n"
        << "  --positions <N>            Target positions to generate (default: 1000)\n"
        << "  --games <N>                Target games to generate (default: 0 = unlimited)\n"
        << "  --hash <MiB>               Hash table size per worker in MiB (default: 16)\n"
        << "  --output <path>            Output file or directory (defaults: books/ for books, data/ for training data)\n"
        << "  --utttn                    Write .utttn file(s) alongside .bin\n"
        << "  --strict-utttn             Write ONLY .utttn file(s), no .bin\n"
        << "  --plain-utttn              Write bare UTTTN lines (omit '| score | wdl')\n"
        << "  --random-plies <N|LO-HI>   Random opening half-moves per game (default: 0)\n"
        << "  --book <path>              Start games from random positions in a .utttn book\n"
        << "  --min-fullmove <N>         Final check: keep positions with fullmove >= N\n"
        << "  --max-fullmove <N>         Final check: keep positions with fullmove <= N\n"
        << "  --dedup                    Final check: remove duplicate board/side/target prefixes\n"
        << "  --verify-nodes <N>         Final check: search each unique position for N nodes\n"
        << "  --max-score <cb>           Final check: drop positions with |score| > cb\n"
        << "  --max-uncontested <N>      Final check: drop positions with >= N uncontested boards\n"
        << "  --merge                    Merge all thread .bin / .utttn outputs into one file\n"
        << "  --filter-input <path>      Skip generation and run final check on an existing .utttn file\n"
        << "  --resume <folder>          Resume from existing .bin/.utttn files in folder and finish remaining positions\n"
        << "  --help, -h                 Show this help message\n"
        << "\n"
        << "Example opening book command:\n"
        << "  datagen --grid 3x3 --threads 4 --positions 25000 --strict-utttn --plain-utttn --random-plies 6-10 \\\n"
        << "          --min-fullmove 3 --max-fullmove 6 --dedup --verify-nodes 2000 --max-score 200 \\\n"
        << "          --max-uncontested 2 --merge --output book.utttn\n"
        << std::flush;
}

bool load_book_utttns(const std::string& raw_path, GridSize grid, std::vector<std::string>& out) {
    std::string resolved = resolve_input_path(raw_path, "books");
    std::ifstream in(resolved);
    if (!in.is_open()) return false;

    Position test_pos(grid);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string b, s, t, m;
        if (!(iss >> b >> s >> t >> m)) continue;
        std::string u = b + " " + s + " " + t + " " + m;
        if (test_pos.from_utttn(u) && test_pos.grid_size() == grid && !test_pos.is_terminal()) {
            out.push_back(std::move(u));
        }
    }
    return !out.empty();
}

bool parse_utttn_line(const std::string& line,
                      std::string& out_utttn,
                      std::string& out_prefix_key,
                      int& out_fullmove,
                      std::string& out_suffix) {
    std::string trimmed = line;
    if (!trimmed.empty() && trimmed.back() == '\r') trimmed.pop_back();
    if (trimmed.empty()) return false;

    std::string main_part = trimmed;
    out_suffix.clear();
    size_t bar = trimmed.find('|');
    if (bar != std::string::npos) {
        main_part = trimmed.substr(0, bar);
        out_suffix = trimmed.substr(bar);
    }

    std::istringstream iss(main_part);
    std::string b, s, t, m;
    if (!(iss >> b >> s >> t >> m)) return false;

    int64_t fm = 0;
    if (!parse_int64(m, fm) || fm < 0) return false;

    out_fullmove = static_cast<int>(fm);
    out_prefix_key = b + " " + s + " " + t;
    out_utttn = out_prefix_key + " " + m;
    return true;
}

void run_final_utttn_check(const DatagenConfig& cfg,
                           const std::vector<std::string>& input_files,
                           int active_workers) {
    namespace fs = std::filesystem;
    auto t0 = std::chrono::steady_clock::now();

    std::unordered_set<std::string> seen;
    std::vector<CandidateEntry> candidates;
    uint64_t raw_lines = 0;
    Position check_pos(cfg.grid);

    for (size_t fi = 0; fi < input_files.size(); ++fi) {
        std::ifstream in(input_files[fi]);
        if (!in.is_open()) continue;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            ++raw_lines;

            std::string u;
            std::string key;
            std::string suffix;
            int fm = 0;
            if (!parse_utttn_line(line, u, key, fm, suffix)) continue;

            if (cfg.min_fullmove > 0 && fm < cfg.min_fullmove) continue;
            if (cfg.max_fullmove > 0 && fm > cfg.max_fullmove) continue;

            if (!seen.insert(key).second) continue;

            if (!check_pos.from_utttn(u)) continue;
            if (check_pos.is_terminal()) continue;

            if (cfg.max_uncontested > 0) {
                int x_won = std::popcount(check_pos.macro_mask_x());
                int o_won = std::popcount(check_pos.macro_mask_o());
                if ((x_won >= cfg.max_uncontested && o_won == 0) ||
                    (o_won >= cfg.max_uncontested && x_won == 0)) {
                    continue;
                }
            }

            CandidateEntry ce;
            ce.utttn = std::move(u);
            ce.suffix = std::move(suffix);
            ce.source_idx = static_cast<int>(fi);
            candidates.push_back(std::move(ce));
        }
    }

    uint64_t unique_count = candidates.size();
    std::vector<uint8_t> keep(candidates.size(), 1);

    if (cfg.verify_nodes > 0 && !candidates.empty()) {
        std::cout << "info datagen final check: verifying " << unique_count
                  << " unique positions with " << cfg.verify_nodes
                  << " nodes across " << cfg.threads << " thread(s)" << std::endl;

        std::atomic<size_t> next_idx{0};
        std::atomic<uint64_t> checked{0};
        std::atomic<uint64_t> kept_so_far{0};
        std::atomic<uint64_t> next_rep{500};
        std::mutex log_mtx;

        int num_t = std::min<int>(cfg.threads, static_cast<int>(candidates.size()));
        if (num_t < 1) num_t = 1;

        std::vector<std::thread> vworkers;
        vworkers.reserve(static_cast<size_t>(num_t));

        for (int t = 0; t < num_t; ++t) {
            vworkers.emplace_back([&]() {
                TranspositionTable local_tt;
                local_tt.resize(std::min<size_t>(cfg.hash_mb, 64), 1);
                std::atomic<bool> local_stop{false};
                auto searcher = std::make_unique<Searcher>(local_tt, local_stop);
                Position pos(cfg.grid);

                SearchLimits sl;
                sl.max_depth = 32;
                sl.max_nodes = cfg.verify_nodes;
                sl.threads = 1;
                sl.print_info = false;

                while (true) {
                    size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= candidates.size()) break;

                    bool ok = false;
                    if (pos.from_utttn(candidates[idx].utttn) && !pos.is_terminal()) {
                        local_tt.clear(1);
                        searcher->reset_tables();
                        SearchResult sr = searcher->search(pos, sl, 0);
                        if (sr.best_move != MOVE_NONE) {
                            if (cfg.max_score_cb <= 0 || std::abs(static_cast<int>(sr.score)) <= cfg.max_score_cb) {
                                ok = true;
                            }
                        }
                    }

                    keep[idx] = ok ? 1 : 0;
                    if (ok) kept_so_far.fetch_add(1, std::memory_order_relaxed);
                    uint64_t c = checked.fetch_add(1, std::memory_order_relaxed) + 1;

                    uint64_t rep = next_rep.load(std::memory_order_relaxed);
                    while (c >= rep) {
                        if (next_rep.compare_exchange_weak(rep, rep + 500ULL, std::memory_order_relaxed)) {
                            std::lock_guard<std::mutex> lk(log_mtx);
                            std::cout << "info datagen verify checked=" << c << "/" << unique_count
                                      << " kept=" << kept_so_far.load(std::memory_order_relaxed) << std::endl;
                            break;
                        }
                    }
                }
            });
        }

        for (auto& th : vworkers) {
            if (th.joinable()) th.join();
        }
    } else if (cfg.max_score_cb > 0 && !candidates.empty()) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (!candidates[i].suffix.empty()) {
                std::istringstream iss(candidates[i].suffix);
                std::string bar_tok;
                int64_t sc = 0;
                if (iss >> bar_tok && bar_tok == "|" && iss >> sc) {
                    if (std::abs(sc) > cfg.max_score_cb) {
                        keep[i] = 0;
                    }
                }
            }
        }
    }

    uint64_t kept_total = 0;
    const bool single_out = cfg.merge_output || !cfg.filter_input_path.empty() || active_workers <= 1;
    std::string final_out_desc;

    if (single_out) {
        const bool book_mode = is_book_mode(cfg) || !cfg.filter_input_path.empty();
        std::string out_fname = resolve_datagen_filename(cfg.output_path, -1, 1, ".utttn", true, book_mode);
        if (cfg.output_path.empty() && active_workers == 1 && !cfg.merge_output && cfg.filter_input_path.empty()) {
            out_fname = resolve_datagen_filename(cfg.output_path, 0, 1, ".utttn", true, book_mode);
        }
        ensure_parent_dir(out_fname);
        std::ofstream out(out_fname, std::ios::trunc);
        if (!out.is_open()) {
            std::cout << "info datagen error: failed to open final output file '" << out_fname << "'" << std::endl;
            return;
        }
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (!keep[i]) continue;
            if (cfg.plain_utttn || candidates[i].suffix.empty()) {
                out << candidates[i].utttn << '\n';
            } else {
                out << candidates[i].utttn << " " << candidates[i].suffix << '\n';
            }
            ++kept_total;
        }
        out.flush();
        final_out_desc = out_fname;

        if (cfg.merge_output && cfg.filter_input_path.empty()) {
            for (const auto& f : input_files) {
                if (f != out_fname) {
                    std::error_code ec;
                    fs::remove(f, ec);
                }
            }
        }
    } else {
        std::vector<std::ofstream> outs(input_files.size());
        for (size_t fi = 0; fi < input_files.size(); ++fi) {
            outs[fi].open(input_files[fi], std::ios::trunc);
        }
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (!keep[i]) continue;
            int fi = candidates[i].source_idx;
            if (fi >= 0 && static_cast<size_t>(fi) < outs.size() && outs[static_cast<size_t>(fi)].is_open()) {
                if (cfg.plain_utttn || candidates[i].suffix.empty()) {
                    outs[static_cast<size_t>(fi)] << candidates[i].utttn << '\n';
                } else {
                    outs[static_cast<size_t>(fi)] << candidates[i].utttn << " " << candidates[i].suffix << '\n';
                }
                ++kept_total;
            }
        }
        for (auto& o : outs) {
            if (o.is_open()) o.flush();
        }
        final_out_desc = input_files.empty() ? "" : input_files[0];
    }

    auto t1 = std::chrono::steady_clock::now();
    int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cout << "info Datagen final check complete: input=" << raw_lines
              << " unique=" << unique_count
              << " kept=" << kept_total
              << " output=" << final_out_desc
              << " time=" << ms << "ms" << std::endl;
}

bool matches_resume_stem(const std::string& file_stem, const std::string& target_stem) {
    if (target_stem.empty()) return true;
    if (file_stem == target_stem) return true;
    std::string prefix = target_stem + "_t";
    if (file_stem.size() <= prefix.size()) return false;
    if (file_stem.compare(0, prefix.size(), prefix) != 0) return false;
    for (size_t i = prefix.size(); i < file_stem.size(); ++i) {
        if (file_stem[i] < '0' || file_stem[i] > '9') return false;
    }
    return true;
}

void scan_and_repair_bin_file(const std::filesystem::path& p, uint64_t& out_positions, uint64_t& out_games) {
    namespace fs = std::filesystem;
    std::error_code ec;
    uint64_t file_size = fs::file_size(p, ec);
    if (ec || file_size == 0) return;

    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return;

    uint64_t offset = 0;
    uint64_t valid_bytes = 0;
    DatagenGameHeader hdr{};
    while (offset + sizeof(DatagenGameHeader) <= file_size) {
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(DatagenGameHeader))) break;
        if (hdr.magic[0] != 'Q' || hdr.magic[1] != 'O' || hdr.magic[2] != 'X' || hdr.magic[3] != 'D') break;
        if (hdr.grid_n < 3 || hdr.grid_n > 5) break;
        uint64_t n2 = static_cast<uint64_t>(hdr.grid_n) * static_cast<uint64_t>(hdr.grid_n);
        uint64_t ply_bytes = sizeof(DatagenPlyPrefix) + 2ULL * n2 * sizeof(uint32_t);
        uint64_t game_bytes = static_cast<uint64_t>(hdr.num_plies) * ply_bytes;
        uint64_t next_off = offset + sizeof(DatagenGameHeader) + game_bytes;
        if (next_off > file_size) break;
        out_positions += static_cast<uint64_t>(hdr.num_plies);
        out_games += 1ULL;
        offset = next_off;
        valid_bytes = offset;
    }
    in.close();

    if (valid_bytes < file_size) {
        fs::resize_file(p, valid_bytes, ec);
    }
}

void scan_and_repair_utttn_file(const std::filesystem::path& p, uint64_t& out_positions) {
    namespace fs = std::filesystem;
    std::error_code ec;
    uint64_t file_size = fs::file_size(p, ec);
    if (ec || file_size == 0) return;

    std::ifstream in(p, std::ios::binary);
    if (!in.is_open()) return;

    std::string line;
    std::string u;
    std::string key;
    std::string suffix;
    int fm = 0;
    uint64_t valid_bytes = 0;
    while (std::getline(in, line)) {
        bool had_nl = !in.eof();
        std::streampos pos_after = in.tellg();
        if (parse_utttn_line(line, u, key, fm, suffix)) {
            ++out_positions;
            if (pos_after >= 0) {
                valid_bytes = static_cast<uint64_t>(pos_after);
            } else if (!had_nl) {
                valid_bytes = file_size;
            }
        } else if (!had_nl) {
            break;
        }
    }
    in.close();

    if (valid_bytes < file_size) {
        fs::resize_file(p, valid_bytes, ec);
    }
}

void merge_bin_outputs(const DatagenConfig& cfg, const std::vector<std::string>& input_files) {
    namespace fs = std::filesystem;
    if (input_files.size() <= 1) return;
    std::string out_fname = resolve_datagen_filename(cfg.output_path, -1, 1, ".bin", false, false);
    ensure_parent_dir(out_fname);

    std::ofstream out(out_fname, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        std::cout << "info datagen error: failed to open merged bin file '" << out_fname << "'" << std::endl;
        return;
    }

    std::vector<char> buf(1024 * 1024);
    uint64_t total_bytes = 0;
    for (const auto& f : input_files) {
        if (f == out_fname) continue;
        std::ifstream in(f, std::ios::binary);
        if (!in.is_open()) {
            std::cout << "info datagen warning: failed to read shard '" << f << "' during merge" << std::endl;
            continue;
        }
        while (in) {
            in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
            std::streamsize got = in.gcount();
            if (got > 0) {
                out.write(buf.data(), got);
                total_bytes += static_cast<uint64_t>(got);
            }
        }
    }
    out.flush();
    if (!out.good()) {
        std::cout << "info datagen error: write failed while merging '" << out_fname << "'" << std::endl;
        return;
    }
    out.close();

    for (const auto& f : input_files) {
        if (f != out_fname) {
            std::error_code ec;
            fs::remove(f, ec);
        }
    }

    std::cout << "info Datagen merged " << input_files.size()
              << " bin shards -> " << out_fname
              << " (" << total_bytes << " bytes)" << std::endl;
}

void run_datagen_worker(const DatagenConfig& cfg,
                        int tid,
                        uint64_t target_positions,
                        uint64_t target_games,
                        const std::vector<std::string>& book_positions,
                        std::atomic<uint64_t>& global_pos,
                        std::atomic<uint64_t>& global_games,
                        std::atomic<uint64_t>& next_report,
                        std::mutex& log_mutex,
                        std::chrono::steady_clock::time_point start_tp,
                        uint64_t base_positions) {
    const bool emit_bin = !cfg.strict_utttn;
    const bool emit_utttn = cfg.write_utttn || cfg.strict_utttn;

    std::ofstream bin_out;
    if (emit_bin) {
        std::string bin_fname = resolve_datagen_filename(cfg.output_path, tid, cfg.threads, ".bin", false, false);
        ensure_parent_dir(bin_fname);
        std::ios::openmode bin_mode = std::ios::binary | (cfg.resume_path.empty() ? std::ios::trunc : std::ios::app);
        bin_out.open(bin_fname, bin_mode);
        if (!bin_out.is_open()) {
            std::lock_guard<std::mutex> lk(log_mutex);
            std::cout << "info datagen error: failed to open output file '" << bin_fname << "'" << std::endl;
            return;
        }
    }

    std::ofstream utttn_out;
    if (emit_utttn) {
        std::string utttn_fname = resolve_datagen_filename(cfg.output_path, tid, cfg.threads, ".utttn", true, is_book_mode(cfg));
        ensure_parent_dir(utttn_fname);
        std::ios::openmode utttn_mode = cfg.resume_path.empty() ? std::ios::trunc : std::ios::app;
        utttn_out.open(utttn_fname, utttn_mode);
        if (!utttn_out.is_open()) {
            std::lock_guard<std::mutex> lk(log_mutex);
            std::cout << "info datagen error: failed to open output file '" << utttn_fname << "'" << std::endl;
            return;
        }
    }

    TranspositionTable local_tt;
    local_tt.resize(cfg.hash_mb, 1);
    std::atomic<bool> local_stop{false};
    auto searcher = std::make_unique<Searcher>(local_tt, local_stop);

    uint64_t seed_base = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(tid + 1) * 0xBF58476D1CE4E5B9ULL)
                       ^ static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    PRNG rng(seed_base);

    const GridInfo gi = make_grid_info(cfg.grid);

    uint64_t written_pos = 0;
    uint64_t written_games = 0;
    Position pos(cfg.grid);
    std::vector<RecordedPly> game_plies;
    game_plies.reserve(gi.total_cells);

    SearchLimits sl;
    sl.max_depth = 32;
    sl.max_nodes = cfg.nodes;
    sl.threads = 1;
    sl.print_info = false;

    while (written_pos < target_positions && written_games < target_games) {
        uint64_t game_seed = rng.next64();
        PRNG grng(game_seed);

        if (!book_positions.empty()) {
            const std::string& bu = book_positions[static_cast<size_t>(grng.bounded(static_cast<uint32_t>(book_positions.size())))];
            if (!pos.from_utttn(bu)) {
                pos.reset(cfg.grid);
            }
        } else {
            pos.reset(cfg.grid);
        }

        int open_plies = cfg.rand_plies_min;
        if (cfg.rand_plies_max > cfg.rand_plies_min) {
            open_plies += static_cast<int>(grng.bounded(static_cast<uint32_t>(cfg.rand_plies_max - cfg.rand_plies_min + 1)));
        }
        MoveList ml;
        for (int p = 0; p < open_plies && !pos.is_terminal(); ++p) {
            MoveGen::generate_legal(pos, ml);
            if (ml.empty()) break;
            Move rm = ml[static_cast<int>(grng.bounded(static_cast<uint32_t>(ml.size())))];
            pos.make_move(rm);
        }
        if (pos.is_terminal()) continue;

        local_tt.clear(1);
        searcher->reset_tables();
        game_plies.clear();

        while (!pos.is_terminal()) {
            SearchResult sr = searcher->search(pos, sl, 0);
            if (sr.best_move == MOVE_NONE || !pos.is_legal(sr.best_move)) break;

            RecordedPly rec{};
            rec.prefix.move = sr.best_move;
            rec.prefix.score_cb = static_cast<int16_t>(std::clamp<Score>(sr.score, -32000, 32000));
            rec.prefix.side = static_cast<uint8_t>(pos.side_to_move());
            rec.prefix.target = pos.target();
            rec.prefix.macro_x = pos.macro_mask_x();
            rec.prefix.macro_o = pos.macro_mask_o();
            rec.prefix.macro_draw = pos.macro_mask_draw();
            if (emit_bin) {
                for (int i = 0; i < gi.n2; ++i) {
                    rec.x_boards[i] = pos.board_x(i);
                    rec.o_boards[i] = pos.board_o(i);
                }
            }
            if (emit_utttn) {
                rec.utttn = pos.to_utttn();
            }
            game_plies.push_back(std::move(rec));

            pos.make_move(sr.best_move);
        }

        if (!pos.is_terminal() || game_plies.empty()) continue;

        uint8_t wdl = 1;
        const char* wdl_str = "0.5";
        if (pos.game_result() == RESULT_X_WIN) {
            wdl = 2;
            wdl_str = "1.0";
        } else if (pos.game_result() == RESULT_O_WIN) {
            wdl = 0;
            wdl_str = "0.0";
        }

        if (emit_bin) {
            DatagenGameHeader hdr{};
            hdr.magic[0] = 'Q';
            hdr.magic[1] = 'O';
            hdr.magic[2] = 'X';
            hdr.magic[3] = 'D';
            hdr.version = 1;
            hdr.grid_n = gi.n;
            hdr.wdl = wdl;
            hdr.num_plies = static_cast<uint32_t>(game_plies.size());
            hdr.seed = game_seed;

            bin_out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            for (const auto& rec : game_plies) {
                bin_out.write(reinterpret_cast<const char*>(&rec.prefix), sizeof(rec.prefix));
                bin_out.write(reinterpret_cast<const char*>(rec.x_boards), static_cast<std::streamsize>(gi.n2) * sizeof(uint32_t));
                bin_out.write(reinterpret_cast<const char*>(rec.o_boards), static_cast<std::streamsize>(gi.n2) * sizeof(uint32_t));
            }
            bin_out.flush();
        }

        if (emit_utttn) {
            for (const auto& rec : game_plies) {
                if (cfg.plain_utttn) {
                    utttn_out << rec.utttn << '\n';
                } else {
                    utttn_out << rec.utttn << " | " << rec.prefix.score_cb << " | " << wdl_str << '\n';
                }
            }
            utttn_out.flush();
        }

        written_pos += game_plies.size();
        written_games += 1;
        uint64_t cur_pos = global_pos.fetch_add(game_plies.size(), std::memory_order_relaxed) + game_plies.size();
        uint64_t cur_games = global_games.fetch_add(1, std::memory_order_relaxed) + 1;

        uint64_t rep = next_report.load(std::memory_order_relaxed);
        while (cur_pos >= rep) {
            if (next_report.compare_exchange_weak(rep, rep + 100ULL, std::memory_order_relaxed)) {
                int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start_tp).count();
                int64_t safe_ms = ms > 0 ? ms : 1;
                uint64_t gen_pos = (cur_pos > base_positions) ? (cur_pos - base_positions) : 0ULL;
                uint64_t pps = (gen_pos * 1000ULL) / static_cast<uint64_t>(safe_ms);
                std::lock_guard<std::mutex> lk(log_mutex);
                std::cout << "info datagen positions=" << cur_pos;
                if (cfg.has_positions || !cfg.has_games) {
                    std::cout << "/" << cfg.positions;
                }
                std::cout << " games=" << cur_games;
                if (cfg.has_games) {
                    std::cout << "/" << cfg.games;
                }
                std::cout << " pos/s=" << pps
                          << " elapsed=" << ms << "ms" << std::endl;
                break;
            }
        }
    }
    if (emit_bin) bin_out.flush();
    if (emit_utttn) utttn_out.flush();
}

void run_datagen(const std::vector<std::string>& tokens, GridSize current_grid) {
    DatagenConfig cfg;
    cfg.grid = current_grid;

    for (size_t i = 1; i < tokens.size(); ++i) {
        const std::string& f = tokens[i];
        int64_t val = 0;
        if (f == "--help" || f == "-h") {
            cfg.show_help = true;
        } else if (f == "--grid" && i + 1 < tokens.size()) {
            GridSize gs;
            if (!parse_grid_string(tokens[i + 1], gs)) {
                std::cout << "info datagen error: invalid grid '" << tokens[i + 1] << "' (expected 3x3, 4x4, or 5x5)" << std::endl;
                return;
            }
            cfg.grid = gs;
            ++i;
        } else if (f == "--threads" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.threads = std::clamp<int>(static_cast<int>(val), 1, MAX_THREADS);
            ++i;
        } else if (f == "--nodes" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.nodes = static_cast<uint64_t>(std::max<int64_t>(1, val));
            ++i;
        } else if (f == "--positions" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.positions = static_cast<uint64_t>(std::max<int64_t>(1, val));
            cfg.has_positions = true;
            ++i;
        } else if (f == "--games" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.games = static_cast<uint64_t>(std::max<int64_t>(1, val));
            cfg.has_games = true;
            ++i;
        } else if (f == "--hash" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.hash_mb = static_cast<size_t>(std::clamp<int64_t>(val, 1, static_cast<int64_t>(MAX_HASH_MIB)));
            ++i;
        } else if (f == "--output" && i + 1 < tokens.size()) {
            cfg.output_path = tokens[++i];
        } else if (f == "--book" && i + 1 < tokens.size()) {
            cfg.book_path = tokens[++i];
        } else if (f == "--filter-input" && i + 1 < tokens.size()) {
            cfg.filter_input_path = tokens[++i];
        } else if (f == "--resume" && i + 1 < tokens.size()) {
            cfg.resume_path = tokens[++i];
        } else if (f == "--utttn") {
            cfg.write_utttn = true;
        } else if (f == "--strict-utttn") {
            cfg.strict_utttn = true;
        } else if (f == "--plain-utttn") {
            cfg.plain_utttn = true;
        } else if (f == "--random-plies" && i + 1 < tokens.size()) {
            int lo = 0;
            int hi = 0;
            if (parse_plies_range(tokens[i + 1], lo, hi)) {
                cfg.rand_plies_min = lo;
                cfg.rand_plies_max = hi;
            }
            ++i;
        } else if (f == "--min-fullmove" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.min_fullmove = static_cast<int>(std::max<int64_t>(0, val));
            ++i;
        } else if (f == "--max-fullmove" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.max_fullmove = static_cast<int>(std::max<int64_t>(0, val));
            ++i;
        } else if (f == "--dedup") {
            cfg.dedup = true;
        } else if (f == "--verify-nodes" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.verify_nodes = static_cast<uint64_t>(std::max<int64_t>(0, val));
            ++i;
        } else if (f == "--max-score" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.max_score_cb = static_cast<int>(std::max<int64_t>(0, val));
            ++i;
        } else if (f == "--max-uncontested" && i + 1 < tokens.size() && parse_int64(tokens[i + 1], val)) {
            cfg.max_uncontested = static_cast<int>(std::max<int64_t>(0, val));
            ++i;
        } else if (f == "--merge") {
            cfg.merge_output = true;
        }
    }

    if (cfg.show_help) {
        print_datagen_help();
        return;
    }

    SleepInhibitor sleep_guard;

    if (!cfg.filter_input_path.empty()) {
        std::string resolved_in = resolve_input_path(cfg.filter_input_path, is_book_mode(cfg) ? "books" : "data");
        std::vector<std::string> files;
        files.push_back(resolved_in);
        run_final_utttn_check(cfg, files, 1);
        return;
    }

    std::vector<std::string> book_positions;
    if (!cfg.book_path.empty()) {
        if (!load_book_utttns(cfg.book_path, cfg.grid, book_positions)) {
            std::cout << "info datagen warning: failed to load book '" << cfg.book_path << "', using empty board" << std::endl;
        } else {
            std::cout << "info datagen loaded " << book_positions.size() << " book positions from '" << cfg.book_path << "'" << std::endl;
        }
    }

    const bool use_pos_limit = cfg.has_positions || !cfg.has_games;
    const bool use_game_limit = cfg.has_games;

    uint64_t existing_pos = 0;
    uint64_t existing_games = 0;
    std::vector<std::string> existing_bin_files;
    std::vector<std::string> existing_utttn_files;

    if (!cfg.resume_path.empty()) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path rdir(resolve_input_path(cfg.resume_path));
        fs::path abs_rdir = fs::weakly_canonical(rdir, ec);
        if (!ec && !abs_rdir.empty()) rdir = abs_rdir;
        else {
            ec.clear();
            abs_rdir = fs::absolute(rdir, ec);
            if (!ec && !abs_rdir.empty()) rdir = abs_rdir;
        }
        if (fs::is_regular_file(rdir, ec)) {
            if (cfg.output_path.empty()) {
                cfg.output_path = rdir.string();
            }
            rdir = rdir.parent_path();
        }
        if (cfg.output_path.empty()) {
            std::string dir_str = rdir.string();
            if (!dir_str.empty() && dir_str.back() != '/' && dir_str.back() != '\\') {
                dir_str.push_back('/');
            }
            cfg.output_path = dir_str;
        } else {
            fs::path op(cfg.output_path);
            if (!op.is_absolute() && (!op.has_parent_path() || op.parent_path().empty())) {
                cfg.output_path = (rdir / op).string();
            }
        }

        std::string target_stem;
        if (!cfg.output_path.empty()) {
            fs::path op(cfg.output_path);
            bool op_is_dir = fs::is_directory(op, ec) || cfg.output_path.back() == '/' || cfg.output_path.back() == '\\';
            if (!op_is_dir) {
                target_stem = op.stem().string();
            }
        }

        uint64_t bin_pos = 0;
        uint64_t bin_games = 0;
        uint64_t utttn_pos = 0;

        if (fs::exists(rdir, ec) && fs::is_directory(rdir, ec)) {
            std::vector<fs::path> entries;
            for (const auto& ent : fs::directory_iterator(rdir, ec)) {
                if (ent.is_regular_file(ec)) {
                    entries.push_back(ent.path());
                }
            }
            std::sort(entries.begin(), entries.end());

            for (const auto& ep : entries) {
                std::string ext = ep.extension().string();
                std::string stem = ep.stem().string();
                if (!matches_resume_stem(stem, target_stem)) continue;
                if (ext == ".bin") {
                    scan_and_repair_bin_file(ep, bin_pos, bin_games);
                    existing_bin_files.push_back(ep.string());
                } else if (ext == ".utttn") {
                    scan_and_repair_utttn_file(ep, utttn_pos);
                    existing_utttn_files.push_back(ep.string());
                }
            }
        }

        if (cfg.strict_utttn) {
            existing_pos = utttn_pos;
        } else if (!existing_bin_files.empty()) {
            existing_pos = bin_pos;
            existing_games = bin_games;
        } else {
            existing_pos = utttn_pos;
        }

        size_t found_files = cfg.strict_utttn ? existing_utttn_files.size()
                                              : (!existing_bin_files.empty() ? existing_bin_files.size() : existing_utttn_files.size());
        std::cout << "info datagen resume: found " << existing_pos << " positions (" << existing_games
                  << " games) across " << found_files << " file(s) in '" << rdir.string() << "'" << std::endl;
    }

    uint64_t rem_positions = use_pos_limit ? ((cfg.positions > existing_pos) ? (cfg.positions - existing_pos) : 0ULL) : 0ULL;
    uint64_t rem_games = use_game_limit ? ((cfg.games > existing_games) ? (cfg.games - existing_games) : 0ULL) : 0ULL;

    std::vector<std::string> worker_bin_files = existing_bin_files;
    std::vector<std::string> worker_utttn_files = existing_utttn_files;

    auto add_unique_path = [](std::vector<std::string>& vec, const std::string& p) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path norm_p = fs::weakly_canonical(fs::path(p), ec);
        std::string key_p = (!ec && !norm_p.empty()) ? norm_p.string() : p;
        for (const auto& ex : vec) {
            std::error_code ec2;
            fs::path norm_ex = fs::weakly_canonical(fs::path(ex), ec2);
            std::string key_ex = (!ec2 && !norm_ex.empty()) ? norm_ex.string() : ex;
            if (key_ex == key_p) return;
        }
        vec.push_back(p);
    };

    const bool target_already_met = !cfg.resume_path.empty() &&
        ((use_pos_limit && rem_positions == 0) || (use_game_limit && rem_games == 0));

    if (target_already_met) {
        std::cout << "info datagen resume: target already reached (" << existing_pos
                  << "/" << cfg.positions << " positions)" << std::endl;
    } else {
        std::cout << "info Starting datagen: threads=" << cfg.threads
                  << " nodes=" << cfg.nodes;
        if (use_pos_limit) {
            std::cout << " positions=" << cfg.positions;
            if (existing_pos > 0) std::cout << " remaining=" << rem_positions;
        }
        if (use_game_limit) {
            std::cout << " games=" << cfg.games;
            if (existing_games > 0) std::cout << " remaining_games=" << rem_games;
        }
        std::cout << " random_plies=" << cfg.rand_plies_min;
        if (cfg.rand_plies_max != cfg.rand_plies_min) std::cout << "-" << cfg.rand_plies_max;
        std::cout << " hash=" << cfg.hash_mb
                  << " grid=" << grid_to_string(cfg.grid);
        if (!cfg.strict_utttn) {
            std::cout << " output=" << resolve_datagen_filename(cfg.output_path, 0, cfg.threads, ".bin", false, false);
        }
        if (cfg.strict_utttn || cfg.write_utttn) {
            std::cout << " utttn=" << resolve_datagen_filename(cfg.output_path, 0, cfg.threads, ".utttn", true, is_book_mode(cfg));
        }
        std::cout << std::endl;

        auto t0 = std::chrono::steady_clock::now();
        std::atomic<uint64_t> total_pos{existing_pos};
        std::atomic<uint64_t> total_games{existing_games};
        std::atomic<uint64_t> next_report{existing_pos + 100ULL};
        std::mutex log_mutex;

        uint64_t pos_per_t = use_pos_limit ? (rem_positions / static_cast<uint64_t>(cfg.threads)) : 0ULL;
        uint64_t pos_rem = use_pos_limit ? (rem_positions % static_cast<uint64_t>(cfg.threads)) : 0ULL;
        uint64_t games_per_t = use_game_limit ? (rem_games / static_cast<uint64_t>(cfg.threads)) : 0ULL;
        uint64_t games_rem = use_game_limit ? (rem_games % static_cast<uint64_t>(cfg.threads)) : 0ULL;

        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(cfg.threads));

        for (int t = 0; t < cfg.threads; ++t) {
            uint64_t t_pos = use_pos_limit
                ? (pos_per_t + (static_cast<uint64_t>(t) < pos_rem ? 1ULL : 0ULL))
                : std::numeric_limits<uint64_t>::max();
            uint64_t t_games = use_game_limit
                ? (games_per_t + (static_cast<uint64_t>(t) < games_rem ? 1ULL : 0ULL))
                : std::numeric_limits<uint64_t>::max();
            if (t_pos == 0 || t_games == 0) continue;

            if (!cfg.strict_utttn) {
                add_unique_path(worker_bin_files, resolve_datagen_filename(cfg.output_path, t, cfg.threads, ".bin", false, false));
            }
            if (cfg.write_utttn || cfg.strict_utttn) {
                add_unique_path(worker_utttn_files, resolve_datagen_filename(cfg.output_path, t, cfg.threads, ".utttn", true, is_book_mode(cfg)));
            }

            workers.emplace_back([&, t, t_pos, t_games]() {
                run_datagen_worker(cfg, t, t_pos, t_games, book_positions, total_pos, total_games, next_report, log_mutex, t0, existing_pos);
            });
        }

        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }

        auto t1 = std::chrono::steady_clock::now();
        int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
        int64_t safe_ms = ms > 0 ? ms : 1;
        uint64_t pos_done = total_pos.load();
        uint64_t gen_pos = (pos_done > existing_pos) ? (pos_done - existing_pos) : 0ULL;
        uint64_t pps = (gen_pos * 1000ULL) / static_cast<uint64_t>(safe_ms);

        std::cout << "info Datagen complete: games=" << total_games.load()
                  << " positions=" << pos_done
                  << " time=" << ms << "ms"
                  << " pos/s=" << pps << std::endl;
    }

    if (cfg.merge_output && !cfg.strict_utttn && worker_bin_files.size() > 1) {
        merge_bin_outputs(cfg, worker_bin_files);
    }

    const bool need_final_check = (cfg.write_utttn || cfg.strict_utttn) &&
        (cfg.dedup || cfg.verify_nodes > 0 || cfg.min_fullmove > 0 || cfg.max_fullmove > 0 ||
         cfg.max_score_cb > 0 || cfg.max_uncontested > 0 || cfg.merge_output);

    if (need_final_check && !worker_utttn_files.empty()) {
        run_final_utttn_check(cfg, worker_utttn_files, static_cast<int>(worker_utttn_files.size()));
    }
}

class Session {
public:
    Session() : tt(), pool(tt), pos(GRID_3X3) {}

    bool handle_line(const std::string& line) {
        std::istringstream iss(line);
        std::vector<std::string> tokens;
        std::string tok;
        while (iss >> tok) tokens.push_back(tok);
        if (tokens.empty()) return true;

        const std::string& cmd = tokens[0];

        if (cmd == "hello" || cmd == "hi") {
            std::cout << "hello myname " << ENGINE_NAME << " " << ENGINE_VERSION
                      << " author " << ENGINE_AUTHOR << std::endl;
        } else if (cmd == "about") {
            std::cout << "about " << ENGINE_NAME << " " << ENGINE_VERSION << "\n"
                      << "about author " << ENGINE_AUTHOR << "\n"
                      << "about desc Ultimate Tic Tac Toe engine using Centiboard evaluation and alpha-beta search\n"
                      << "about end" << std::endl;
        } else if (cmd == "listopt") {
            std::cout << "GridSupport type list \"3x3\", \"4x4\", \"5x5\" def \"3x3\"\n"
                      << "Threads type int def 1 min 1 max " << MAX_THREADS << "\n"
                      << "Hash type int def 16 min 1 max " << MAX_HASH_MIB << "\n"
                      << "Move Overhead type int def 20 min 0 max 5000\n"
                      << "MultiPV type int def 1 min 1 max 64\n"
                      << "EndgameTBPath type path def <empty>\n"
                      << "EvalFile type path def " << NN3U::DEFAULT_EVAL_FILE << "\n"
                      << "listoptend" << std::endl;
        } else if (cmd == "getopt") {
            handle_getopt(tokens);
        } else if (cmd == "conf") {
            handle_conf(tokens);
        } else if (cmd == "newgame") {
            pool.halt();
            pool.wait();
            tt.clear(opts.threads);
            pool.clear_tables();
            pos.reset(opts.grid_support);
        } else if (cmd == "startplay") {
            handle_startplay(tokens);
        } else if (cmd == "srch") {
            handle_srch(tokens);
        } else if (cmd == "halt" || cmd == "stop") {
            pool.halt();
            pool.wait();
        } else if (cmd == "undo") {
            pool.halt();
            pool.wait();
            if (!pos.can_undo()) {
                std::cout << "undo bad nothing_to_undo" << std::endl;
            } else {
                pos.unmake_move();
                std::string label = pos.can_undo() ? move_to_string(pos.last_move()) : "startpos";
                std::cout << "Undo successful to " << label
                          << " (" << pos.to_utttn() << ")" << std::endl;
            }
        } else if (cmd == "draw") {
            if (pos.is_terminal()) {
                std::cout << "draw bad game_over" << std::endl;
            } else if (pos.fullmove_number() <= 4) {
                std::cout << "Draw offer rejected" << std::endl;
            } else {
                Score sc = Eval::evaluate(pos, 128);
                if (sc <= 0) {
                    std::cout << "Draw offer accepted" << std::endl;
                } else {
                    std::cout << "Draw offer rejected" << std::endl;
                }
            }
        } else if (cmd == "resign") {
            pool.halt();
            pool.wait();
            if (pos.is_terminal()) {
                std::cout << "resign bad game_over" << std::endl;
            } else {
                char winner = (pos.side_to_move() == PLAYER_X) ? 'O' : 'X';
                std::cout << "Opponent resigned, player " << winner << " won" << std::endl;
            }
        } else if (cmd == "show") {
            std::cout << pos.to_string() << std::flush;
        } else if (cmd == "eval") {
            std::cout << Eval::trace(pos, 1024) << std::flush;
        } else if (cmd == "export_net") {
            pool.halt();
            pool.wait();
            if (tokens.size() < 2) {
                std::cout << "info Usage: export_net <network>" << std::endl;
            } else {
                std::string err;
                if (NN3U::download_and_load(tokens[1], err)) {
                    opts.eval_file = NN3U::loaded_filename();
                    std::cout << "info NN3U network " << opts.eval_file << " loaded." << std::endl;
                    std::cout << "info NN3U Evaluation using " << NN3U::info_string() << std::endl;
                } else {
                    std::cout << "info Error: " << err << std::endl;
                }
            }
        } else if (cmd == "bench") {
            pool.halt();
            pool.wait();
            int depth = 6;
            int64_t parsed = 0;
            if (tokens.size() >= 2 && parse_int64(tokens[1], parsed) && parsed >= 1) {
                depth = static_cast<int>(parsed);
            }
            Benchmark::run(pool, tt, depth);
        } else if (cmd == "datagen") {
            pool.halt();
            pool.wait();
            run_datagen(tokens, opts.grid_support);
        } else if (cmd == "bye" || cmd == "quit" || cmd == "exit") {
            pool.halt();
            pool.wait();
            return false;
        }

        return true;
    }

private:
    EngineOptions opts;
    TranspositionTable tt;
    ThreadPool pool;
    Position pos;

    void handle_getopt(const std::vector<std::string>& tokens) {
        if (tokens.size() < 2) {
            std::cout << "getopt bad unknown_option" << std::endl;
            return;
        }
        std::string name = tokens[1];
        for (size_t i = 2; i < tokens.size(); ++i) name += " " + tokens[i];

        if (name == "GridSupport") {
            std::cout << "GridSupport val \"" << grid_to_string(opts.grid_support) << "\"" << std::endl;
        } else if (name == "Threads") {
            std::cout << "Threads val " << opts.threads << std::endl;
        } else if (name == "Hash") {
            std::cout << "Hash val " << opts.hash_mb << std::endl;
        } else if (name == "Move Overhead") {
            std::cout << "Move Overhead val " << opts.move_overhead << std::endl;
        } else if (name == "MultiPV") {
            std::cout << "MultiPV val " << opts.multipv << std::endl;
        } else if (name == "EndgameTBPath") {
            std::cout << "EndgameTBPath val " << (opts.endgame_tb_path.empty() ? "<empty>" : opts.endgame_tb_path) << std::endl;
        } else if (name == "EvalFile") {
            std::string shown = NN3U::is_loaded() ? NN3U::loaded_filename() : opts.eval_file;
            std::cout << "EvalFile val " << (shown.empty() ? "<empty>" : shown) << std::endl;
        } else {
            std::cout << "getopt bad unknown_option" << std::endl;
        }
    }

    void handle_conf(const std::vector<std::string>& tokens) {
        size_t kw_pos = tokens.size();
        for (size_t i = 1; i < tokens.size(); ++i) {
            if (tokens[i] == "val" || tokens[i] == "sel") {
                kw_pos = i;
                break;
            }
        }
        if (kw_pos == tokens.size() || kw_pos <= 1 || kw_pos + 1 >= tokens.size()) {
            std::cout << "conf bad bad_value" << std::endl;
            return;
        }

        const std::string& kw = tokens[kw_pos];
        std::string name = tokens[1];
        for (size_t i = 2; i < kw_pos; ++i) name += " " + tokens[i];

        std::string value = tokens[kw_pos + 1];
        for (size_t i = kw_pos + 2; i < tokens.size(); ++i) value += " " + tokens[i];

        if (name == "GridSupport") {
            if (kw != "sel") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            GridSize gs;
            if (!parse_grid_string(value, gs)) {
                std::cout << "conf bad out_of_range" << std::endl;
                return;
            }
            pool.halt();
            pool.wait();
            opts.grid_support = gs;
            pos.reset(gs);
            std::cout << "confok Selected " << grid_to_string(gs) << " Grid." << std::endl;
        } else if (name == "Threads") {
            if (kw != "val") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            int64_t v = 0;
            if (!parse_int64(value, v)) {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            if (v < 1 || v > MAX_THREADS) {
                std::cout << "conf bad out_of_range" << std::endl;
                return;
            }
            opts.threads = static_cast<int>(v);
            pool.set_thread_count(opts.threads);
            std::cout << "confok set Threads to " << opts.threads << "." << std::endl;
        } else if (name == "Hash") {
            if (kw != "val") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            int64_t v = 0;
            if (!parse_int64(value, v)) {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            if (v < 1 || static_cast<uint64_t>(v) > MAX_HASH_MIB) {
                std::cout << "conf bad out_of_range" << std::endl;
                return;
            }
            pool.halt();
            pool.wait();
            opts.hash_mb = static_cast<size_t>(v);
            tt.resize(opts.hash_mb, opts.threads);
            std::cout << "confok set Hash to " << opts.hash_mb << "." << std::endl;
        } else if (name == "Move Overhead") {
            if (kw != "val") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            int64_t v = 0;
            if (!parse_int64(value, v)) {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            if (v < 0 || v > 5000) {
                std::cout << "conf bad out_of_range" << std::endl;
                return;
            }
            opts.move_overhead = static_cast<int>(v);
            std::cout << "confok set Move Overhead to " << opts.move_overhead << "." << std::endl;
        } else if (name == "MultiPV") {
            if (kw != "val") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            int64_t v = 0;
            if (!parse_int64(value, v)) {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            if (v < 1 || v > 64) {
                std::cout << "conf bad out_of_range" << std::endl;
                return;
            }
            opts.multipv = static_cast<int>(v);
            std::cout << "confok set MultiPV to " << opts.multipv << "." << std::endl;
        } else if (name == "EndgameTBPath") {
            if (kw != "val") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            opts.endgame_tb_path = (value == "<empty>") ? "" : value;
            std::cout << "confok set EndgameTBPath to " << value << "." << std::endl;
        } else if (name == "EvalFile") {
            if (kw != "val") {
                std::cout << "conf bad bad_value" << std::endl;
                return;
            }
            pool.halt();
            pool.wait();
            std::string cleaned = value;
            if (cleaned.size() >= 2 && cleaned.front() == '"' && cleaned.back() == '"') {
                cleaned = cleaned.substr(1, cleaned.size() - 2);
            }
            if (cleaned.empty() || cleaned == "<empty>" || cleaned == "none") {
                NN3U::unload();
                opts.eval_file.clear();
                std::cout << "confok set EvalFile to <empty>." << std::endl;
            } else if (NN3U::load(cleaned)) {
                opts.eval_file = NN3U::loaded_filename();
                std::cout << "confok set EvalFile to " << opts.eval_file << "." << std::endl;
            } else {
                std::cout << "conf bad bad_value" << std::endl;
            }
        } else {
            std::cout << "conf bad unknown_option" << std::endl;
        }
    }

    void handle_startplay(const std::vector<std::string>& tokens) {
        pool.halt();
        pool.wait();

        if (tokens.size() == 1) {
            pos.reset(opts.grid_support);
            return;
        }

        Position next_pos(opts.grid_support);
        size_t idx = 1;

        if (tokens[idx] == "utttn") {
            if (idx + 4 >= tokens.size()) {
                std::cout << "startplay bad illegal_utttn" << std::endl;
                return;
            }
            std::string u = tokens[idx + 1] + " " + tokens[idx + 2] + " " + tokens[idx + 3] + " " + tokens[idx + 4];
            if (!next_pos.from_utttn(u)) {
                std::cout << "startplay bad illegal_utttn" << std::endl;
                return;
            }
            idx += 5;
        } else if (tokens[idx] == "place") {
            next_pos.reset(opts.grid_support);
        } else if (tokens[idx] == "startpos") {
            next_pos.reset(opts.grid_support);
            ++idx;
        } else {
            std::cout << "startplay bad illegal_move" << std::endl;
            return;
        }

        if (idx < tokens.size()) {
            if (tokens[idx] != "place") {
                std::cout << "startplay bad illegal_move" << std::endl;
                return;
            }
            ++idx;
            if (idx >= tokens.size()) {
                std::cout << "startplay bad illegal_move" << std::endl;
                return;
            }
            for (; idx < tokens.size(); ++idx) {
                Move m = string_to_move(tokens[idx], next_pos.grid_info().total_cells);
                if (m == MOVE_NONE || !next_pos.is_legal(m)) {
                    std::cout << "startplay bad illegal_move" << std::endl;
                    return;
                }
                next_pos.make_move(m);
            }
        }

        pos = next_pos;
        opts.grid_support = pos.grid_size();
    }

    void handle_srch(const std::vector<std::string>& tokens) {
        pool.halt();
        pool.wait();

        SearchLimits limits;
        limits.multipv = opts.multipv;
        limits.threads = opts.threads;
        limits.print_info = true;

        TimeParams tp;
        tp.move_overhead_ms = opts.move_overhead;

        int perft_depth = -1;
        bool has_depth = false;
        bool has_nodes = false;

        for (size_t i = 1; i < tokens.size(); ++i) {
            const std::string& k = tokens[i];
            int64_t val = 0;
            if (k == "xtime") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val < 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                tp.xtime_ms = val;
                ++i;
            } else if (k == "otime") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val < 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                tp.otime_ms = val;
                ++i;
            } else if (k == "xinc") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val < 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                tp.xinc_ms = val;
                ++i;
            } else if (k == "oinc") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val < 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                tp.oinc_ms = val;
                ++i;
            } else if (k == "mtg") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val < 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                tp.mtg = static_cast<int>(val);
                ++i;
            } else if (k == "movetime") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val <= 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                tp.movetime_ms = val;
                ++i;
            } else if (k == "depth") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val <= 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                limits.max_depth = static_cast<int>(std::clamp<int64_t>(val, 1, MAX_PLY - 2));
                has_depth = true;
                ++i;
            } else if (k == "nodes") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val <= 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                limits.max_nodes = static_cast<uint64_t>(val);
                has_nodes = true;
                ++i;
            } else if (k == "win") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val <= 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                limits.win_moves = static_cast<int>(val);
                ++i;
            } else if (k == "infinite") {
                tp.infinite = true;
                limits.infinite = true;
            } else if (k == "perft") {
                if (i + 1 >= tokens.size() || !parse_int64(tokens[i + 1], val) || val < 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                perft_depth = static_cast<int>(val);
                ++i;
            } else if (k == "moves") {
                if (i + 1 >= tokens.size()) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
                int added = 0;
                while (i + 1 < tokens.size()) {
                    int64_t mv_num = 0;
                    if (!parse_int64(tokens[i + 1], mv_num)) break;
                    Move m = string_to_move(tokens[i + 1], pos.grid_info().total_cells);
                    if (m == MOVE_NONE || !pos.is_legal(m)) {
                        std::cout << "srch bad bad_limit" << std::endl;
                        return;
                    }
                    limits.search_moves.push_back(m);
                    ++added;
                    ++i;
                }
                if (added == 0) {
                    std::cout << "srch bad bad_limit" << std::endl;
                    return;
                }
            } else {
                std::cout << "srch bad bad_limit" << std::endl;
                return;
            }
        }

        if (perft_depth >= 0) {
            auto t0 = std::chrono::steady_clock::now();
            Position pcopy = pos;
            uint64_t total = 0;
            if (perft_depth == 0) {
                total = 1;
            } else {
                MoveList ml;
                MoveGen::generate_legal(pcopy, ml);
                for (int i = 0; i < ml.size(); ++i) {
                    pcopy.make_move(ml[i]);
                    uint64_t sub = MoveGen::perft(pcopy, perft_depth - 1);
                    pcopy.unmake_move();
                    std::cout << move_to_string(ml[i]) << ": " << sub << "\n";
                    total += sub;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
            std::cout << "\nNodes searched: " << total << " (" << ms << " ms)" << std::endl;
            return;
        }

        TimeManager::compute_limits(pos, tp, limits);
        if (limits.infinite && !has_depth) {
            limits.max_depth = 81;
        } else if (!has_depth && !has_nodes && !limits.infinite && limits.hard_time_ms == 0 && limits.win_moves == 0) {
            limits.max_depth = 8;
        }

        pool.start_search(pos, limits, [](const SearchResult& res) {
            std::cout << "best " << move_to_string(res.best_move);
            if (res.best_move != MOVE_NONE && res.ponder_move != MOVE_NONE) {
                std::cout << " pred " << move_to_string(res.ponder_move);
            }
            std::cout << std::endl;
        });
    }
};

}

void init() {
    Bitboards::init();
    Search::init();
    Eval::init();
}

void run_loop() {
    Session session;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!session.handle_line(line)) break;
    }
}

int run(int argc, char* argv[]) {
    if (argc > 1) {
        Session session;
        std::string cmd_line = argv[1];
        for (int i = 2; i < argc; ++i) {
            cmd_line += " ";
            cmd_line += argv[i];
        }
        session.handle_line(cmd_line);
        return 0;
    }
    run_loop();
    return 0;
}

}