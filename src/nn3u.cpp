#include "nn3u.h"

#include "bitboard.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <cstdlib>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <limits.h>
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <limits.h>
#include <unistd.h>
#endif

namespace QuantumOX::NN3U {

namespace {

constexpr size_t HEADER_SIZE = 128;
constexpr size_t SIMD_ALIGN = 64;
constexpr uint32_t FLAG_SCRELU = 1u << 0;
constexpr uint32_t FLAG_PAIRWISE_FT = 1u << 1;
constexpr uint32_t FLAG_RESIDUAL_L2_L3 = 1u << 2;

constexpr int NUM_GRIDS = 3;
constexpr int TOTAL_GRID_CELLS = 962;
constexpr int TOTAL_GRID_MINIBOARDS = 50;

constexpr int CELL_OFFSET = 0;
constexpr int CELL_PERSPECTIVE_DIM = 2 * TOTAL_GRID_CELLS + 2 * TOTAL_GRID_MINIBOARDS;
constexpr int TARGET_LOCAL_OFFSET = CELL_OFFSET + 2 * TOTAL_GRID_CELLS;

constexpr int MACRO_OFFSET = CELL_PERSPECTIVE_DIM;
constexpr int MACRO_BOARD_DIM = 4 * TOTAL_GRID_MINIBOARDS + NUM_GRIDS + NUM_GRIDS + 2 * 9 * NUM_GRIDS;

constexpr int THREAT_OFFSET = MACRO_OFFSET + MACRO_BOARD_DIM;
constexpr int LINE_THREATS_DIM = 4 * TOTAL_GRID_MINIBOARDS + 2 * TOTAL_GRID_MINIBOARDS + 4 * NUM_GRIDS + 16 * NUM_GRIDS + 2 * NUM_GRIDS + 2 * NUM_GRIDS;
constexpr int EXPECTED_PRIMARY_DIM = THREAT_OFFSET + LINE_THREATS_DIM;

constexpr int GRID_CELL_OFFSETS[3] = {0, 81, 337};
constexpr int GRID_MB_OFFSETS[3] = {0, 9, 25};

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
        total_bytes = 0;
        buf_len = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes += len;
        size_t i = 0;
        if (buf_len > 0) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            buf_len = len - i;
            std::memcpy(buf, data + i, buf_len);
        }
    }

    std::string final_hex() {
        uint64_t total_bits = total_bytes * 8ULL;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[7 - i] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        update(len_be, 8);

        static constexpr char HEX[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            uint32_t v = h[i];
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + (7 - j))] = HEX[v & 0xFu];
                v >>= 4;
            }
        }
        return out;
    }

private:
    uint32_t h[8]{};
    uint64_t total_bytes = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;

            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }
};

template <typename T>
struct AlignedBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    AlignedBuffer() = default;
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    bool allocate(size_t n) {
        release();
        if (n == 0) return true;
        size_t bytes = n * sizeof(T);
        size_t padded = (bytes + SIMD_ALIGN - 1) & ~(SIMD_ALIGN - 1);
#if defined(_WIN32)
        ptr = static_cast<T*>(_aligned_malloc(padded, SIMD_ALIGN));
#else
        void* p = nullptr;
        if (posix_memalign(&p, SIMD_ALIGN, padded) == 0) {
            ptr = static_cast<T*>(p);
        }
#endif
        if (!ptr) return false;
        std::memset(ptr, 0, padded);
        count = n;
        return true;
    }

    void release() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            free(ptr);
#endif
            ptr = nullptr;
        }
        count = 0;
    }
};

struct Network {
    NetworkInfo info;
    bool screlu = true;
    bool use_pairwise = false;
    bool residual_l2_l3 = false;
    int ft_concat = 0;
    int ft_stride = 0;
    int l1_in_stride = 0;
    int l2_in_stride = 0;
    int l3_in_stride = 0;

    AlignedBuffer<int16_t> ft_weight;
    AlignedBuffer<int16_t> ft_bias;
    AlignedBuffer<int16_t> l1_weight;
    AlignedBuffer<int32_t> l1_bias;
    AlignedBuffer<int16_t> l2_weight;
    AlignedBuffer<int32_t> l2_bias;
    AlignedBuffer<int16_t> l3_weight;
    AlignedBuffer<int32_t> l3_bias;
    AlignedBuffer<int16_t> out_weight;
    AlignedBuffer<int32_t> out_bias;
};

#if defined(NN3U_EMBED_FILE)
#if defined(__APPLE__)
#define NN3U_SYM(x) "_" #x
#define NN3U_SEC ".const_data"
#elif defined(_WIN32) && !defined(_WIN64)
#define NN3U_SYM(x) "_" #x
#define NN3U_SEC ".section .rdata,\"dr\""
#elif defined(_WIN32)
#define NN3U_SYM(x) #x
#define NN3U_SEC ".section .rdata,\"dr\""
#else
#define NN3U_SYM(x) #x
#define NN3U_SEC ".section .rodata"
#endif
extern "C" {
extern const uint8_t g_embedded_nn3u_start[];
extern const uint8_t g_embedded_nn3u_end[];
}
__asm__(
    NN3U_SEC "\n"
    ".balign 64\n"
    ".globl " NN3U_SYM(g_embedded_nn3u_start) "\n"
    NN3U_SYM(g_embedded_nn3u_start) ":\n"
    ".incbin \"" NN3U_EMBED_FILE "\"\n"
    ".globl " NN3U_SYM(g_embedded_nn3u_end) "\n"
    NN3U_SYM(g_embedded_nn3u_end) ":\n"
    ".byte 0\n"
    ".text\n"
);
#endif

struct EvalCacheEntry {
    uint64_t key = 0;
    uint32_t gen = 0;
    Score score = SCORE_ZERO;
};

constexpr size_t EVAL_CACHE_SIZE = 65536;
constexpr size_t EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1;
thread_local std::array<EvalCacheEntry, EVAL_CACHE_SIZE> tl_eval_cache{};

std::mutex g_net_mutex;
std::shared_ptr<const Network> g_net;
std::atomic<const Network*> g_net_ptr{nullptr};
std::atomic<uint32_t> g_net_gen{1};

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline size_t align_up(size_t offset, size_t alignment) {
    size_t rem = offset % alignment;
    return rem == 0 ? offset : offset + (alignment - rem);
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

std::filesystem::path resolve_network_path(const std::string& raw) {
    namespace fs = std::filesystem;
    std::string cleaned = raw;
    if (cleaned.size() >= 2 && cleaned.front() == '"' && cleaned.back() == '"') {
        cleaned = cleaned.substr(1, cleaned.size() - 2);
    }
    fs::path p(cleaned);
    if (p.is_absolute()) return p;
    std::error_code ec;
    if (fs::exists(p, ec)) return p;
    fs::path exe_rel = get_executable_dir() / p;
    if (fs::exists(exe_rel, ec)) return exe_rel;
    return p;
}

std::string strip_nulls(const uint8_t* p, size_t n) {
    size_t len = 0;
    while (len < n && p[len] != 0) ++len;
    return std::string(reinterpret_cast<const char*>(p), len);
}

void extract_both_perspectives_3x3(const Position& pos,
                                   int stm_persp,
                                   int32_t* stm_out,
                                   int& stm_cnt,
                                   int32_t* nstm_out,
                                   int& nstm_cnt) {
    const uint32_t* own_boards = (stm_persp == 0) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (stm_persp == 0) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (stm_persp == 0) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t opp_macro = (stm_persp == 0) ? pos.macro_mask_o() : pos.macro_mask_x();
    const uint32_t draw_macro = pos.macro_mask_draw();
    const uint32_t closed_macro = own_macro | opp_macro | draw_macro;

    int cs = 0;
    int cn = 0;

    constexpr int base_cell = CELL_OFFSET;
    constexpr int opp_base_cell = base_cell + TOTAL_GRID_CELLS;

    for (int mb = 0; mb < 9; ++mb) {
        const int mb_cell_base = mb * 9;
        uint32_t mo = own_boards[mb];
        while (mo) {
            int lc = std::countr_zero(mo);
            stm_out[cs++] = base_cell + mb_cell_base + lc;
            nstm_out[cn++] = opp_base_cell + mb_cell_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[mb];
        while (mp) {
            int lc = std::countr_zero(mp);
            stm_out[cs++] = opp_base_cell + mb_cell_base + lc;
            nstm_out[cn++] = base_cell + mb_cell_base + lc;
            mp &= mp - 1u;
        }
    }

    const uint8_t target = pos.target();
    if (target < 9u) {
        const int t = static_cast<int>(target);
        constexpr int t_own_base = TARGET_LOCAL_OFFSET;
        constexpr int t_opp_base = t_own_base + TOTAL_GRID_MINIBOARDS;
        uint32_t mo = own_boards[t];
        while (mo) {
            int lc = std::countr_zero(mo);
            stm_out[cs++] = t_own_base + lc;
            nstm_out[cn++] = t_opp_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[t];
        while (mp) {
            int lc = std::countr_zero(mp);
            stm_out[cs++] = t_opp_base + lc;
            nstm_out[cn++] = t_own_base + lc;
            mp &= mp - 1u;
        }
    }

    constexpr int own_won_base = MACRO_OFFSET;
    constexpr int opp_won_base = own_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int draw_base = opp_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int target_base = draw_base + TOTAL_GRID_MINIBOARDS;
    constexpr int free_move_base = target_base + TOTAL_GRID_MINIBOARDS;
    constexpr int grid_id_base = free_move_base + NUM_GRIDS;
    constexpr int own_count_base = grid_id_base + NUM_GRIDS;
    constexpr int opp_count_base = own_count_base + 9 * NUM_GRIDS;

    uint32_t m = own_macro;
    while (m) {
        int idx = std::countr_zero(m);
        stm_out[cs++] = own_won_base + idx;
        nstm_out[cn++] = opp_won_base + idx;
        m &= m - 1u;
    }
    m = opp_macro;
    while (m) {
        int idx = std::countr_zero(m);
        stm_out[cs++] = opp_won_base + idx;
        nstm_out[cn++] = own_won_base + idx;
        m &= m - 1u;
    }
    m = draw_macro;
    while (m) {
        int idx = std::countr_zero(m);
        stm_out[cs++] = draw_base + idx;
        nstm_out[cn++] = draw_base + idx;
        m &= m - 1u;
    }

    int tgt_feat = (target < 9u) ? (target_base + static_cast<int>(target)) : free_move_base;
    stm_out[cs++] = tgt_feat;
    nstm_out[cn++] = tgt_feat;
    stm_out[cs++] = grid_id_base;
    nstm_out[cn++] = grid_id_base;

    const int own_won_total = std::popcount(own_macro);
    const int opp_won_total = std::popcount(opp_macro);
    stm_out[cs++] = own_count_base + std::min(own_won_total, 8);
    stm_out[cs++] = opp_count_base + std::min(opp_won_total, 8);
    nstm_out[cn++] = own_count_base + std::min(opp_won_total, 8);
    nstm_out[cn++] = opp_count_base + std::min(own_won_total, 8);

    constexpr int local_own_t1_base = THREAT_OFFSET;
    constexpr int local_own_fork_base = local_own_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_t1_base = local_own_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_fork_base = local_opp_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_own_dom_base = local_opp_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_dom_base = local_own_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_threat_base = local_opp_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_live_base = macro_threat_base + 4 * NUM_GRIDS;
    constexpr int macro_imminent_base = macro_live_base + 16 * NUM_GRIDS;
    constexpr int uncontested_base = macro_imminent_base + 2 * NUM_GRIDS;

    uint32_t local_own_threat_mask = 0;
    uint32_t local_opp_threat_mask = 0;

    for (int mb = 0; mb < 9; ++mb) {
        if ((closed_macro >> mb) & 1u) continue;
        const uint32_t bx = own_boards[mb];
        const uint32_t bo = opp_boards[mb];
        if ((bx | bo) == 0u) continue;
        int own_t = 0;
        int opp_t = 0;
        int own_live = 0;
        int opp_live = 0;
        for (int li = 0; li < 8; ++li) {
            const uint32_t lm = Bitboards::WIN_MASKS_3[li];
            const uint32_t lx = bx & lm;
            const uint32_t lo = bo & lm;
            if (lo == 0u) {
                if (lx != 0u) {
                    ++own_live;
                    if (std::popcount(lx) == 2) ++own_t;
                }
            } else if (lx == 0u) {
                ++opp_live;
                if (std::popcount(lo) == 2) ++opp_t;
            }
        }
        if (own_t >= 1) {
            stm_out[cs++] = local_own_t1_base + mb;
            nstm_out[cn++] = local_opp_t1_base + mb;
            local_own_threat_mask |= 1u << mb;
            if (own_t >= 2) {
                stm_out[cs++] = local_own_fork_base + mb;
                nstm_out[cn++] = local_opp_fork_base + mb;
            }
        }
        if (opp_t >= 1) {
            stm_out[cs++] = local_opp_t1_base + mb;
            nstm_out[cn++] = local_own_t1_base + mb;
            local_opp_threat_mask |= 1u << mb;
            if (opp_t >= 2) {
                stm_out[cs++] = local_opp_fork_base + mb;
                nstm_out[cn++] = local_own_fork_base + mb;
            }
        }
        if (own_live > opp_live) {
            stm_out[cs++] = local_own_dom_base + mb;
            nstm_out[cn++] = local_opp_dom_base + mb;
        } else if (opp_live > own_live) {
            stm_out[cs++] = local_opp_dom_base + mb;
            nstm_out[cn++] = local_own_dom_base + mb;
        }
    }

    int macro_own_t = 0;
    int macro_opp_t = 0;
    int macro_own_live = 0;
    int macro_opp_live = 0;
    bool own_imminent = false;
    bool opp_imminent = false;
    const uint32_t dead_for_own = opp_macro | draw_macro;
    const uint32_t dead_for_opp = own_macro | draw_macro;

    for (int li = 0; li < 8; ++li) {
        const uint32_t lm = Bitboards::WIN_MASKS_3[li];
        if ((dead_for_own & lm) == 0u) {
            const uint32_t lx = own_macro & lm;
            if (lx != 0u) {
                ++macro_own_live;
                if (std::popcount(lx) == 2) {
                    ++macro_own_t;
                    if (((lm & ~own_macro) & local_own_threat_mask) != 0u) own_imminent = true;
                }
            }
        }
        if ((dead_for_opp & lm) == 0u) {
            const uint32_t lo = opp_macro & lm;
            if (lo != 0u) {
                ++macro_opp_live;
                if (std::popcount(lo) == 2) {
                    ++macro_opp_t;
                    if (((lm & ~opp_macro) & local_opp_threat_mask) != 0u) opp_imminent = true;
                }
            }
        }
    }

    if (macro_own_t >= 1) {
        stm_out[cs++] = macro_threat_base + 0;
        nstm_out[cn++] = macro_threat_base + 2;
        if (macro_own_t >= 2) {
            stm_out[cs++] = macro_threat_base + 1;
            nstm_out[cn++] = macro_threat_base + 3;
        }
    }
    if (macro_opp_t >= 1) {
        stm_out[cs++] = macro_threat_base + 2;
        nstm_out[cn++] = macro_threat_base + 0;
        if (macro_opp_t >= 2) {
            stm_out[cs++] = macro_threat_base + 3;
            nstm_out[cn++] = macro_threat_base + 1;
        }
    }

    int ml_own = std::min(macro_own_live, 7);
    int ml_opp = std::min(macro_opp_live, 7);
    stm_out[cs++] = macro_live_base + ml_own;
    stm_out[cs++] = macro_live_base + 8 + ml_opp;
    nstm_out[cn++] = macro_live_base + ml_opp;
    nstm_out[cn++] = macro_live_base + 8 + ml_own;

    if (own_imminent) {
        stm_out[cs++] = macro_imminent_base + 0;
        nstm_out[cn++] = macro_imminent_base + 1;
    }
    if (opp_imminent) {
        stm_out[cs++] = macro_imminent_base + 1;
        nstm_out[cn++] = macro_imminent_base + 0;
    }

    if (own_won_total >= 2 && opp_won_total == 0) {
        stm_out[cs++] = uncontested_base + 0;
        nstm_out[cn++] = uncontested_base + 1;
    } else if (opp_won_total >= 2 && own_won_total == 0) {
        stm_out[cs++] = uncontested_base + 1;
        nstm_out[cn++] = uncontested_base + 0;
    }

    stm_cnt = cs;
    nstm_cnt = cn;
}

int extract_perspective_features(const Position& pos, int perspective, int32_t* out) {
    const GridSize gs = pos.grid_size();
    const int gid = (gs == GRID_3X3) ? 0 : ((gs == GRID_4X4) ? 1 : 2);
    const int n = static_cast<int>(gs);
    const int n2 = n * n;
    const int mb_off = GRID_MB_OFFSETS[gid];

    const uint32_t* own_boards = (perspective == 0) ? pos.x_data() : pos.o_data();
    const uint32_t* opp_boards = (perspective == 0) ? pos.o_data() : pos.x_data();
    const uint32_t own_macro = (perspective == 0) ? pos.macro_mask_x() : pos.macro_mask_o();
    const uint32_t opp_macro = (perspective == 0) ? pos.macro_mask_o() : pos.macro_mask_x();
    const uint32_t draw_macro = pos.macro_mask_draw();
    const uint32_t closed_macro = own_macro | opp_macro | draw_macro;

    int count = 0;

    const int base_cell = CELL_OFFSET + GRID_CELL_OFFSETS[gid];
    const int opp_base_cell = base_cell + TOTAL_GRID_CELLS;

    for (int mb = 0; mb < n2; ++mb) {
        const int mb_cell_base = mb * n2;
        uint32_t mo = own_boards[mb];
        while (mo) {
            int lc = std::countr_zero(mo);
            out[count++] = base_cell + mb_cell_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[mb];
        while (mp) {
            int lc = std::countr_zero(mp);
            out[count++] = opp_base_cell + mb_cell_base + lc;
            mp &= mp - 1u;
        }
    }

    const uint8_t target = pos.target();
    if (target < static_cast<uint8_t>(n2)) {
        const int t = static_cast<int>(target);
        const int t_own_base = TARGET_LOCAL_OFFSET + mb_off;
        const int t_opp_base = t_own_base + TOTAL_GRID_MINIBOARDS;
        uint32_t mo = own_boards[t];
        while (mo) {
            int lc = std::countr_zero(mo);
            out[count++] = t_own_base + lc;
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[t];
        while (mp) {
            int lc = std::countr_zero(mp);
            out[count++] = t_opp_base + lc;
            mp &= mp - 1u;
        }
    }

    constexpr int own_won_base = MACRO_OFFSET;
    constexpr int opp_won_base = own_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int draw_base = opp_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int target_base = draw_base + TOTAL_GRID_MINIBOARDS;
    constexpr int free_move_base = target_base + TOTAL_GRID_MINIBOARDS;
    constexpr int grid_id_base = free_move_base + NUM_GRIDS;
    constexpr int own_count_base = grid_id_base + NUM_GRIDS;
    constexpr int opp_count_base = own_count_base + 9 * NUM_GRIDS;

    uint32_t m = own_macro;
    while (m) {
        out[count++] = own_won_base + mb_off + std::countr_zero(m);
        m &= m - 1u;
    }
    m = opp_macro;
    while (m) {
        out[count++] = opp_won_base + mb_off + std::countr_zero(m);
        m &= m - 1u;
    }
    m = draw_macro;
    while (m) {
        out[count++] = draw_base + mb_off + std::countr_zero(m);
        m &= m - 1u;
    }

    if (target < static_cast<uint8_t>(n2)) {
        out[count++] = target_base + mb_off + static_cast<int>(target);
    } else {
        out[count++] = free_move_base + gid;
    }
    out[count++] = grid_id_base + gid;

    const int own_won_total = std::popcount(own_macro);
    const int opp_won_total = std::popcount(opp_macro);
    out[count++] = own_count_base + gid * 9 + std::min(own_won_total, 8);
    out[count++] = opp_count_base + gid * 9 + std::min(opp_won_total, 8);

    constexpr int local_own_t1_base = THREAT_OFFSET;
    constexpr int local_own_fork_base = local_own_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_t1_base = local_own_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_fork_base = local_opp_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_own_dom_base = local_opp_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_dom_base = local_own_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_threat_base = local_opp_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_live_base = macro_threat_base + 4 * NUM_GRIDS;
    constexpr int macro_imminent_base = macro_live_base + 16 * NUM_GRIDS;
    constexpr int uncontested_base = macro_imminent_base + 2 * NUM_GRIDS;

    const uint32_t* lines = (gid == 0) ? Bitboards::WIN_MASKS_3 : ((gid == 1) ? Bitboards::WIN_MASKS_4 : Bitboards::WIN_MASKS_5);
    const int line_count = 2 * n + 2;
    const int need = n - 1;
    uint32_t local_own_threat_mask = 0;
    uint32_t local_opp_threat_mask = 0;

    for (int mb = 0; mb < n2; ++mb) {
        if ((closed_macro >> mb) & 1u) continue;
        const uint32_t bx = own_boards[mb];
        const uint32_t bo = opp_boards[mb];
        if ((bx | bo) == 0u) continue;
        int own_t = 0;
        int opp_t = 0;
        int own_live = 0;
        int opp_live = 0;
        for (int li = 0; li < line_count; ++li) {
            const uint32_t lm = lines[li];
            const uint32_t lx = bx & lm;
            const uint32_t lo = bo & lm;
            if (lo == 0u) {
                if (lx != 0u) {
                    ++own_live;
                    if (std::popcount(lx) == need) ++own_t;
                }
            } else if (lx == 0u) {
                ++opp_live;
                if (std::popcount(lo) == need) ++opp_t;
            }
        }
        if (own_t >= 1) {
            out[count++] = local_own_t1_base + mb_off + mb;
            local_own_threat_mask |= 1u << mb;
            if (own_t >= 2) out[count++] = local_own_fork_base + mb_off + mb;
        }
        if (opp_t >= 1) {
            out[count++] = local_opp_t1_base + mb_off + mb;
            local_opp_threat_mask |= 1u << mb;
            if (opp_t >= 2) out[count++] = local_opp_fork_base + mb_off + mb;
        }
        if (own_live > opp_live) {
            out[count++] = local_own_dom_base + mb_off + mb;
        } else if (opp_live > own_live) {
            out[count++] = local_opp_dom_base + mb_off + mb;
        }
    }

    int macro_own_t = 0;
    int macro_opp_t = 0;
    int macro_own_live = 0;
    int macro_opp_live = 0;
    bool own_imminent = false;
    bool opp_imminent = false;
    const uint32_t dead_for_own = opp_macro | draw_macro;
    const uint32_t dead_for_opp = own_macro | draw_macro;

    for (int li = 0; li < line_count; ++li) {
        const uint32_t lm = lines[li];
        if ((dead_for_own & lm) == 0u) {
            const uint32_t lx = own_macro & lm;
            if (lx != 0u) {
                ++macro_own_live;
                if (std::popcount(lx) == need) {
                    ++macro_own_t;
                    if (((lm & ~own_macro) & local_own_threat_mask) != 0u) own_imminent = true;
                }
            }
        }
        if ((dead_for_opp & lm) == 0u) {
            const uint32_t lo = opp_macro & lm;
            if (lo != 0u) {
                ++macro_opp_live;
                if (std::popcount(lo) == need) {
                    ++macro_opp_t;
                    if (((lm & ~opp_macro) & local_opp_threat_mask) != 0u) opp_imminent = true;
                }
            }
        }
    }

    if (macro_own_t >= 1) {
        out[count++] = macro_threat_base + gid * 4 + 0;
        if (macro_own_t >= 2) out[count++] = macro_threat_base + gid * 4 + 1;
    }
    if (macro_opp_t >= 1) {
        out[count++] = macro_threat_base + gid * 4 + 2;
        if (macro_opp_t >= 2) out[count++] = macro_threat_base + gid * 4 + 3;
    }

    out[count++] = macro_live_base + gid * 16 + std::min(macro_own_live, 7);
    out[count++] = macro_live_base + gid * 16 + 8 + std::min(macro_opp_live, 7);

    if (own_imminent) out[count++] = macro_imminent_base + gid * 2 + 0;
    if (opp_imminent) out[count++] = macro_imminent_base + gid * 2 + 1;

    if (own_won_total >= 2 && opp_won_total == 0) {
        out[count++] = uncontested_base + gid * 2 + 0;
    } else if (opp_won_total >= 2 && own_won_total == 0) {
        out[count++] = uncontested_base + gid * 2 + 1;
    }

    return count;
}

inline int16_t act_scalar(int32_t x, int32_t qa, bool screlu) {
    if (x <= 0) return 0;
    if (x >= qa) return static_cast<int16_t>(qa);
    if (!screlu) return static_cast<int16_t>(x);
    if (qa == 255) return static_cast<int16_t>((x * x * 32897) >> 23);
    return static_cast<int16_t>((x * x) / qa);
}

void accumulate_ft(const int16_t* ft_weight,
                   const int16_t* ft_bias,
                   int ft_dim,
                   int ft_stride,
                   int primary_dim,
                   const int32_t* feats,
                   int feat_count,
                   int32_t* acc) {
#if defined(__AVX2__)
    int j = 0;
    for (; j + 16 <= ft_dim; j += 16) {
        __m128i b0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j));
        __m128i b1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ft_bias + j + 8));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j), _mm256_cvtepi16_epi32(b0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + j + 8), _mm256_cvtepi16_epi32(b1));
    }
    for (; j < ft_dim; ++j) acc[j] = ft_bias[j];

    for (int f = 0; f < feat_count; ++f) {
        int idx = feats[f];
        if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
        if (f + 1 < feat_count) {
            int nidx = feats[f + 1];
            if (static_cast<unsigned>(nidx) < static_cast<unsigned>(primary_dim)) {
                _mm_prefetch(reinterpret_cast<const char*>(ft_weight + static_cast<size_t>(nidx) * ft_stride), _MM_HINT_T0);
            }
        }
        const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride;
        int k = 0;
        for (; k + 16 <= ft_dim; k += 16) {
            __m128i w0 = _mm_load_si128(reinterpret_cast<const __m128i*>(row + k));
            __m128i w1 = _mm_load_si128(reinterpret_cast<const __m128i*>(row + k + 8));
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + k));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + k + 8));
            a0 = _mm256_add_epi32(a0, _mm256_cvtepi16_epi32(w0));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepi16_epi32(w1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + k), a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc + k + 8), a1);
        }
        for (; k < ft_dim; ++k) acc[k] += row[k];
    }
#else
    for (int j = 0; j < ft_dim; ++j) acc[j] = ft_bias[j];
    for (int f = 0; f < feat_count; ++f) {
        int idx = feats[f];
        if (static_cast<unsigned>(idx) >= static_cast<unsigned>(primary_dim)) continue;
        const int16_t* row = ft_weight + static_cast<size_t>(idx) * ft_stride;
        for (int j = 0; j < ft_dim; ++j) acc[j] += row[j];
    }
#endif
}

void activate_vector(const int32_t* src, int16_t* dst, int n, int32_t qa, bool screlu) {
#if defined(__AVX2__)
    if (qa == 255 && screlu) {
        const __m256i vzero = _mm256_setzero_si256();
        const __m256i vqa = _mm256_set1_epi32(255);
        const __m256i vmul = _mm256_set1_epi32(32897);
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
            __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 8));
            x0 = _mm256_min_epi32(_mm256_max_epi32(x0, vzero), vqa);
            x1 = _mm256_min_epi32(_mm256_max_epi32(x1, vzero), vqa);
            x0 = _mm256_mullo_epi32(x0, x0);
            x1 = _mm256_mullo_epi32(x1, x1);
            x0 = _mm256_srli_epi32(_mm256_mullo_epi32(x0, vmul), 23);
            x1 = _mm256_srli_epi32(_mm256_mullo_epi32(x1, vmul), 23);
            __m256i packed = _mm256_packs_epi32(x0, x1);
            packed = _mm256_permute4x64_epi64(packed, 0xD8);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), packed);
        }
        for (; i < n; ++i) dst[i] = act_scalar(src[i], qa, screlu);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        dst[i] = act_scalar(src[i], qa, screlu);
    }
}

#if defined(__AVX2__)
inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0x4E));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 0xB1));
    return _mm_cvtsi128_si32(sum);
}

inline __m128i hsum_4x256_epi32(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
    __m256i h01 = _mm256_hadd_epi32(a0, a1);
    __m256i h23 = _mm256_hadd_epi32(a2, a3);
    __m256i h0123 = _mm256_hadd_epi32(h01, h23);
    __m128i lo = _mm256_castsi256_si128(h0123);
    __m128i hi = _mm256_extracti128_si256(h0123, 1);
    return _mm_add_epi32(lo, hi);
}
#endif

void linear_layer_act(const int16_t* weights,
                      const int32_t* bias,
                      const int16_t* input,
                      int16_t* output,
                      int out_dim,
                      int in_dim,
                      int in_stride,
                      int32_t qa,
                      int32_t qb,
                      bool screlu) {
#if defined(__AVX2__)
    int o = 0;
    for (; o + 4 <= out_dim; o += 4) {
        const int16_t* w0 = weights + static_cast<size_t>(o + 0) * in_stride;
        const int16_t* w1 = weights + static_cast<size_t>(o + 1) * in_stride;
        const int16_t* w2 = weights + static_cast<size_t>(o + 2) * in_stride;
        const int16_t* w3 = weights + static_cast<size_t>(o + 3) * in_stride;

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        int i = 0;
        for (; i + 16 <= in_stride; i += 16) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + i))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + i))));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + i))));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + i))));
        }

        __m128i sums = _mm_add_epi32(hsum_4x256_epi32(acc0, acc1, acc2, acc3),
                                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias + o)));
        alignas(16) int32_t s[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(s), sums);

        if (qb == 64) {
            output[o + 0] = act_scalar(s[0] >> 6, qa, screlu);
            output[o + 1] = act_scalar(s[1] >> 6, qa, screlu);
            output[o + 2] = act_scalar(s[2] >> 6, qa, screlu);
            output[o + 3] = act_scalar(s[3] >> 6, qa, screlu);
        } else {
            output[o + 0] = act_scalar(s[0] >= 0 ? (s[0] / qb) : 0, qa, screlu);
            output[o + 1] = act_scalar(s[1] >= 0 ? (s[1] / qb) : 0, qa, screlu);
            output[o + 2] = act_scalar(s[2] >= 0 ? (s[2] / qb) : 0, qa, screlu);
            output[o + 3] = act_scalar(s[3] >= 0 ? (s[3] / qb) : 0, qa, screlu);
        }
    }
    for (; o < out_dim; ++o) {
        const int16_t* w = weights + static_cast<size_t>(o) * in_stride;
        __m256i acc = _mm256_setzero_si256();
        for (int i = 0; i + 16 <= in_stride; i += 16) {
            __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i))));
        }
        int32_t s = hsum256_epi32(acc) + bias[o];
        output[o] = act_scalar(qb == 64 ? (s >> 6) : (s >= 0 ? s / qb : 0), qa, screlu);
    }
    (void)in_dim;
#else
    for (int o = 0; o < out_dim; ++o) {
        const int16_t* w = weights + static_cast<size_t>(o) * in_stride;
        int32_t s = bias[o];
        for (int i = 0; i < in_dim; ++i) {
            s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(input[i]);
        }
        output[o] = act_scalar(qb == 64 ? (s >> 6) : (s >= 0 ? s / qb : 0), qa, screlu);
    }
#endif
}

int32_t linear_dot_scalar_or_avx2(const int16_t* weights, const int16_t* input, int in_dim, int in_stride, int32_t bias) {
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i + 16 <= in_stride; i += 16) {
        __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(input + i));
        __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, w));
    }
    (void)in_dim;
    return hsum256_epi32(acc) + bias;
#else
    int32_t s = bias;
    for (int i = 0; i < in_dim; ++i) {
        s += static_cast<int32_t>(weights[i]) * static_cast<int32_t>(input[i]);
    }
    (void)in_stride;
    return s;
#endif
}

Score evaluate_net(const Network& net, const Position& pos) {
    if (pos.is_terminal()) {
        GameResult res = pos.game_result();
        if (res == RESULT_DRAW) return SCORE_DRAW;
        Player winner = (res == RESULT_X_WIN) ? PLAYER_X : PLAYER_O;
        return (winner == pos.side_to_move()) ? (SCORE_WIN_MAX_PLY - 1) : -(SCORE_WIN_MAX_PLY - 1);
    }

    const GridSize gs = pos.grid_size();
    const int gid = (gs == GRID_3X3) ? 0 : ((gs == GRID_4X4) ? 1 : 2);
    if (gid >= static_cast<int>(net.info.num_heads)) return SCORE_ZERO;

    int32_t stm_feats[1024];
    int32_t nstm_feats[1024];
    const int stm_persp = (pos.side_to_move() == PLAYER_X) ? 0 : 1;
    int stm_cnt = 0;
    int nstm_cnt = 0;
    if (gid == 0) {
        extract_both_perspectives_3x3(pos, stm_persp, stm_feats, stm_cnt, nstm_feats, nstm_cnt);
    } else {
        stm_cnt = extract_perspective_features(pos, stm_persp, stm_feats);
        nstm_cnt = extract_perspective_features(pos, 1 - stm_persp, nstm_feats);
    }

    const int ft_dim = static_cast<int>(net.info.ft_dim);
    const int l1_dim = static_cast<int>(net.info.l1_dim);
    const int l2_dim = static_cast<int>(net.info.l2_dim);
    const int l3_dim = static_cast<int>(net.info.l3_dim);
    const int32_t qa = static_cast<int32_t>(net.info.qa);
    const int32_t qb = static_cast<int32_t>(net.info.qb);

    constexpr int STACK_FT = 1024;
    constexpr int STACK_HIDDEN = 256;

    alignas(64) int32_t acc_stm_stack[STACK_FT];
    alignas(64) int32_t acc_nstm_stack[STACK_FT];
    alignas(64) int16_t ft_vec_stack[STACK_FT * 2];
    alignas(64) int16_t h1_stack[STACK_HIDDEN];
    alignas(64) int16_t h2_stack[STACK_HIDDEN];
    alignas(64) int16_t h3_stack[STACK_HIDDEN];

    AlignedBuffer<int32_t> acc_stm_heap;
    AlignedBuffer<int32_t> acc_nstm_heap;
    AlignedBuffer<int16_t> ft_vec_heap;
    AlignedBuffer<int16_t> h1_heap;
    AlignedBuffer<int16_t> h2_heap;
    AlignedBuffer<int16_t> h3_heap;

    int32_t* acc_stm = acc_stm_stack;
    int32_t* acc_nstm = acc_nstm_stack;
    int16_t* ft_vec = ft_vec_stack;
    int16_t* h1 = h1_stack;
    int16_t* h2 = h2_stack;
    int16_t* h3 = h3_stack;

    if (ft_dim > STACK_FT) {
        if (!acc_stm_heap.allocate(static_cast<size_t>(net.ft_stride))) return SCORE_ZERO;
        if (!acc_nstm_heap.allocate(static_cast<size_t>(net.ft_stride))) return SCORE_ZERO;
        acc_stm = acc_stm_heap.ptr;
        acc_nstm = acc_nstm_heap.ptr;
    }
    if (net.l1_in_stride > STACK_FT * 2) {
        if (!ft_vec_heap.allocate(static_cast<size_t>(net.l1_in_stride))) return SCORE_ZERO;
        ft_vec = ft_vec_heap.ptr;
    }
    if (net.l2_in_stride > STACK_HIDDEN) {
        if (!h1_heap.allocate(static_cast<size_t>(net.l2_in_stride))) return SCORE_ZERO;
        h1 = h1_heap.ptr;
    }
    if (net.l3_in_stride > STACK_HIDDEN) {
        if (!h2_heap.allocate(static_cast<size_t>(net.l3_in_stride))) return SCORE_ZERO;
        h2 = h2_heap.ptr;
    }
    if (net.l3_in_stride > STACK_HIDDEN || l3_dim > STACK_HIDDEN) {
        if (!h3_heap.allocate(static_cast<size_t>(std::max(net.l3_in_stride, l3_dim)))) return SCORE_ZERO;
        h3 = h3_heap.ptr;
    }

    accumulate_ft(net.ft_weight.ptr, net.ft_bias.ptr, ft_dim, net.ft_stride, net.info.primary_dim, stm_feats, stm_cnt, acc_stm);
    accumulate_ft(net.ft_weight.ptr, net.ft_bias.ptr, ft_dim, net.ft_stride, net.info.primary_dim, nstm_feats, nstm_cnt, acc_nstm);

    if (net.use_pairwise) {
        const int half = ft_dim / 2;
        for (int i = 0; i < half; ++i) {
            int32_t sa = act_scalar(acc_stm[i], qa, net.screlu);
            int32_t sb = std::clamp(acc_stm[i + half], 0, qa);
            ft_vec[i] = static_cast<int16_t>((sa * sb) / qa);
            int32_t na = act_scalar(acc_nstm[i], qa, net.screlu);
            int32_t nb = std::clamp(acc_nstm[i + half], 0, qa);
            ft_vec[i + half] = static_cast<int16_t>((na * nb) / qa);
        }
    } else {
        activate_vector(acc_stm, ft_vec, ft_dim, qa, net.screlu);
        activate_vector(acc_nstm, ft_vec + ft_dim, ft_dim, qa, net.screlu);
    }
    for (int i = net.ft_concat; i < net.l1_in_stride; ++i) ft_vec[i] = 0;

    const int16_t* l1_w = net.l1_weight.ptr + static_cast<size_t>(gid) * l1_dim * net.l1_in_stride;
    const int32_t* l1_b = net.l1_bias.ptr + static_cast<size_t>(gid) * l1_dim;
    linear_layer_act(l1_w, l1_b, ft_vec, h1, l1_dim, net.ft_concat, net.l1_in_stride, qa, qb, net.screlu);
    for (int i = l1_dim; i < net.l2_in_stride; ++i) h1[i] = 0;

    const int16_t* l2_w = net.l2_weight.ptr + static_cast<size_t>(gid) * l2_dim * net.l2_in_stride;
    const int32_t* l2_b = net.l2_bias.ptr + static_cast<size_t>(gid) * l2_dim;
    linear_layer_act(l2_w, l2_b, h1, h2, l2_dim, l1_dim, net.l2_in_stride, qa, qb, net.screlu);
    for (int i = l2_dim; i < net.l3_in_stride; ++i) h2[i] = 0;

    const int16_t* l3_w = net.l3_weight.ptr + static_cast<size_t>(gid) * l3_dim * net.l3_in_stride;
    const int32_t* l3_b = net.l3_bias.ptr + static_cast<size_t>(gid) * l3_dim;
    linear_layer_act(l3_w, l3_b, h2, h3, l3_dim, l2_dim, net.l3_in_stride, qa, qb, net.screlu);
    if (net.residual_l2_l3 && l3_dim == l2_dim) {
        for (int i = 0; i < l3_dim; ++i) {
            h3[i] = static_cast<int16_t>(h3[i] + h2[i]);
        }
    }
    const int out_stride = static_cast<int>(align_up(static_cast<size_t>(l3_dim), 16));
    for (int i = l3_dim; i < out_stride; ++i) h3[i] = 0;

    const int16_t* out_w = net.out_weight.ptr + static_cast<size_t>(gid) * out_stride;
    const int32_t out_b = net.out_bias.ptr[gid];
    const int32_t raw_i32 = linear_dot_scalar_or_avx2(out_w, h3, l3_dim, out_stride, out_b);

    const double cb_f = (static_cast<double>(raw_i32) * static_cast<double>(net.info.out_scale)) /
                        static_cast<double>(static_cast<int64_t>(qa) * static_cast<int64_t>(qb));
    long rounded = std::lround(cb_f);
    const Score max_cb = SCORE_WIN_MAX_PLY - 1;
    if (rounded > max_cb) return max_cb;
    if (rounded < -max_cb) return -max_cb;
    return static_cast<Score>(rounded);
}

bool evaluate_net_all_buckets(const Network& net, const Position& pos, BucketTrace& out) {
    const GridSize gs = pos.grid_size();
    const int gid = (gs == GRID_3X3) ? 0 : ((gs == GRID_4X4) ? 1 : 2);
    const int num_heads = static_cast<int>(net.info.num_heads);
    if (num_heads <= 0 || gid >= num_heads) return false;

    int32_t stm_feats[1024];
    int32_t nstm_feats[1024];
    const int stm_persp = (pos.side_to_move() == PLAYER_X) ? 0 : 1;
    const int stm_cnt = extract_perspective_features(pos, stm_persp, stm_feats);
    const int nstm_cnt = extract_perspective_features(pos, 1 - stm_persp, nstm_feats);

    const int ft_dim = static_cast<int>(net.info.ft_dim);
    const int l1_dim = static_cast<int>(net.info.l1_dim);
    const int l2_dim = static_cast<int>(net.info.l2_dim);
    const int l3_dim = static_cast<int>(net.info.l3_dim);
    const int32_t qa = static_cast<int32_t>(net.info.qa);
    const int32_t qb = static_cast<int32_t>(net.info.qb);

    AlignedBuffer<int32_t> acc_stm;
    AlignedBuffer<int32_t> acc_nstm;
    AlignedBuffer<int16_t> ft_vec;
    AlignedBuffer<int16_t> h1;
    AlignedBuffer<int16_t> h2;
    AlignedBuffer<int16_t> h3;

    const int out_stride = static_cast<int>(align_up(static_cast<size_t>(l3_dim), 16));
    if (!acc_stm.allocate(static_cast<size_t>(net.ft_stride))) return false;
    if (!acc_nstm.allocate(static_cast<size_t>(net.ft_stride))) return false;
    if (!ft_vec.allocate(static_cast<size_t>(net.l1_in_stride))) return false;
    if (!h1.allocate(static_cast<size_t>(net.l2_in_stride))) return false;
    if (!h2.allocate(static_cast<size_t>(net.l3_in_stride))) return false;
    if (!h3.allocate(static_cast<size_t>(std::max(net.l3_in_stride, out_stride)))) return false;

    accumulate_ft(net.ft_weight.ptr, net.ft_bias.ptr, ft_dim, net.ft_stride, net.info.primary_dim, stm_feats, stm_cnt, acc_stm.ptr);
    accumulate_ft(net.ft_weight.ptr, net.ft_bias.ptr, ft_dim, net.ft_stride, net.info.primary_dim, nstm_feats, nstm_cnt, acc_nstm.ptr);

    if (net.use_pairwise) {
        const int half = ft_dim / 2;
        for (int i = 0; i < half; ++i) {
            int32_t sa = act_scalar(acc_stm.ptr[i], qa, net.screlu);
            int32_t sb = std::clamp(acc_stm.ptr[i + half], 0, qa);
            ft_vec.ptr[i] = static_cast<int16_t>((sa * sb) / qa);
            int32_t na = act_scalar(acc_nstm.ptr[i], qa, net.screlu);
            int32_t nb = std::clamp(acc_nstm.ptr[i + half], 0, qa);
            ft_vec.ptr[i + half] = static_cast<int16_t>((na * nb) / qa);
        }
    } else {
        activate_vector(acc_stm.ptr, ft_vec.ptr, ft_dim, qa, net.screlu);
        activate_vector(acc_nstm.ptr, ft_vec.ptr + ft_dim, ft_dim, qa, net.screlu);
    }
    for (int i = net.ft_concat; i < net.l1_in_stride; ++i) ft_vec.ptr[i] = 0;

    out.active_bucket = gid;
    out.bucket_internal_stm.resize(static_cast<size_t>(num_heads));
    out.bucket_cb_stm.resize(static_cast<size_t>(num_heads));

    const Score max_cb = SCORE_WIN_MAX_PLY - 1;
    const double q_denom = static_cast<double>(static_cast<int64_t>(qa) * static_cast<int64_t>(qb));

    for (int b = 0; b < num_heads; ++b) {
        const int16_t* l1_w = net.l1_weight.ptr + static_cast<size_t>(b) * l1_dim * net.l1_in_stride;
        const int32_t* l1_b = net.l1_bias.ptr + static_cast<size_t>(b) * l1_dim;
        linear_layer_act(l1_w, l1_b, ft_vec.ptr, h1.ptr, l1_dim, net.ft_concat, net.l1_in_stride, qa, qb, net.screlu);
        for (int i = l1_dim; i < net.l2_in_stride; ++i) h1.ptr[i] = 0;

        const int16_t* l2_w = net.l2_weight.ptr + static_cast<size_t>(b) * l2_dim * net.l2_in_stride;
        const int32_t* l2_b = net.l2_bias.ptr + static_cast<size_t>(b) * l2_dim;
        linear_layer_act(l2_w, l2_b, h1.ptr, h2.ptr, l2_dim, l1_dim, net.l2_in_stride, qa, qb, net.screlu);
        for (int i = l2_dim; i < net.l3_in_stride; ++i) h2.ptr[i] = 0;

        const int16_t* l3_w = net.l3_weight.ptr + static_cast<size_t>(b) * l3_dim * net.l3_in_stride;
        const int32_t* l3_b = net.l3_bias.ptr + static_cast<size_t>(b) * l3_dim;
        linear_layer_act(l3_w, l3_b, h2.ptr, h3.ptr, l3_dim, l2_dim, net.l3_in_stride, qa, qb, net.screlu);
        if (net.residual_l2_l3 && l3_dim == l2_dim) {
            for (int i = 0; i < l3_dim; ++i) {
                h3.ptr[i] = static_cast<int16_t>(h3.ptr[i] + h2.ptr[i]);
            }
        }
        for (int i = l3_dim; i < out_stride; ++i) h3.ptr[i] = 0;

        const int16_t* out_w = net.out_weight.ptr + static_cast<size_t>(b) * out_stride;
        const int32_t out_b = net.out_bias.ptr[b];
        const int32_t raw_i32 = linear_dot_scalar_or_avx2(out_w, h3.ptr, l3_dim, out_stride, out_b);
        const double cb_f = (static_cast<double>(raw_i32) * static_cast<double>(net.info.out_scale)) / q_denom;
        long rounded = std::lround(cb_f);
        Score cb = static_cast<Score>(std::clamp<long>(rounded, -max_cb, max_cb));
        out.bucket_internal_stm[static_cast<size_t>(b)] = raw_i32;
        out.bucket_cb_stm[static_cast<size_t>(b)] = cb;
    }

    out.active_internal_stm = out.bucket_internal_stm[static_cast<size_t>(gid)];
    out.active_cb_stm = out.bucket_cb_stm[static_cast<size_t>(gid)];
    return true;
}

bool read_padded_i16_rows(const std::vector<uint8_t>& data,
                          size_t& offset,
                          int rows,
                          int cols,
                          int row_stride,
                          AlignedBuffer<int16_t>& dst) {
    offset = align_up(offset, SIMD_ALIGN);
    size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(int16_t);
    if (offset + nbytes > data.size()) return false;
    if (!dst.allocate(static_cast<size_t>(rows) * static_cast<size_t>(row_stride))) return false;
    const uint8_t* src = data.data() + offset;
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst.ptr + static_cast<size_t>(r) * row_stride,
                    src + static_cast<size_t>(r) * cols * sizeof(int16_t),
                    static_cast<size_t>(cols) * sizeof(int16_t));
    }
    offset += nbytes;
    return true;
}

bool read_padded_i8_as_i16_rows(const std::vector<uint8_t>& data,
                                size_t& offset,
                                int rows,
                                int cols,
                                int row_stride,
                                AlignedBuffer<int16_t>& dst) {
    offset = align_up(offset, SIMD_ALIGN);
    size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (offset + nbytes > data.size()) return false;
    if (!dst.allocate(static_cast<size_t>(rows) * static_cast<size_t>(row_stride))) return false;
    const int8_t* src = reinterpret_cast<const int8_t*>(data.data() + offset);
    for (int r = 0; r < rows; ++r) {
        int16_t* dst_row = dst.ptr + static_cast<size_t>(r) * row_stride;
        const int8_t* src_row = src + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            dst_row[c] = static_cast<int16_t>(src_row[c]);
        }
    }
    offset += nbytes;
    return true;
}

bool read_i32_block(const std::vector<uint8_t>& data,
                    size_t& offset,
                    size_t count,
                    AlignedBuffer<int32_t>& dst) {
    offset = align_up(offset, SIMD_ALIGN);
    size_t nbytes = count * sizeof(int32_t);
    if (offset + nbytes > data.size()) return false;
    if (!dst.allocate(count)) return false;
    std::memcpy(dst.ptr, data.data() + offset, nbytes);
    offset += nbytes;
    return true;
}

}

bool parse_and_activate(const uint8_t* bytes, size_t size, const std::string& display_name, bool is_embedded) {
    if (!bytes || size < HEADER_SIZE) return false;
    if (std::memcmp(bytes, "NN3U", 4) != 0) return false;

    std::vector<uint8_t> data(bytes, bytes + size);
    auto net = std::make_shared<Network>();
    net->info.file_name = display_name;
    net->info.file_size_bytes = data.size();
    net->info.version = read_u32_le(data.data() + 4);
    net->info.feature_hash = read_u32_le(data.data() + 8);
    net->info.flags = read_u32_le(data.data() + 12);
    net->info.primary_dim = read_u16_le(data.data() + 16);
    net->info.ft_dim = read_u16_le(data.data() + 18);
    net->info.num_heads = read_u16_le(data.data() + 20);
    net->info.l1_dim = read_u16_le(data.data() + 22);
    net->info.l2_dim = read_u16_le(data.data() + 24);
    net->info.l3_dim = read_u16_le(data.data() + 26);
    net->info.qa = read_u32_le(data.data() + 28);
    net->info.qb = read_u32_le(data.data() + 32);
    net->info.out_scale = read_u32_le(data.data() + 36);
    net->info.arch_hash = strip_nulls(data.data() + 40, 16);
    net->info.payload_sha256_prefix = strip_nulls(data.data() + 56, 16);
    net->info.embedded = is_embedded;

    if (net->info.version != 1) return false;
    if (net->info.primary_dim != EXPECTED_PRIMARY_DIM) return false;
    if (net->info.ft_dim == 0 || net->info.num_heads < NUM_GRIDS) return false;
    if (net->info.l1_dim == 0 || net->info.l2_dim == 0 || net->info.l3_dim == 0) return false;
    if (net->info.qa == 0 || net->info.qb == 0 || net->info.out_scale == 0) return false;

    Sha256 sha;
    sha.update(data.data() + HEADER_SIZE, data.size() - HEADER_SIZE);
    std::string digest_prefix = sha.final_hex().substr(0, 16);
    if (digest_prefix != net->info.payload_sha256_prefix) return false;

    net->screlu = (net->info.flags & FLAG_SCRELU) != 0;
    net->use_pairwise = (net->info.flags & FLAG_PAIRWISE_FT) != 0;
    net->residual_l2_l3 = (net->info.flags & FLAG_RESIDUAL_L2_L3) != 0;
    if (net->use_pairwise && (net->info.ft_dim % 2 != 0)) return false;

    net->ft_concat = net->use_pairwise ? static_cast<int>(net->info.ft_dim) : (2 * static_cast<int>(net->info.ft_dim));
    net->ft_stride = static_cast<int>(align_up(net->info.ft_dim, 16));
    net->l1_in_stride = static_cast<int>(align_up(static_cast<size_t>(net->ft_concat), 16));
    net->l2_in_stride = static_cast<int>(align_up(net->info.l1_dim, 16));
    net->l3_in_stride = static_cast<int>(align_up(net->info.l2_dim, 16));
    const int out_in_stride = static_cast<int>(align_up(net->info.l3_dim, 16));

    size_t off = HEADER_SIZE;
    if (!read_padded_i16_rows(data, off, net->info.primary_dim, net->info.ft_dim, net->ft_stride, net->ft_weight)) return false;
    if (!read_padded_i16_rows(data, off, 1, net->info.ft_dim, net->ft_stride, net->ft_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads * net->info.l1_dim, net->ft_concat, net->l1_in_stride, net->l1_weight)) return false;
    if (!read_i32_block(data, off, static_cast<size_t>(net->info.num_heads) * net->info.l1_dim, net->l1_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads * net->info.l2_dim, net->info.l1_dim, net->l2_in_stride, net->l2_weight)) return false;
    if (!read_i32_block(data, off, static_cast<size_t>(net->info.num_heads) * net->info.l2_dim, net->l2_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads * net->info.l3_dim, net->info.l2_dim, net->l3_in_stride, net->l3_weight)) return false;
    if (!read_i32_block(data, off, static_cast<size_t>(net->info.num_heads) * net->info.l3_dim, net->l3_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads, net->info.l3_dim, out_in_stride, net->out_weight)) return false;
    if (!read_i32_block(data, off, net->info.num_heads, net->out_bias)) return false;

    {
        std::lock_guard<std::mutex> lock(g_net_mutex);
        g_net = std::move(net);
        g_net_ptr.store(g_net.get(), std::memory_order_release);
        g_net_gen.fetch_add(1, std::memory_order_acq_rel);
    }
    return true;
}

bool is_safe_net_name(const std::string& name) {
    if (name.empty() || name.size() > 128) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char ch : name) {
        bool ok = (ch >= 'a' && ch <= 'z') ||
                  (ch >= 'A' && ch <= 'Z') ||
                  (ch >= '0' && ch <= '9') ||
                  ch == '.' || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

bool load_from_memory(const uint8_t* data, size_t size, const std::string& display_name, bool is_embedded) {
    return parse_and_activate(data, size, display_name, is_embedded);
}

bool has_embedded() {
#if defined(NN3U_EMBED_FILE)
    return +g_embedded_nn3u_end > +g_embedded_nn3u_start &&
           static_cast<size_t>(g_embedded_nn3u_end - g_embedded_nn3u_start) >= HEADER_SIZE;
#else
    return false;
#endif
}

bool load_embedded() {
#if defined(NN3U_EMBED_FILE)
    if (!has_embedded()) return false;
    size_t sz = static_cast<size_t>(g_embedded_nn3u_end - g_embedded_nn3u_start);
    return parse_and_activate(g_embedded_nn3u_start, sz, DEFAULT_EVAL_FILE, true);
#else
    return false;
#endif
}

bool load(const std::string& path) {
    if (path.empty()) return false;
    std::filesystem::path resolved = resolve_network_path(path);
    std::ifstream ifs(resolved, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (resolved.filename().string() == DEFAULT_EVAL_FILE && has_embedded()) {
            return load_embedded();
        }
        return false;
    }

    std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(HEADER_SIZE)) return false;
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) return false;

    return parse_and_activate(data.data(), data.size(), resolved.filename().string(), false);
}

bool load_default() {
    if (has_embedded() && load_embedded()) return true;
    return load(DEFAULT_EVAL_FILE);
}

bool download_and_load(const std::string& network_spec, std::string& out_error) {
    out_error.clear();
    std::string spec = network_spec;
    if (spec.size() >= 2 && spec.front() == '"' && spec.back() == '"') {
        spec = spec.substr(1, spec.size() - 2);
    }
    size_t slash = spec.find_last_of("/\\");
    std::string name = (slash != std::string::npos) ? spec.substr(slash + 1) : spec;
    if (name.empty()) {
        out_error = "Missing network name.";
        return false;
    }
    if (name.size() < 5 || name.substr(name.size() - 5) != ".nn3u") {
        name += ".nn3u";
    }
    if (!is_safe_net_name(name)) {
        out_error = "Invalid network name.";
        return false;
    }

    namespace fs = std::filesystem;
    std::string url = "https://raw.githubusercontent.com/official-quantumox/networks/main/" + name;
    fs::path dst = fs::path(name);
    fs::path tmp = fs::path(name + ".download.tmp");

    std::error_code ec;
    fs::remove(tmp, ec);

    int rc = -1;
#if defined(_WIN32)
    std::string cmd = "curl.exe -fsSL \"" + url + "\" -o \"" + tmp.string() + "\" >NUL 2>&1";
    rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::string ps = "powershell -NoProfile -Command \"Invoke-WebRequest -Uri '" + url + "' -OutFile '" + tmp.string() + "'\" >NUL 2>&1";
        rc = std::system(ps.c_str());
    }
#else
    std::string cmd = "curl -fsSL '" + url + "' -o '" + tmp.string() + "' >/dev/null 2>&1";
    rc = std::system(cmd.c_str());
    if (rc != 0) {
        std::string wcmd = "wget -qO '" + tmp.string() + "' '" + url + "' >/dev/null 2>&1";
        rc = std::system(wcmd.c_str());
    }
#endif

    if (rc != 0 || !fs::exists(tmp, ec)) {
        fs::remove(tmp, ec);
        out_error = "Failed to download " + name + " from https://github.com/official-quantumox/networks/blob/main/" + name;
        return false;
    }

    std::ifstream ifs(tmp, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        fs::remove(tmp, ec);
        out_error = "Downloaded file could not be read.";
        return false;
    }
    std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(HEADER_SIZE)) {
        ifs.close();
        fs::remove(tmp, ec);
        out_error = "Downloaded file is not a valid NN3U network.";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) {
        ifs.close();
        fs::remove(tmp, ec);
        out_error = "Failed to read downloaded network.";
        return false;
    }
    ifs.close();

    if (!parse_and_activate(data.data(), data.size(), name, false)) {
        fs::remove(tmp, ec);
        out_error = "Downloaded network failed NN3U validation or SHA-256 checksum.";
        return false;
    }

    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::copy_file(tmp, dst, fs::copy_options::overwrite_existing, ec);
        fs::remove(tmp, ec);
    }
    return true;
}

void unload() {
    std::lock_guard<std::mutex> lock(g_net_mutex);
    g_net_ptr.store(nullptr, std::memory_order_release);
    g_net.reset();
    g_net_gen.fetch_add(1, std::memory_order_acq_rel);
}

bool is_loaded() {
    return g_net_ptr.load(std::memory_order_acquire) != nullptr;
}

std::string loaded_filename() {
    std::lock_guard<std::mutex> lock(g_net_mutex);
    if (!g_net) return "";
    return g_net->info.file_name;
}

std::string info_string() {
    std::shared_ptr<const Network> net;
    {
        std::lock_guard<std::mutex> lock(g_net_mutex);
        net = g_net;
    }
    if (!net) return "";
    const double mib = static_cast<double>(net->info.file_size_bytes) / (1024.0 * 1024.0);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << net->info.file_name << " (" << mib << "MiB, ("
        << net->info.primary_dim << ", "
        << net->info.ft_dim << "x2, "
        << net->info.num_heads << "x" << net->info.l1_dim << ", "
        << net->info.num_heads << "x" << net->info.l2_dim << ", "
        << net->info.num_heads << "x" << net->info.l3_dim << ", "
        << net->info.num_heads << "x1))";
    return oss.str();
}

NetworkInfo current_info() {
    std::lock_guard<std::mutex> lock(g_net_mutex);
    if (!g_net) return NetworkInfo{};
    return g_net->info;
}

Score evaluate(const Position& pos) {
    const Network* net = g_net_ptr.load(std::memory_order_acquire);
    if (!net) return SCORE_ZERO;
    const uint64_t k = pos.key();
    const uint32_t gen = g_net_gen.load(std::memory_order_relaxed);
    EvalCacheEntry& e = tl_eval_cache[k & EVAL_CACHE_MASK];
    if (e.key == k && e.gen == gen) {
        return e.score;
    }
    Score sc = evaluate_net(*net, pos);
    e.key = k;
    e.gen = gen;
    e.score = sc;
    return sc;
}

bool trace_buckets(const Position& pos, BucketTrace& out) {
    std::shared_ptr<const Network> net;
    {
        std::lock_guard<std::mutex> lock(g_net_mutex);
        net = g_net;
    }
    if (!net) return false;
    return evaluate_net_all_buckets(*net, pos, out);
}

}
