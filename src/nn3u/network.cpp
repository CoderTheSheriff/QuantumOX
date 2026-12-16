#include "nn3u.h"

#include "accumulator.h"
#include "features/features.h"
#include "layers.h"
#include "nn3u_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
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
#include <limits.h>
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <limits.h>
#include <unistd.h>
#endif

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

namespace QuantumOX::NN3U {

namespace {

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
    int out_in_stride = 0;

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

int32_t evaluate_head(const Network& net,
                      int bucket,
                      const int16_t* ft_vec,
                      int16_t* h1,
                      int16_t* h2,
                      int16_t* h3) {
    const int l1_dim = static_cast<int>(net.info.l1_dim);
    const int l2_dim = static_cast<int>(net.info.l2_dim);
    const int l3_dim = static_cast<int>(net.info.l3_dim);
    const int32_t qa = static_cast<int32_t>(net.info.qa);
    const int32_t qb = static_cast<int32_t>(net.info.qb);

    const int16_t* l1_w = net.l1_weight.ptr + static_cast<size_t>(bucket) * l1_dim * net.l1_in_stride;
    const int32_t* l1_b = net.l1_bias.ptr + static_cast<size_t>(bucket) * l1_dim;
    affine_transform_act(l1_w, l1_b, ft_vec, h1, l1_dim, net.ft_concat, net.l1_in_stride, net.l2_in_stride, qa, qb, net.screlu);

    const int16_t* l2_w = net.l2_weight.ptr + static_cast<size_t>(bucket) * l2_dim * net.l2_in_stride;
    const int32_t* l2_b = net.l2_bias.ptr + static_cast<size_t>(bucket) * l2_dim;
    affine_transform_act(l2_w, l2_b, h1, h2, l2_dim, l1_dim, net.l2_in_stride, net.l3_in_stride, qa, qb, net.screlu);

    const int16_t* l3_w = net.l3_weight.ptr + static_cast<size_t>(bucket) * l3_dim * net.l3_in_stride;
    const int32_t* l3_b = net.l3_bias.ptr + static_cast<size_t>(bucket) * l3_dim;
    affine_transform_act(l3_w, l3_b, h2, h3, l3_dim, l2_dim, net.l3_in_stride, net.out_in_stride, qa, qb, net.screlu);

    if (net.residual_l2_l3 && l3_dim == l2_dim) {
        add_residual_i16(h3, h2, l3_dim);
        for (int i = l3_dim; i < net.out_in_stride; ++i) h3[i] = 0;
    }

    const int16_t* out_w = net.out_weight.ptr + static_cast<size_t>(bucket) * net.out_in_stride;
    const int32_t out_b = net.out_bias.ptr[bucket];
    return affine_output(out_w, h3, l3_dim, net.out_in_stride, out_b);
}

Score raw_to_score(int32_t raw_i32, const NetworkInfo& info) {
    const double q_denom = static_cast<double>(static_cast<int64_t>(info.qa) * static_cast<int64_t>(info.qb));
    const double cb_f = (static_cast<double>(raw_i32) * static_cast<double>(info.out_scale)) / q_denom;
    const long rounded = std::lround(cb_f);
    const Score max_cb = SCORE_WIN_MAX_PLY - 1;
    if (rounded > max_cb) return max_cb;
    if (rounded < -max_cb) return -max_cb;
    return static_cast<Score>(rounded);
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

    int32_t stm_feats[Features::MAX_ACTIVE_FEATURES];
    int32_t nstm_feats[Features::MAX_ACTIVE_FEATURES];
    const int stm_persp = (pos.side_to_move() == PLAYER_X) ? 0 : 1;
    int stm_cnt = 0;
    int nstm_cnt = 0;
    if (gid == 0) {
        Features::extract_both_perspectives_3x3(pos, stm_persp, stm_feats, stm_cnt, nstm_feats, nstm_cnt);
    } else {
        stm_cnt = Features::extract_perspective_features(pos, stm_persp, stm_feats);
        nstm_cnt = Features::extract_perspective_features(pos, 1 - stm_persp, nstm_feats);
    }

    const int ft_dim = static_cast<int>(net.info.ft_dim);
    const int32_t qa = static_cast<int32_t>(net.info.qa);

    constexpr int STACK_FT = DualAccumulator::STACK_FT;
    constexpr int STACK_HIDDEN = 256;

    DualAccumulator acc;
    if (!acc.prepare(ft_dim, net.ft_stride)) return SCORE_ZERO;

    alignas(SIMD_ALIGN) int16_t ft_vec_stack[STACK_FT * 2];
    alignas(SIMD_ALIGN) int16_t h1_stack[STACK_HIDDEN];
    alignas(SIMD_ALIGN) int16_t h2_stack[STACK_HIDDEN];
    alignas(SIMD_ALIGN) int16_t h3_stack[STACK_HIDDEN];

    AlignedBuffer<int16_t> ft_vec_heap;
    AlignedBuffer<int16_t> h1_heap;
    AlignedBuffer<int16_t> h2_heap;
    AlignedBuffer<int16_t> h3_heap;

    int16_t* ft_vec = ft_vec_stack;
    int16_t* h1 = h1_stack;
    int16_t* h2 = h2_stack;
    int16_t* h3 = h3_stack;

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
    if (net.out_in_stride > STACK_HIDDEN) {
        if (!h3_heap.allocate(static_cast<size_t>(net.out_in_stride))) return SCORE_ZERO;
        h3 = h3_heap.ptr;
    }

    acc.refresh(net.ft_weight.ptr, net.ft_bias.ptr, ft_dim, net.ft_stride, net.info.primary_dim, stm_feats, stm_cnt, nstm_feats, nstm_cnt);
    acc.transform(ft_vec, ft_dim, net.ft_concat, net.l1_in_stride, qa, net.screlu, net.use_pairwise);

    const int32_t raw_i32 = evaluate_head(net, gid, ft_vec, h1, h2, h3);
    return raw_to_score(raw_i32, net.info);
}

bool evaluate_net_all_buckets(const Network& net, const Position& pos, BucketTrace& out) {
    const GridSize gs = pos.grid_size();
    const int gid = (gs == GRID_3X3) ? 0 : ((gs == GRID_4X4) ? 1 : 2);
    const int num_heads = static_cast<int>(net.info.num_heads);
    if (num_heads <= 0 || gid >= num_heads) return false;

    int32_t stm_feats[Features::MAX_ACTIVE_FEATURES];
    int32_t nstm_feats[Features::MAX_ACTIVE_FEATURES];
    const int stm_persp = (pos.side_to_move() == PLAYER_X) ? 0 : 1;
    const int stm_cnt = Features::extract_perspective_features(pos, stm_persp, stm_feats);
    const int nstm_cnt = Features::extract_perspective_features(pos, 1 - stm_persp, nstm_feats);

    const int ft_dim = static_cast<int>(net.info.ft_dim);
    const int32_t qa = static_cast<int32_t>(net.info.qa);

    DualAccumulator acc;
    if (!acc.prepare(ft_dim, net.ft_stride)) return false;

    AlignedBuffer<int16_t> ft_vec;
    AlignedBuffer<int16_t> h1;
    AlignedBuffer<int16_t> h2;
    AlignedBuffer<int16_t> h3;

    if (!ft_vec.allocate(static_cast<size_t>(net.l1_in_stride))) return false;
    if (!h1.allocate(static_cast<size_t>(net.l2_in_stride))) return false;
    if (!h2.allocate(static_cast<size_t>(net.l3_in_stride))) return false;
    if (!h3.allocate(static_cast<size_t>(net.out_in_stride))) return false;

    acc.refresh(net.ft_weight.ptr, net.ft_bias.ptr, ft_dim, net.ft_stride, net.info.primary_dim, stm_feats, stm_cnt, nstm_feats, nstm_cnt);
    acc.transform(ft_vec.ptr, ft_dim, net.ft_concat, net.l1_in_stride, qa, net.screlu, net.use_pairwise);

    out.active_bucket = gid;
    out.bucket_internal_stm.resize(static_cast<size_t>(num_heads));
    out.bucket_cb_stm.resize(static_cast<size_t>(num_heads));

    for (int b = 0; b < num_heads; ++b) {
        const int32_t raw_i32 = evaluate_head(net, b, ft_vec.ptr, h1.ptr, h2.ptr, h3.ptr);
        out.bucket_internal_stm[static_cast<size_t>(b)] = raw_i32;
        out.bucket_cb_stm[static_cast<size_t>(b)] = raw_to_score(raw_i32, net.info);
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
    if (net->info.primary_dim != Features::EXPECTED_PRIMARY_DIM) return false;
    if (net->info.ft_dim == 0 || net->info.num_heads < Features::NUM_GRIDS) return false;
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
    net->out_in_stride = static_cast<int>(align_up(net->info.l3_dim, 16));

    size_t off = HEADER_SIZE;
    if (!read_padded_i16_rows(data, off, net->info.primary_dim, net->info.ft_dim, net->ft_stride, net->ft_weight)) return false;
    if (!read_padded_i16_rows(data, off, 1, net->info.ft_dim, net->ft_stride, net->ft_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads * net->info.l1_dim, net->ft_concat, net->l1_in_stride, net->l1_weight)) return false;
    if (!read_i32_block(data, off, static_cast<size_t>(net->info.num_heads) * net->info.l1_dim, net->l1_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads * net->info.l2_dim, net->info.l1_dim, net->l2_in_stride, net->l2_weight)) return false;
    if (!read_i32_block(data, off, static_cast<size_t>(net->info.num_heads) * net->info.l2_dim, net->l2_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads * net->info.l3_dim, net->info.l2_dim, net->l3_in_stride, net->l3_weight)) return false;
    if (!read_i32_block(data, off, static_cast<size_t>(net->info.num_heads) * net->info.l3_dim, net->l3_bias)) return false;
    if (!read_padded_i8_as_i16_rows(data, off, net->info.num_heads, net->info.l3_dim, net->out_in_stride, net->out_weight)) return false;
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

}

bool load_from_memory(const uint8_t* data, size_t size, const std::string& display_name, bool is_embedded) {
    return parse_and_activate(data, size, display_name, is_embedded);
}

bool has_embedded() {
#if defined(NN3U_EMBED_FILE)
    const uintptr_t start_addr = reinterpret_cast<uintptr_t>(g_embedded_nn3u_start);
    const uintptr_t end_addr = reinterpret_cast<uintptr_t>(g_embedded_nn3u_end);
    return end_addr > start_addr && static_cast<size_t>(end_addr - start_addr) >= HEADER_SIZE;
#else
    return false;
#endif
}

bool load_embedded() {
#if defined(NN3U_EMBED_FILE)
    if (!has_embedded()) return false;
    const uintptr_t start_addr = reinterpret_cast<uintptr_t>(g_embedded_nn3u_start);
    const uintptr_t end_addr = reinterpret_cast<uintptr_t>(g_embedded_nn3u_end);
    const size_t sz = static_cast<size_t>(end_addr - start_addr);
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
    std::string url = "https://raw.githubusercontent.com/CoderTheSheriff/nn3u-networks/main/" + name;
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
        out_error = "Failed to download " + name + " from https://github.com/CoderTheSheriff/nn3u-networks/blob/main/" + name;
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