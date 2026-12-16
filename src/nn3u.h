#pragma once

#include "types.h"
#include "utttn.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace QuantumOX::NN3U {

inline constexpr const char* DEFAULT_EVAL_FILE = "4311a617a415f2e1.nn3u";

struct NetworkInfo {
    std::string file_name;
    size_t file_size_bytes = 0;
    uint32_t version = 0;
    uint32_t feature_hash = 0;
    uint32_t flags = 0;
    uint16_t primary_dim = 0;
    uint16_t ft_dim = 0;
    uint16_t num_heads = 0;
    uint16_t l1_dim = 0;
    uint16_t l2_dim = 0;
    uint16_t l3_dim = 0;
    uint32_t qa = 0;
    uint32_t qb = 0;
    uint32_t out_scale = 0;
    std::string arch_hash;
    std::string payload_sha256_prefix;
    bool embedded = false;
};

struct BucketTrace {
    int active_bucket = 0;
    std::vector<int32_t> bucket_internal_stm;
    std::vector<Score> bucket_cb_stm;
    int32_t active_internal_stm = 0;
    Score active_cb_stm = SCORE_ZERO;
};

bool load(const std::string& path);
bool load_from_memory(const uint8_t* data, size_t size, const std::string& display_name, bool is_embedded = false);
bool load_embedded();
bool load_default();
bool download_and_load(const std::string& network_spec, std::string& out_error);
void unload();
bool is_loaded();
bool has_embedded();
std::string loaded_filename();
std::string info_string();
NetworkInfo current_info();
Score evaluate(const Position& pos);
bool trace_buckets(const Position& pos, BucketTrace& out);

}
