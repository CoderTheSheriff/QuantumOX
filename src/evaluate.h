#pragma once

#include "types.h"
#include "utttn.h"

#include <string>

namespace QuantumOX::Eval {

struct EvalResult {
    Score score;
    double expected;
    double k_factor;
    int wins;
    int draws;
    int losses;
    int rollouts;
};

void init();

double get_k(GridSize gs);
double calibrate_k(GridSize gs, int sample_positions = 256, int rollouts_per_pos = 128);

double clamp_expected(double e);
Score expected_to_cb(double e, GridSize gs);

Score scale_nn3u(const Position& pos, Score raw_cb);
Score evaluate(const Position& pos, int rollouts = 64);
EvalResult evaluate_detailed(const Position& pos, int rollouts = 256);
std::string trace(const Position& pos, int rollouts = 512);

}
