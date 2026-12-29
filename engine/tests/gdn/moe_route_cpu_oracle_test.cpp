// tests/gdn/moe_route_cpu_oracle_test.cpp - the MoE half of the "MoE x GDN" harness (, ): the top-k
// routing and the weighted combine of the CPU expert path against an FP64 oracle, backend-free.
//
// The CPU backend (ink_cpu_backend.cpp) routes each token with a sigmoid router + bias, keeps the top-k by
// (score, lowest expert id), normalises the KEPT probabilities by their sum and scales by route_scale (8.0,
// kInkRouteScale); the GPU contract (ink_moe_cuda.cuh) is the same.  Then each expert's output is added to the
// token with that weight, in ascending expert-id order (the deterministic scatter-add).  Here:
//
//   * the oracle: the same rule in double (sigmoid in double, exact partial sort by (score, id), FP64 combine);
//   * the CPU rule: a float copy of the backend's loop (the same expressions and order);
//   * checks: the selected sets agree exactly (an id tie is the only place the two could differ, and the
//     tie-break is explicit), the weights agree to float rounding, and the combine agrees with the oracle
//     when the expert outputs are distinct per expert (so the summation order matters and matches).
// It also holds the invariants: weights sum to route_scale, a top-k of every expert, and k = n_expert.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* name) {
    std::printf("%-64s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

constexpr float kRouteScale = 8.0f;   // kInkRouteScale

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uni() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() { return std::sqrt(-2.0 * std::log(std::max(uni(), 1e-300))) * std::cos(6.283185307179586 * uni()); }
};

struct Route {
    std::vector<int> ids;      // selected experts, in selection order (descending score)
    std::vector<float> w;     // the weights the backend combines with
    std::vector<double> w64;  // the oracle's
};

// The CPU backend's loop (ink_cpu_backend.cpp, the MoE sublayer), copied expression for expression.
Route cpu_route(const float* logits, const float* bias, int n_expert, int top_k) {
    Route r;
    std::vector<std::pair<float, int>> sc((size_t) n_expert);
    std::vector<float> probs((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        const float pr = 1.0f / (1.0f + std::exp(-logits[e]));
        probs[(size_t) e] = pr;
        sc[(size_t) e] = {pr + bias[e], e};
    }
    std::partial_sort(sc.begin(), sc.begin() + top_k, sc.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) wsum += probs[(size_t) sc[(size_t) k].second];
    const float inv_w = kRouteScale / (wsum + 1e-20f);
    for (int k = 0; k < top_k; ++k) {
        const int eid = sc[(size_t) k].second;
        r.ids.push_back(eid);
        r.w.push_back(probs[(size_t) eid] * inv_w);
    }
    return r;
}

// The oracle: the same rule in double, sorted exactly over all experts (no partial sort).
Route ref_route(const float* logits, const float* bias, int n_expert, int top_k) {
    Route r;
    std::vector<std::pair<double, int>> sc((size_t) n_expert);
    std::vector<double> probs((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        const double pr = 1.0 / (1.0 + std::exp(-(double) logits[e]));
        probs[(size_t) e] = pr;
        sc[(size_t) e] = {pr + (double) bias[e], e};
    }
    std::sort(sc.begin(), sc.end(),
              [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    double wsum = 0.0;
    for (int k = 0; k < top_k; ++k) wsum += probs[(size_t) sc[(size_t) k].second];
    const double inv_w = 8.0 / (wsum + 1e-20);
    for (int k = 0; k < top_k; ++k) {
        const int eid = sc[(size_t) k].second;
        r.ids.push_back(eid);
        r.w64.push_back(probs[(size_t) eid] * inv_w);
    }
    return r;
}

// The combine: the oracle's (ascending expert id, FP64) and the backend's (the same order, FP32).
std::vector<double> combine64(const Route& r, const std::vector<std::vector<double>>& y, int dim) {
    std::vector<double> out((size_t) dim, 0.0);
    std::vector<int> ord(r.ids.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int) i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return r.ids[(size_t) a] < r.ids[(size_t) b]; });
    for (int i : ord)
        for (int d = 0; d < dim; ++d) out[(size_t) d] += r.w64[(size_t) i] * y[(size_t) r.ids[(size_t) i]][(size_t) d];
    return out;
}
std::vector<float> combine32(const Route& r, const std::vector<std::vector<float>>& y, int dim) {
    std::vector<float> out((size_t) dim, 0.0f);
    std::vector<int> ord(r.ids.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int) i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return r.ids[(size_t) a] < r.ids[(size_t) b]; });
    for (int i : ord)
        for (int d = 0; d < dim; ++d) out[(size_t) d] += y[(size_t) r.ids[(size_t) i]][(size_t) d] * r.w[(size_t) i];
    return out;
}

void case_run(const char* label, int n_expert, int top_k, uint64_t seed, bool tie_bias) {
    Rng rng(seed);
    constexpr int D = 32;
    std::vector<float> logits((size_t) n_expert), bias((size_t) n_expert);
    for (auto& x : logits) x = (float) (1.5 * rng.gauss());
    for (auto& x : bias) x = (float) (0.5 * rng.gauss());
    if (tie_bias) {   // exact ties: the whole bias zero and logits rounded to a few values, so ids decide
        std::fill(bias.begin(), bias.end(), 0.0f);
        for (auto& x : logits) x = std::round(x * 4.0f) / 4.0f;
    }
    const Route cpu = cpu_route(logits.data(), bias.data(), n_expert, top_k);
    const Route ref = ref_route(logits.data(), bias.data(), n_expert, top_k);
    bool same = cpu.ids == ref.ids;
    double wmax = 0.0, wref = 0.0;
    for (int k = 0; k < top_k; ++k) {
        wmax = std::max(wmax, std::fabs((double) cpu.w[(size_t) k] - ref.w64[(size_t) k]));
        wref = std::max(wref, std::fabs(ref.w64[(size_t) k]));
    }
    // distinct per-expert outputs: a combine in another order gives another number
    std::vector<std::vector<float>> y32((size_t) n_expert, std::vector<float>((size_t) D));
    std::vector<std::vector<double>> y64((size_t) n_expert, std::vector<double>((size_t) D));
    for (int e = 0; e < n_expert; ++e)
        for (int d = 0; d < D; ++d) {
            const double v = 1000.0 * std::sin((double) (e * D + d) * 0.7) + (double) e;
            y32[(size_t) e][(size_t) d] = (float) v;
            y64[(size_t) e][(size_t) d] = v;
        }
    const auto c32 = combine32(cpu, y32, D);
    const auto c64 = combine64(ref, y64, D);
    double cmax = 0.0, cref = 0.0;
    for (int d = 0; d < D; ++d) {
        cmax = std::max(cmax, std::fabs((double) c32[(size_t) d] - c64[(size_t) d]));
        cref = std::max(cref, std::fabs(c64[(size_t) d]));
    }
    float wsum = 0.0f;
    for (float w : cpu.w) wsum += w;
    std::printf("%-40s ids %s, w rel %.2e, combine norm %.2e, sum %.4f\n", label, same ? "same" : "DIFFER",
                wmax / std::max(wref, 1e-30), cmax / std::max(cref, 1e-30), (double) wsum);
    check(same, (std::string(label) + ": the selected experts").c_str());
    check(wmax / std::max(wref, 1e-30) < 1e-5, (std::string(label) + ": the weights").c_str());
    check(cmax / std::max(cref, 1e-30) < 1e-5, (std::string(label) + ": the combine").c_str());
    check(std::fabs((double) wsum - 8.0) < 1e-4, (std::string(label) + ": the weights sum to route_scale").c_str());
}

void case_unique() {
    // top_k == n_expert: every expert once, the weights are the full sigmoid softmax-like normalisation
    const int E = 16, K = 16;
    Rng rng(3);
    std::vector<float> logits((size_t) E), bias((size_t) E, 0.0f);
    for (auto& x : logits) x = (float) rng.gauss();
    const Route r = cpu_route(logits.data(), bias.data(), E, K);
    bool all = true;
    std::vector<int> seen((size_t) E, 0);
    for (int e : r.ids) all = all && ++seen[(size_t) e] == 1;
    check(all && r.ids.size() == (size_t) E, "top-k of every expert: each one once");
}

void case_hand() {
    // a hand-checked tie: experts 3 and 5 have the same score, 3 wins (lowest id)
    const int E = 6, K = 2;
    const float logits[E] = {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 2.0f};
    const float bias[E] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const Route r = cpu_route(logits, bias, E, K);
    check(r.ids.size() == 2 && r.ids[0] == 3 && r.ids[1] == 5, "a tie of score keeps both (ids 3 before 5)");
    const float logits2[E] = {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 2.0f};
    const float bias2[E] = {10.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};   // expert 0 now scores 10 + sigmoid(0) and wins
    const Route r2 = cpu_route(logits2, bias2, E, K);
    check(r2.ids[0] == 0, "the bias decides the order");
}

}  // namespace

int main() {
    case_run("8 experts, k 2", 8, 2, 1, false);
    case_run("128 experts, k 8", 128, 8, 2, false);
    case_run("512 experts, k 10 (the model)", 512, 10, 4, false);
    case_run("128 experts, k 8, exact ties", 128, 8, 5, true);
    case_run("512 experts, k 10, exact ties", 512, 10, 6, true);
    case_unique();
    case_hand();
    if (failures) {
        std::printf("moe_route_cpu_oracle_test: %d failed\n", failures);
        return 1;
    }
    std::printf("moe_route_cpu_oracle_test: all checks passed\n");
    return 0;
}
