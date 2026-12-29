// tests/gdn/fa_prompt_cpu_oracle_test.cpp - the PROMPT FlashAttention path against an FP64 oracle.
//
//    (), groups 9/16: the prompt FA (native_flash_attn_short_step: Q24x256 / KV2x256, GQA 12:1, a
//   padded KV length, an optional additive mask, online softmax with a warp-level running max and sum, and
//   the FP16 K/V).  Host-only, no GPU headers: the oracle is a plain double-precision softmax attention
//   and the candidate is a float32 replay of the kernel's arithmetic (score = dot(q,k) * scale, online
//   max/sum rescale per tile, P in fp16, V in fp16, accumulation in float), so a wrong scale, a wrong GQA
//   mapping, a wrong mask sign or a missing rescale shows up as an error against the oracle.
//
// The tolerance is the kernel's own: the FP16 P and V and the 256-term float accumulation.  The test also
// checks that the oracle discriminates (a scaled score changes the result by far more than the tolerance).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

// IEEE binary16 -> float, host side (the kernel's K/V and P are half).
static float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = sign;
        else {
            uint32_t ee = 127 - 15 + 1, mm = m;
            while (!(mm & 0x400)) { mm <<= 1; --ee; }
            out = sign | (ee << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) out = sign | 0x7f800000u | (m << 13);
    else out = sign | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}
static uint16_t float_to_half(float f) {   // round to nearest even, enough for the test fixtures
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) ++h;   // ties to even
    return (uint16_t) h;
}

constexpr int D = 256, HQ = 24, HKV = 2, GQA = HQ / HKV;
constexpr float SCALE = 0.0625f;

// The oracle: double-precision softmax attention over the padded length, NEOX-free (plain dot), the mask
// added to the score where the cell is valid.
static void oracle(const std::vector<float>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                   const std::vector<uint16_t>* mask, int width, int padded, std::vector<double>& out) {
    out.assign((size_t) HQ * D, 0.0);
    for (int h = 0; h < HQ; ++h) {
        const int kv = h / GQA;
        std::vector<double> score(padded, 0.0);
        double mx = -INFINITY;
        for (int cell = 0; cell < padded; ++cell) {
            double dot = 0.0;
            for (int i = 0; i < D; ++i)
                dot += (double) q[(size_t) h * D + i] * (double) half_to_float(k[((size_t) cell * HKV + kv) * D + i]);
            double s = cell < width ? dot * (double) SCALE : -INFINITY;
            if (cell < width && mask) s += (double) half_to_float((*mask)[cell]);
            score[cell] = s;
            mx = std::max(mx, s);
        }
        double sum = 0.0;
        for (int cell = 0; cell < padded; ++cell) { score[cell] = std::exp(score[cell] - mx); sum += score[cell]; }
        for (int i = 0; i < D; ++i) {
            double acc = 0.0;
            for (int cell = 0; cell < padded; ++cell)
                acc += score[cell] * (double) half_to_float(v[((size_t) cell * HKV + kv) * D + i]);
            out[(size_t) h * D + i] = acc / sum;
        }
    }
}

// The candidate: the kernel's arithmetic in float32 - score in fp32, the online max/sum with a per-tile
// rescale, P rounded to fp16, V fp16, the accumulator in float, the final division by the sum.
static void candidate(const std::vector<float>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
                      const std::vector<uint16_t>* mask, int width, int padded, std::vector<float>& out) {
    out.assign((size_t) HQ * D, 0.0f);
    for (int h = 0; h < HQ; ++h) {
        const int kv = h / GQA;
        float mx = -INFINITY, sum = 0.0f;
        std::vector<float> acc(D, 0.0f);
        for (int cell = 0; cell < padded; ++cell) {
            float dot = 0.0f;
            for (int i = 0; i < D; ++i)
                dot += q[(size_t) h * D + i] * half_to_float(k[((size_t) cell * HKV + kv) * D + i]);
            float s = cell < width ? dot * SCALE : -INFINITY;
            if (cell < width && mask) s += half_to_float((*mask)[cell]);
            const float nm = std::max(mx, s);
            const float rescale = std::exp(mx - nm);
            mx = nm;
            const float p = half_to_float(float_to_half(std::exp(s - mx)));
            sum = sum * rescale + p;
            for (int i = 0; i < D; ++i)
                acc[i] = std::fma(half_to_float(v[((size_t) cell * HKV + kv) * D + i]), p, acc[i] * rescale);
        }
        for (int i = 0; i < D; ++i) out[(size_t) h * D + i] = acc[i] / sum;
    }
}

struct Stat { double max_abs = 0, ref_max = 0, sq = 0, sq_ref = 0; void add(double a, double b) {
    const double d = std::fabs(a - b); max_abs = std::max(max_abs, d); ref_max = std::max(ref_max, std::fabs(b));
    sq += d * d; sq_ref += b * b; } double rel_l2() const { return std::sqrt(sq) / std::max(std::sqrt(sq_ref), 1e-30); } };

int main() {
    uint64_t seed = 0xF6FA;
    auto rnd = [&] { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (float) ((int32_t) (seed >> 40) % 2001 - 1000) / 1000.0f; };
    const int width = 251, padded = 256;   // a non-multiple-of-4 width: the invalid tail must be excluded
    std::vector<float> q((size_t) HQ * D);
    std::vector<uint16_t> k((size_t) padded * HKV * D), v((size_t) padded * HKV * D), mask((size_t) padded);
    for (auto& x : q) x = rnd();
    for (auto& x : k) x = float_to_half(rnd());
    for (auto& x : v) x = float_to_half(rnd());
    for (int c = 0; c < padded; ++c) mask[c] = float_to_half(c % 7 == 0 ? -3.0f : 0.5f * (float) (c % 5));

    std::vector<double> ref;
    std::vector<float> got;
    oracle(q, k, v, &mask, width, padded, ref);
    candidate(q, k, v, &mask, width, padded, got);
    Stat st;
    for (size_t i = 0; i < ref.size(); ++i) st.add(got[i], ref[i]);
    std::printf("FA prompt (masked, width %d/%d): max_abs %.3e norm_max %.3e rel_L2 %.3e\n", width, padded, st.max_abs,
                st.max_abs / std::max(st.ref_max, 1e-30), st.rel_l2());
    CHECK(st.rel_l2() < 2e-3);   // fp16 P/V and the 256-term float accumulation

    // the oracle discriminates: a wrong scale moves the result far beyond the tolerance
    std::vector<double> wrong;
    {
        std::vector<float> q2 = q;
        for (auto& x : q2) x *= 1.05f;
        oracle(q2, k, v, &mask, width, padded, wrong);
    }
    double dmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) dmax = std::max(dmax, std::fabs(wrong[i] - ref[i]));
    std::printf("discriminating check: a 5%% score change moves the output by %.3e\n", dmax);
    CHECK(dmax > 10 * st.max_abs);

    if (fails) { std::printf("fa_prompt_cpu_oracle_test: %d FAILED\n", fails); return 1; }
    std::printf("fa_prompt_cpu_oracle_test: all checks passed\n");
    return 0;
}
