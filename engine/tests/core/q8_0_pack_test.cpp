// tests/core/q8_0_pack_test.cpp - the invariant behind NativeDense's Q8_0 label (, ).
//
// NativeDense serves a pack's BF16 projection as Q8_0 (native_dense.cpp, the  branch): it CONVERTS the
// 2 B/value BF16 row into 34 B-per-32-value Q8_0 blocks and labels it type 8.  The label is only honest if the
// payload really is Q8_0, and the arithmetic alone can tell: a BF16 row is 2048 B where Q8_0 is 1088 B at
// [256, 4].  This test holds both halves of that:
//
//   1. the packing is Q8_0 - block layout, block count, and the dequantized values within half a step of the
//      source (a conversion), and
//   2. the SAME bytes read as BF16 are far outside that tolerance (the -style reinterpretation, the
//      "caminho A" of the  study, which no engine path does) - so the tolerance distinguishes
//      CONVERTED from REINTERPRETED instead of accepting both.
//
// Host only: no CUDA, no device, always runs.

#include "strata/core/q8_0_pack.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint16_t bf16_of(float f) {   // round to nearest even, as ggml's fp32_to_bf16 does for these values
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float f32_of_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, out;
    if (e == 0) {
        if (m == 0) out = sign;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            out = sign | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) out = sign | 0x7f800000u | (m << 13);
    else out = sign | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

// One Q8_0 block back to f32: fp16 scale from the first two bytes, 32 int8 codes after it.
void dequant_block(const uint8_t* b, float* out) {
    uint16_t h;
    std::memcpy(&h, b, 2);
    const float d = half_to_float(h);
    for (int j = 0; j < 32; ++j) out[j] = d * (float) (int8_t) b[2 + j];
}

}  // namespace

int main() {
    constexpr int64_t NE0 = 256, NE1 = 4;
    const uint64_t n = (uint64_t) NE0 * NE1;

    // The pack's BF16 row: every value bf16(0.5) - a scale any correct Q8_0 conversion reproduces exactly.
    std::vector<uint16_t> bf16(n, bf16_of(0.5f));
    // and a varied row: a second case where the values are not all equal (the tolerance is not trivially met)
    for (uint64_t i = 0; i < n; ++i) bf16[i] = bf16_of(0.5f + 0.25f * (float) ((i * 37) % 11) / 10.0f - 0.1f);
    std::vector<uint16_t> uniform(n, bf16_of(0.5f));

    std::printf("1. the Q8_0 geometry of the label\n");
    {
        const uint64_t q8 = strata::core::q8_0_bytes(NE0, NE1);
        check(q8 == 1088, "q8_0_bytes(256, 4) is 1088 (256/32 blocks of 34 B x 4 rows)");
        check(q8 != n * 2, "and it is NOT the BF16 size 2048: the two can never be equal");
        check(strata::core::q8_0_payload(NE0, NE1, q8), "a Q8_0-sized payload passes the guard");
        check(!strata::core::q8_0_payload(NE0, NE1, n * 2), "a raw BF16 payload (2048 B) is refused by arithmetic");
        check(!strata::core::q8_0_payload(NE0, NE1, q8 - 2), "a truncated payload is refused");
        check(!strata::core::q8_0_payload(250, NE1, 250 / 32 * 34 * NE1), "ne0 not a multiple of 32 is refused");
        check(!strata::core::q8_0_payload(0, NE1, 0) && !strata::core::q8_0_payload(NE0, 0, 0), "empty shapes are refused");
        // a real projection's numbers, as the  study gives them
        check(!strata::core::q8_0_payload(2560, 8192, 2560ull * 8192 * 2) &&
                  strata::core::q8_0_bytes(2560, 8192) == 2560 / 32 * 34 * 8192ull,
              "a real 2560x8192 BF16 row (41.9 MB) is refused; its Q8_0 form is 22.3 MB");
    }

    std::printf("2. the conversion is Q8_0, and near the source (a conversion, not a reinterpretation)\n");
    for (int c = 0; c < 2; ++c) {
        const std::vector<uint16_t>& src = c == 0 ? uniform : bf16;
        const std::vector<uint8_t> q8 = strata::core::q8_0_of_bf16(src.data(), n);
        check(q8.size() == strata::core::q8_0_bytes(NE0, NE1), c ? "varied row: the payload is exactly 1088 B"
                                                                : "uniform row: the payload is exactly 1088 B");
        double worst_ratio = 0.0;
        for (uint64_t b = 0; b < n / 32; ++b) {
            float v[32];
            dequant_block(q8.data() + b * 34, v);
            double amax = 0.0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs((double) f32_of_bf16(src[b * 32 + j])));
            const double d_exact = amax / 127.0;
            // the bound a correct Q8_0 conversion meets: half the exact step for the code's rounding, plus the
            // fp16 scale's own relative error (2^-11) on the largest value it scales
            const double bound = 0.5 * d_exact + amax * (1.0 / 2048.0);
            for (int j = 0; j < 32; ++j) {
                const double ref = (double) f32_of_bf16(src[b * 32 + j]);
                worst_ratio = std::max(worst_ratio, std::fabs((double) v[j] - ref) / bound);
            }
        }
        check(worst_ratio <= 1.0001, c ? "varied row: max_abs_err within half a step + the fp16 scale error"
                                      : "uniform row: max_abs_err within half a step + the fp16 scale error");
        std::printf("      worst is %.4f of the bound\n", worst_ratio);
    }

    std::printf("3. the negative control: the BF16 bytes read AS Q8_0 are far outside that tolerance\n");
    {
        // the "caminho A" of the  study: take the BF16 payload and interpret it with the Q8_0 block
        // semantics.  It must fail by a wide margin, or the tolerance of check 2 proves nothing.
        char raw[2048];
        std::memcpy(raw, uniform.data(), n * 2);
        double worst = 0.0, scale = 0.0, half_step = 0.0;
        for (uint64_t b = 0; b < n / 32; ++b) {
            float v[32];
            dequant_block((const uint8_t*) raw + b * 34, v);   // 34 B of what are really 68 B of BF16
            for (int j = 0; j < 32; ++j) {
                const double ref = (double) f32_of_bf16(uniform[b * 32 + j]);
                worst = std::max(worst, std::fabs((double) v[j] - ref));
                scale = std::max(scale, std::fabs(ref));
            }
        }
        half_step = scale / 127.0 * 0.5;
        check(worst > 100.0 * half_step, "reading BF16 as Q8_0 is more than 100x the half step");
        std::printf("      worst %.6g vs half step %.6g (%.0fx)\n", worst, half_step, worst / half_step);
    }

    std::printf(g_fail ? "q8_0_pack_test: %d FAILED\n" : "q8_0_pack_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
