// moe_fused_v2_test: CPU/host contract test of the opt-in v2 fused prompt-expert port
// (include/strata/prefill/moe_fused_v2.hpp, Basalt a9e0d93's v2_kernel / v2_dec / launch_v2 slice:
// IQ3_XXS gate/up + IQ4_NL down).  Covers env activation, pair / geometry / grid / counter dispatch,
// IQ3_XXS and IQ4_NL decode against an independent GGUF reference, and the full gate/up -> SwiGLU -> int8 H
// -> down host oracle against an FP64 reference.  No GPU required; sm_86 kernel execution and KLD/parity
// against the v1 native_kernel are PENDENTE_GPU.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include "strata/prefill/moe_fused_v2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::prefill::moe_v2;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL: %s\n", what); }
}

static uint64_t g_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
    g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (g_state >> 32);
}
static uint8_t rnd8() { return (uint8_t) rnd(); }
static uint16_t half_from_float(float f) {
    uint32_t u; std::memcpy(&u, &f, sizeof u);
    const uint32_t s = (u >> 16) & 0x8000u, e = (u >> 23) & 0xFFu, m = u & 0x7FFFFFu;
    if (e == 0) return (uint16_t) s;
    const int ne = (int) e - 127 + 15;
    if (ne >= 31) return (uint16_t) (s | 0x7C00u);
    if (ne <= 0) return (uint16_t) s;
    return (uint16_t) (s | ((uint32_t) ne << 10) | (m >> 13));
}

// Independent FP32 decode of a GGUF IQ3_XXS 256-value super-block (ggml-quants.c formula, written straight
// from the block layout rather than the kernel's byte_perm / popc trick).
static void ref_iq3xxs(const uint8_t* raw, const uint32_t* grid, float out[256]) {
    const float d = half_bits_to_float(load_le16(raw));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t w2 = load_le32(raw + 66 + 4 * ib);
        const float dw = d * 0.25f * (float) (2 * (w2 >> 28) + 1);
        for (int j = 0; j < 32; ++j) {
            const uint32_t half = j >> 4, t = (j >> 2) & 3, k = j & 3, l = t >> 1, hn = t & 1;
            const uint32_t idx = raw[2 + 8 * ib + 4 * half + t];
            const uint32_t s7 = (w2 >> (7 * l + 14 * half)) & 127u;
            uint32_t v = s7, parity = 0;
            while (v) { parity ^= 1u; v &= v - 1u; }
            const uint32_t nib = ((s7 >> (4 * hn)) & 15u) | ((parity & hn) << 3);
            const int b = (int) ((grid[idx] >> (8 * k)) & 0xFFu);
            out[32 * ib + j] = dw * (float) (((nib >> k) & 1u) ? -b : b);
        }
    }
}
// Independent decode of four GGUF IQ4_NL 32-value blocks (128 values).
static void ref_iq4nl(const uint8_t* raw, const int8_t* kv, float out[128]) {
    for (int ib = 0; ib < 4; ++ib) {
        const uint8_t* b = raw + 18 * ib;
        const float d = half_bits_to_float(load_le16(b));
        for (int j = 0; j < 16; ++j) {
            out[32 * ib + j] = d * (float) kv[b[2 + j] & 15];
            out[32 * ib + 16 + j] = d * (float) kv[b[2 + j] >> 4];
        }
    }
}

static void check_activation_and_dispatch() {
    expect(!enabled_from(nullptr), "env unset -> off");
    expect(!enabled_from(""), "env empty -> off");
    expect(!enabled_from("0"), "env 0 -> off");
    expect(!enabled_from("true"), "env true -> off");
    expect(enabled_from("10"), "env 10 -> on (Strata v[0]=='1' convention)");
    expect(enabled_from("1"), "env 1 -> on");
    expect(covers(kTypeIQ3XXS, kTypeIQ4NL), "slice pair covered");
    expect(!covers(kTypeIQ3XXS, kTypeIQ4NL - 1), "other down not covered");
    expect(!covers(kTypeIQ3XXS + 3, kTypeIQ4NL), "other gate/up not covered");
    expect(mode(false, kTypeIQ3XXS, kTypeIQ4NL) == Mode::kV1, "flag off -> v1");
    expect(mode(true, kTypeIQ3XXS, kTypeIQ4NL) == Mode::kV2, "flag on + slice -> v2");
    expect(mode(true, 21 /* IQ3_S */, kTypeIQ4NL) == Mode::kV1, "flag on + other pair -> v1");
    expect(kCountersPerLaunch == 2, "two counters per launch");
    expect(PlanGU::nc == 20 && PlanGU::rb == 98 && PlanGU::cpr == 2 && PlanGU::nu == 10 && PlanGU::nfb == 5,
           "GU plan geometry");
    expect(PlanGU::cg == 16 && PlanGU::slot == 112 && PlanGU::np == 7 && PlanGU::act_ld == 3200,
           "GU staging geometry");
    expect(PlanGU::act == 20480 && PlanGU::off_raw == 40960 && PlanGU::rawbuf == 28672 &&
           PlanGU::off_srow == 98304 && PlanGU::off_grid == 98816 && PlanGU::gsm == 1024 &&
           PlanGU::off_misc == 99840 && PlanGU::smem == 99856, "GU shared memory layout");
    expect(PlanDown::nc == 5 && PlanDown::rb == 72 && PlanDown::cpr == 1 && PlanDown::nu == 5 && PlanDown::nfb == 10,
           "down plan geometry");
    expect(PlanDown::act_ld == 800 && PlanDown::gsm == 0 && PlanDown::smem == 98832, "down shared memory layout");
    expect(grid_for(1000, PlanGU::nfb, 40, 2) == 80, "grid clamped to sms * occ");
    expect(grid_for(3, PlanGU::nfb, 40, 1) == 15, "grid follows tiles * nfb");
    expect(item_first_tile(0, 0) && item_first_tile(128, 0) && !item_first_tile(64, 0),
           "item first-tile rule");
    expect(item_rows(0, 0, 50) == 50 && item_rows(0, 0, 200) == 128 && item_rows(128, 0, 200) == 72,
           "item row count");
    expect(half_bits_to_float(0x3C00u) == 1.0f && half_bits_to_float(0xC000u) == -2.0f &&
           half_bits_to_float(0x0001u) == std::ldexp(1.0f, -24) && half_bits_to_float(0x0000u) == 0.0f &&
           half_bits_to_float(0x7BFFu) == 65504.0f, "half decode");
    expect(ksign_nib(0, 0) == 0 && ksign_nib(0, 1) == 0 && ksign_nib(0x55u, 0) == 0x05u &&
           ksign_nib(0x55u, 1) == 0x05u && ksign_nib(0x01u, 1) == 0x08u, "ksign_nib parity");
    const uint32_t sw = signed4(0x04030201u, 0b0101u);
    expect(byte_at(sw, 0) == -1 && byte_at(sw, 1) == 2 && byte_at(sw, 2) == -3 && byte_at(sw, 3) == 4,
           "signed4 byte signs");
}

static void check_decoders() {
    uint8_t raw[98];
    for (int i = 0; i < 98; ++i) raw[i] = rnd8();
    const uint16_t d3 = half_from_float(0.75f);
    std::memcpy(raw, &d3, 2);
    float ref[256];
    ref_iq3xxs(raw, iq3xxs_grid, ref);
    uint8_t slot[112] = {};
    std::memcpy(slot, raw, 98);
    for (int ib = 0; ib < 8; ++ib) {
        int8_t q[32];
        float dw = 0.0f;
        decode_iq3xxs(slot, ib, iq3xxs_grid, q, dw);
        const uint32_t w2 = load_le32(raw + 66 + 4 * ib);
        const float want_dw = half_bits_to_float(load_le16(raw)) * 0.25f * (float) (2 * (w2 >> 28) + 1);
        expect(dw == want_dw, "IQ3_XXS scale");
        for (int j = 0; j < 32; ++j) expect((float) q[j] * dw == ref[32 * ib + j], "IQ3_XXS code");
    }
    uint8_t b4[72];
    for (int i = 0; i < (int) sizeof b4; ++i) b4[i] = rnd8();
    for (int b = 0; b < 4; ++b) {
        const uint16_t d = half_from_float(0.1f + 0.01f * b);
        std::memcpy(b4 + 18 * b, &d, 2);
    }
    float r4[128];
    ref_iq4nl(b4, kvalues_iq4nl, r4);
    for (int ib = 0; ib < 4; ++ib) {
        int8_t q[32];
        float dw = 0.0f;
        decode_iq4nl(b4, ib, kvalues_iq4nl, q, dw);
        expect(dw == half_bits_to_float(load_le16(b4 + 18 * ib)), "IQ4_NL scale");
        for (int j = 0; j < 32; ++j) expect((float) q[j] * dw == r4[32 * ib + j], "IQ4_NL code");
    }
    for (int t = 0; t < 100; ++t) {
        const uint32_t q4 = rnd();
        uint32_t lo = 0, hi = 0;
        table16(q4, kvalues_iq4nl, lo, hi);
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            ok = ok && byte_at(lo, i) == kvalues_iq4nl[(q4 >> (8 * i)) & 15];
            ok = ok && byte_at(hi, i) == kvalues_iq4nl[(q4 >> (8 * i + 4)) & 15];
        }
        expect(ok, "table16 nibble lookup");
    }
}

static void fill_act(uint8_t* row, int n_ab) {
    for (int ab = 0; ab < n_ab; ++ab) {
        uint8_t* p = row + ab * kAB;
        for (int j = 0; j < 64; ++j) p[j] = (uint8_t) ((int) rnd8() % 64);
        const uint16_t d0 = half_from_float(0.01f + 0.04f * ((float) rnd() / 4294967295.0f));
        const uint16_t d1 = half_from_float(0.01f + 0.04f * ((float) rnd() / 4294967295.0f));
        std::memcpy(p + 64, &d0, 2);
        std::memcpy(p + 68, &d1, 2);
    }
}
static float chunk_scale(const uint8_t* ar, int j) {
    const uint8_t* ab = ar + (j / 2) * kAB;
    return half_bits_to_float(load_le16(ab + 64 + 4 * (j & 1)));
}
static double ref_chunk(const uint8_t* ar, const float* wv, int woff) {
    double s = 0.0;
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 32; ++k)
            s += (double) wv[woff + 32 * j + k] * (int8_t) ar[32 * j + k] * (double) chunk_scale(ar, j);
    return s;
}

// End-to-end slice: 3 routed rows, 256 GU weight rows (128 features' gate + up), 256 down weight rows.
// Raw units are placed at varying 2-byte alignments to exercise cp.async's misaligned 16-byte window staging.
static void check_oracle_end_to_end() {
    constexpr int kRows = 3, kTokens = 8, kGuRows = 1280, kDownRows = 256;
    constexpr int kFeatures = 640;                  // n_ff: 2 * 640 gate/up rows, 640 H values
    constexpr int kGuUnits = 10, kDownUnits = 5;   // 2560 / 256 (IQ3_XXS super-blocks), 640 / 128 (IQ4_NL units)
    const int32_t srow[kRows] = {2, 0, 5};
    const int32_t down_srow[kRows] = {0, 1, 2};

    std::vector<uint8_t> xa((size_t) kTokens * PlanGU::act_ld);
    for (int tok = 0; tok < kTokens; ++tok) fill_act(xa.data() + (size_t) tok * PlanGU::act_ld, 40);

    std::vector<uint8_t> gu_raw((size_t) kGuRows * kGuUnits * (PlanGU::rb + 16));
    std::vector<const uint8_t*> gu_ptr((size_t) kGuRows * kGuUnits);
    for (int w = 0; w < kGuRows; ++w)
        for (int u = 0; u < kGuUnits; ++u) {
            uint8_t* p = gu_raw.data() + ((size_t) w * kGuUnits + u) * (PlanGU::rb + 16) + 2 * (rnd() & 7);
            for (int i = 0; i < PlanGU::rb; ++i) p[i] = rnd8();
            const uint16_t d = half_from_float(0.005f + 0.02f * ((float) rnd() / 4294967295.0f));
            std::memcpy(p, &d, 2);
            gu_ptr[(size_t) w * kGuUnits + u] = p;
        }
    std::vector<uint8_t> dn_raw((size_t) kDownRows * kDownUnits * (PlanDown::rb + 16));
    std::vector<const uint8_t*> dn_ptr((size_t) kDownRows * kDownUnits);
    for (int w = 0; w < kDownRows; ++w)
        for (int u = 0; u < kDownUnits; ++u) {
            uint8_t* p = dn_raw.data() + ((size_t) w * kDownUnits + u) * (PlanDown::rb + 16) + 2 * (rnd() & 7);
            for (int i = 0; i < PlanDown::rb; ++i) p[i] = rnd8();
            for (int b = 0; b < 4; ++b) {
                const uint16_t d = half_from_float(0.005f + 0.02f * ((float) rnd() / 4294967295.0f));
                std::memcpy(p + 18 * b, &d, 2);
            }
            dn_ptr[(size_t) w * kDownUnits + u] = p;
        }

    // gate/up: v2 oracle vs FP64 reference, both accumulated over the 20 chunks of K = 2560
    std::vector<float> gu((size_t) kGuRows * kRows, 0.0f), gu_ref((size_t) kGuRows * kRows, 0.0f);
    for (int c = 0; c < PlanGU::nc; ++c) {
        const int u = c / PlanGU::cpr;
        std::vector<uint8_t> run((size_t) kGuRows * PlanGU::rb);
        std::vector<uint32_t> mis(kGuRows);
        for (int w = 0; w < kGuRows; ++w) {
            const uint8_t* p = gu_ptr[(size_t) w * kGuUnits + u];
            std::memcpy(run.data() + (size_t) w * PlanGU::rb, p, PlanGU::rb);
            mis[w] = (uint32_t) (uintptr_t) p & (PlanGU::cg - 1u);
        }
        std::vector<float> chunk_acc((size_t) kGuRows * kRows);
        oracle_chunk<kTypeIQ3XXS, true, 2560>(xa.data(), srow, kRows, c, run.data(), mis.data(), kGuRows,
                                              PlanGU::rb, PlanGU::slot, PlanGU::cg, iq3xxs_grid, nullptr,
                                              chunk_acc.data());
        for (size_t i = 0; i < gu.size(); ++i) gu[i] += chunk_acc[i];
        for (int w = 0; w < kGuRows; ++w) {
            float wv[256];
            ref_iq3xxs(run.data() + (size_t) w * PlanGU::rb, iq3xxs_grid, wv);
            for (int r = 0; r < kRows; ++r) {
                const uint8_t* ar = xa.data() + (size_t) srow[r] * PlanGU::act_ld + (size_t) (2 * c) * kAB;
                gu_ref[(size_t) w * kRows + r] += (float) ref_chunk(ar, wv, 128 * (c & 1));
            }
        }
    }
    float gu_err = 0.0f, gu_scale = 1.0f;
    for (size_t i = 0; i < gu.size(); ++i) {
        gu_err = std::max(gu_err, std::abs(gu[i] - gu_ref[i]));
        gu_scale = std::max(gu_scale, std::abs(gu_ref[i]));
    }
    expect(gu_err <= 5e-5f * gu_scale, "IQ3_XXS gate/up oracle vs FP64 reference");
    std::printf("  IQ3_XXS gate/up: max |err| = %g (scale %g, tol %g)\n", gu_err, gu_scale, 5e-5f * gu_scale);
    std::fflush(stdout);

    // SwiGLU + int8 H quantization (v2_kernel's GU epilogue), one H AB row per routed row
    std::vector<uint8_t> ha((size_t) kRows * PlanDown::act_ld, 0);
    for (int r = 0; r < kRows; ++r) {
        uint8_t* hr = ha.data() + (size_t) r * PlanDown::act_ld;
        for (int blk = 0; blk < 10; ++blk) {
            uint8_t* ab = hr + (size_t) blk * kAB;
            float hs[32];
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const int feature = 32 * blk + j;
                const float g = gu[(size_t) feature * kRows + r];
                const float u = gu[(size_t) (kFeatures + feature) * kRows + r];
                hs[j] = (g / (1.0f + std::exp(-g))) * u;
                am = std::max(am, std::abs(hs[j]));
            }
            const float inv = am > 0.0f ? 127.0f / am : 0.0f;
            for (int j = 0; j < 32; ++j)
                ab[j] = (uint8_t) (int8_t) std::max(-127, std::min(127, (int) std::lround(hs[j] * inv)));
            const uint16_t d = half_from_float(am / 127.0f);
            std::memcpy(ab + 64, &d, 2);
            std::memcpy(ab + 68, &d, 2);
        }
    }

    // down: v2 oracle vs FP64 reference of decoded IQ4_NL weights x the quantized H
    std::vector<float> dm((size_t) kDownRows * kRows, 0.0f), dm_ref((size_t) kDownRows * kRows, 0.0f);
    for (int c = 0; c < PlanDown::nc; ++c) {
        std::vector<uint8_t> run((size_t) kDownRows * PlanDown::rb);
        std::vector<uint32_t> mis(kDownRows);
        for (int w = 0; w < kDownRows; ++w) {
            const uint8_t* p = dn_ptr[(size_t) w * kDownUnits + c];
            std::memcpy(run.data() + (size_t) w * PlanDown::rb, p, PlanDown::rb);
            mis[w] = (uint32_t) (uintptr_t) p & (PlanDown::cg - 1u);
        }
        std::vector<float> chunk_acc((size_t) kDownRows * kRows);
        oracle_chunk<kTypeIQ4NL, false, 640>(ha.data(), down_srow, kRows, c, run.data(), mis.data(), kDownRows,
                                             PlanDown::rb, PlanDown::slot, PlanDown::cg, nullptr, kvalues_iq4nl,
                                             chunk_acc.data());
        for (size_t i = 0; i < dm.size(); ++i) dm[i] += chunk_acc[i];
        for (int w = 0; w < kDownRows; ++w) {
            float wv[128];
            ref_iq4nl(run.data() + (size_t) w * PlanDown::rb, kvalues_iq4nl, wv);
            for (int r = 0; r < kRows; ++r) {
                const uint8_t* ar = ha.data() + (size_t) r * PlanDown::act_ld + (size_t) (2 * c) * kAB;
                dm_ref[(size_t) w * kRows + r] += (float) ref_chunk(ar, wv, 0);
            }
        }
    }
    float dm_err = 0.0f, dm_scale = 1.0f;
    for (size_t i = 0; i < dm.size(); ++i) {
        dm_err = std::max(dm_err, std::abs(dm[i] - dm_ref[i]));
        dm_scale = std::max(dm_scale, std::abs(dm_ref[i]));
    }
    expect(dm_err <= 5e-5f * dm_scale, "IQ4_NL down oracle vs FP64 reference");
    std::printf("  IQ4_NL down:     max |err| = %g (scale %g)\n", dm_err, dm_scale);

    // accumulation order: v2's fma(fma(MAGIC + dot, dw, -MAGICF * dw), dx, acc) cancels the mma's MAGIC bias;
    // against the naive (dw * dx) * dot it differs by at most a few ULPs of MAGICF * dw * dx.
    float max_ulps = 0.0f;
    for (int i = 0; i < 1000; ++i) {
        const int dot = (int) (rnd() % 20000) - 10000;
        const float dw = 0.001f + 0.01f * ((float) rnd() / 4294967295.0f);
        const float dx = 0.01f + 0.04f * ((float) rnd() / 4294967295.0f);
        const float a = v2_accumulate(dot + kMagic, dw, dx, 0.0f);
        const float b = (dot * dw) * dx;
        const float ulp = std::ldexp(1.0f, std::ilogb(kMagicF * dw) - 23) * dx;
        max_ulps = std::max(max_ulps, std::abs(a - b) / ulp);
    }
    expect(max_ulps <= 4.0f, "v2 fma order within FP32 ULPs of the MAGIC bias");
}

int main() {
    //  : proof-of-path marker is emitted once with the opt-in on, silent on later launches.
    FILE* f = std::tmpfile();
    expect(f != nullptr, "tmpfile for marker capture");
    if (f) {
        report_launch_once(f);
        report_launch_once(f);
        std::rewind(f);
        char line[512] = {};
        expect(std::fgets(line, sizeof line, f) != nullptr, "moe_fused_v2 marker line written");
        expect(std::strstr(line, "strata pf: moe_fused_v2=1") != nullptr &&
               std::strstr(line, "moe_fused_v2") != nullptr, "moe_fused_v2 marker names the opt-in");
        expect(std::fgets(line, sizeof line, f) == nullptr, "moe_fused_v2 marker emitted only once");
        std::fclose(f);
    }
    check_activation_and_dispatch();
    check_decoders();
    check_oracle_end_to_end();
    if (g_fail) {
        std::fprintf(stderr, "moe_fused_v2_test: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("moe_fused_v2_test: OK (activation, dispatch, IQ3_XXS/IQ4_NL decoders and FP64 oracle)\n");
    return 0;
}
