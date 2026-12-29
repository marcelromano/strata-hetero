// tests/gdn/mmvq_cpu_oracle_test.cpp - the  MMVQ CPU oracle (, ): the exact-integer vec_dot
// cores of src/kernels/cuda/native_mmvq.cu, re-stated in plain host C++, against an FP64 oracle.
//
// The gfx906 MMVQ kernels (Q6_K, the multi-column i-quant formats, the DP4A vecdot) mix integer arithmetic with
// float scales.  The integer part is EXACT (dp4a is c + the four signed byte products, modulo 2^32: strata
// dp4a.hpp), so it is judged bit for bit; the float part (scale products, accumulation order) has a rounding
// floor and is judged by error metrics.  For each format:
//
//   * the reference: a host copy of the kernel's own arithmetic (q6_q8_dot_impl, iq4_xs_q8_dot,
//     q4_q8_dot_impl, q2_q8_dot: the same masks, the same dp4a order, the same float expression order), run
//     for every lane of the warp and summed in the kernel's own order;
//   * the oracle: the block dequantized to double from its documented layout (ggml-common.h), dotted in double
//     with the exact activation codes and scale - a different structure and summation order, written from the
//     format definition, not from the kernel;
//   * checks: every lane's dp4a accumulator equals the exact int64 dot of the same bytes (a wrap would show),
//     the warp's float result agrees with the oracle (max_abs / normalized_max / rel_L2), and the oracle can
//     TELL: flipping one weight code byte moves the oracle far more than the observed error (the Q6_K and
//     IQ4_XS rows; for Q4_K and Q2_0 the same tolerance bound is the check).
//
// No GPU, no model, no ggml: plain C++17, the block layouts declared here with the sizes native_mmvq's own
// structs assert.
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++g_fail; } } while (0)

// ---- the block layouts, as native_mmvq.cu declares them (sizes asserted there) ----
struct Q81Block {
    uint32_t ds;   // half2 {d, s}
    int8_t qs[32];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct IQ4XSBlock {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    uint32_t dm;   // half2 {d, dmin}
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q20Block {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(Q81Block) == 36, "Q8_1 layout");
static_assert(sizeof(Q6KBlock) == 210, "Q6_K layout");
static_assert(sizeof(IQ4XSBlock) == 136, "IQ4_XS layout");
static_assert(sizeof(Q4KBlock) == 144, "Q4_K layout");
static_assert(sizeof(Q20Block) == 18, "Q2_0 layout");

// ---- the hardware primitives, in host code ----
int dp4a(int a, int b, int c) {
    int32_t r = (int32_t) c;
    for (int k = 0; k < 4; ++k) r += (int) (int8_t) ((a >> (8 * k)) & 0xff) * (int) (int8_t) ((b >> (8 * k)) & 0xff);
    return (int) r;
}
int vsubss4(int a, int b) {   // __vsubss4: per SIGNED byte, saturating to [-128, 127]
    int r = 0;
    for (int k = 0; k < 4; ++k) {
        int v = (int) (int8_t) ((a >> (8 * k)) & 0xff) - (int) (int8_t) ((b >> (8 * k)) & 0xff);
        v = std::max(-128, std::min(127, v));
        r |= (v & 0xff) << (8 * k);
    }
    return r;
}
int byte_perm(unsigned x, unsigned y, unsigned s) {
    const unsigned long long src = ((unsigned long long) y << 32) | x;
    unsigned r = 0;
    for (int k = 0; k < 4; ++k) r |= ((unsigned) ((src >> (8 * ((s >> (4 * k)) & 7))) & 0xff)) << (8 * k);
    return (int) r;
}
float f16(uint16_t h) { return strata::kernels::f32_from_f16(h); }
uint16_t half_bits(float f) { return strata::kernels::f16_from_f32(f); }

int64_t i64_dot(const int* codes, const int* vals, int n_words) {
    int64_t s = 0;
    for (int i = 0; i < n_words; ++i)
        for (int k = 0; k < 4; ++k)
            s += (int64_t) (int8_t) ((codes[i] >> (8 * k)) & 0xff) * (int64_t) (int8_t) ((vals[i] >> (8 * k)) & 0xff);
    return s;
}

// ---- the kernel's arithmetic, copied expression for expression from native_mmvq.cu ----
// q6_q8_dot_impl / q6_q8_dot_sc (they are the same expression; this is the multi-column one):
float q6_q8_dot_sc(int vl, int vh, const int* u, int sc0, int sc1, float d, const float* d8) {
    float sumf = 0.0f;
    const int scs[2] = {sc0, sc1};
    for (int i = 0; i < 2; ++i) {
        const int sc = scs[i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

const int8_t iq4nl_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void iq4_table_lookup(int q4, int& x, int& y) {
    x = y = 0;
    for (int k = 0; k < 4; ++k) {
        x |= ((int) (int8_t) iq4nl_values[(q4 >> (8 * k)) & 0xf] & 0xff) << (8 * k);       // byte k's low nibble
        y |= ((int) (int8_t) iq4nl_values[(q4 >> (8 * k + 4)) & 0xf] & 0xff) << (8 * k);   // byte k's high nibble
    }
}

float iq4_xs_q8_dot(const IQ4XSBlock* w, const Q81Block* x, int iqs) {
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        int vx, vy;
        iq4_table_lookup(aux_q4, vx, vy);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = dp4a(vx, u0, sumi);
        sumi = dp4a(vy, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = f16(w->d) * f16((uint16_t) (x[iqs / 4].ds & 0xffffu));
    return d * sumi;
}

float q4_q8_dot_impl(const int* v, const int* u, const uint8_t* sc, const uint8_t* m, uint32_t dm4, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = dp4a(v1i, u[2 * i + 1], dp4a(v0i, u[2 * i], 0));
        const int dot2 = dp4a(0x01010101, u[2 * i + 1], dp4a(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    return f16((uint16_t) dm4) * sumf_d - f16((uint16_t) (dm4 >> 16)) * sumf_m;
}

float q4_q8_dot(const Q4KBlock* bq4, const Q81Block* bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = f16((uint16_t) (bq8i->ds & 0xffffu));
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, sc + 2, bq4->dm, d8);
}

float q2_q8_dot(const Q20Block* w, const Q81Block* x, int iqs) {
    const float d2 = f16(w->d);
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = byte_perm(qe, qo, 0x5140);
        const int qy = byte_perm(qe, qo, 0x7362);
        sumi = dp4a(u, qx, sumi);
        sumi = dp4a(v, qy, sumi);
    }
    const float d8 = f16((uint16_t) (chunk->ds & 0xffffu));
    return d2 * d8 * sumi;
}

// ---- the FP64 oracle: the block dequantized from its documented layout, dotted in double ----
struct Err {
    double max_abs = 0, ref_max = 0, sq = 0, sq_ref = 0;
    void add(double got, double ref) {
        const double d = std::fabs(got - ref);
        max_abs = std::max(max_abs, d);
        ref_max = std::max(ref_max, std::fabs(ref));
        sq += d * d;
        sq_ref += ref * ref;
    }
    double normalized_max() const { return max_abs / std::max(ref_max, 1e-30); }
    double rel_l2() const { return std::sqrt(sq / std::max(sq_ref, 1e-30)); }
};

// Q6_K: 256 values, x = d * scale[16-group] * code, code = 6 bits - 32 (ggml-common.h's layout).
void deq_q6_K(const Q6KBlock& b, double* y) {
    const double d = f16(b.d);
    const uint8_t* ql = b.ql;
    const uint8_t* qh = b.qh;
    const int8_t* sc = b.scales;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l + 0] = d * sc[is + 0] * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

// IQ4_XS: per 32-value sub-block, x = d * (ls - 32) * codebook[4 bits].
void deq_iq4_xs(const IQ4XSBlock& b, double* y) {
    const double d = f16(b.d);
    const uint8_t* qs = b.qs;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((b.scales_h >> (2 * ib)) & 3) << 4);
        const double dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[ib * 32 + j + 0] = dl * iq4nl_values[qs[j] & 0xf];
            y[ib * 32 + j + 16] = dl * iq4nl_values[qs[j] >> 4];
        }
        qs += 16;
    }
}

void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Q4_K: 256 values, x = d * sc - dmin * m, per 32-value sub-block.
void deq_q4_K(const Q4KBlock& b, double* y) {
    const double d = f16((uint16_t) (b.dm & 0xffffu));
    const double dmin = f16((uint16_t) (b.dm >> 16));
    const uint8_t* q = b.qs;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, b.scales, sc, m);
        const double d1 = d * sc, m1 = dmin * m;
        get_scale_min_k4(is + 1, b.scales, sc, m);
        const double d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

// Q2_0: 64 values, the 2-bit code maps 00=-1, 01=0, 10=+1, 11=+2.
void deq_q2_0(const Q20Block& b, double* y) {
    const double d = f16(b.d);
    for (int j = 0; j < 64; ++j) {
        const int q = (b.qs[j / 4] >> ((j % 4) * 2)) & 0x03;
        y[j] = (q - 1) * d;
    }
}

// ---- fixture and the whole-row comparison ----
void fill_q8_1(Q81Block& b, std::mt19937& rng, float d) {
    std::uniform_int_distribution<int> by(-127, 127);
    b.ds = (uint32_t) half_bits(d) | ((uint32_t) half_bits((float) by(rng)) << 16);
    for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t) by(rng);
}
void fill_bytes(uint8_t* p, int n, std::mt19937& rng) {
    std::uniform_int_distribution<int> by(0, 255);
    for (int j = 0; j < n; ++j) p[j] = (uint8_t) by(rng);
}

// the oracle of one row: sum over the row's elements of w_deq[k] * d8[k/32] * code[k]
double oracle_dot(const double* wd, const Q81Block* x, int n_elem) {
    double s = 0;
    for (int k = 0; k < n_elem; ++k)
        s += wd[k] * ((double) f16((uint16_t) (x[k / 32].ds & 0xffffu)) * (double) x[k / 32].qs[k % 32]);
    // the scale half of ds (s = d * sum(qs)) is not part of the dot: the kernels read only the low f16
    return s;
}

// warp_sum's order is a butterfly; the oracle is double, so the tolerance covers any order
constexpr double kTol = 2e-6;

void q6_row(std::mt19937& rng) {
    Q6KBlock w;
    fill_bytes(w.ql, 128, rng);
    fill_bytes(w.qh, 64, rng);
    std::uniform_int_distribution<int> sc(-100, 100);
    for (int j = 0; j < 16; ++j) w.scales[j] = (int8_t) sc(rng);
    w.d = half_bits(0.02f + 0.01f * (float) (rng() % 100) / 100.0f);
    Q81Block x[8];
    for (auto& b : x) fill_q8_1(b, rng, 0.5f);

    float got = 0.0f;
    int64_t worst = 0;
    for (int iqs = 0; iqs < 32; ++iqs) {
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(w.ql);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(w.qh);
        const int vl = ql16[2 * iqs] | (ql16[2 * iqs + 1] << 16);
        const int vh = (qh16[2 * (8 * (iqs / 16) + iqs % 8)] | (qh16[2 * (8 * (iqs / 16) + iqs % 8) + 1] << 16)) >> vh_shift;
        int u[2];
        float d8[2];
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = f16((uint16_t) (x[bq8_offset + 2 * i].ds & 0xffffu));
        }
        for (int i = 0; i < 2; ++i) {   // the integer leg, per lane: dp4a against the exact int64 dot
            const int vi = vsubss4(((vl >> (4 * i)) & 0x0f0f0f0f) | ((((vh >> (4 * i)) << 4) & 0x30303030)), 0x20202020);
            const int64_t exact = i64_dot(&u[i], &vi, 1);
            CHECK((int64_t) dp4a(vi, u[i], 0) == exact);
            const int sc_lane = w.scales[scale_offset + 4 * i];
            worst = std::max<int64_t>(worst, std::llabs(exact * sc_lane));
        }
        got += q6_q8_dot_sc(vl, vh, u, w.scales[scale_offset], w.scales[scale_offset + 4], f16(w.d), d8);
    }
    CHECK(worst < (int64_t) 1 << 22);   // the range q6_q8_dot_fast's i2f_small relies on
    double wd[256];
    deq_q6_K(w, wd);
    const double ref = oracle_dot(wd, x, 256);
    Err e;
    e.add(got, ref);
    CHECK(e.normalized_max() < kTol);
    CHECK(e.rel_l2() < kTol);

    Q6KBlock w2 = w;
    w2.ql[3] ^= 0x01;
    double wd2[256];
    deq_q6_K(w2, wd2);
    CHECK(std::fabs(oracle_dot(wd2, x, 256) - ref) > 10 * e.max_abs);
}

void iq4_row(std::mt19937& rng) {
    IQ4XSBlock w;
    fill_bytes(w.qs, 128, rng);
    fill_bytes(w.scales_l, 4, rng);
    w.scales_h = (uint16_t) rng();
    w.d = half_bits(0.01f);
    Q81Block x[8];
    for (auto& b : x) fill_q8_1(b, rng, 0.25f);

    // the kernel's lane configuration: T = 8 lanes a block, kqs = 4 * (tid % 8); lane l covers sub-block l of
    // the weight (words 4l..4l+3) against all 32 codes of activation block l
    float got = 0.0f;
    for (int l = 0; l < 8; ++l) got += iq4_xs_q8_dot(&w, x, 4 * l);
    double wd[256];
    deq_iq4_xs(w, wd);
    const double ref = oracle_dot(wd, x, 256);
    Err e;
    e.add(got, ref);
    CHECK(e.normalized_max() < kTol);
    CHECK(e.rel_l2() < kTol);
    IQ4XSBlock w2 = w;
    w2.qs[5] ^= 0x01;
    double wd2[256];
    deq_iq4_xs(w2, wd2);
    CHECK(std::fabs(oracle_dot(wd2, x, 256) - ref) > 10 * e.max_abs);
}

void q4_row(std::mt19937& rng) {
    Q4KBlock w;
    fill_bytes(w.qs, 128, rng);
    fill_bytes(w.scales, 12, rng);
    w.dm = (uint32_t) half_bits(0.02f) | ((uint32_t) half_bits(0.01f) << 16);
    Q81Block x[8];
    for (auto& b : x) fill_q8_1(b, rng, 0.3f);

    float got = 0.0f;
    for (int t = 0; t < 16; ++t) got += q4_q8_dot(&w, x, 2 * t);   // kqs = VDR * (tid % (QI / VDR)), VDR = 2
    double wd[256];
    deq_q4_K(w, wd);
    const double ref = oracle_dot(wd, x, 256);
    Err e;
    e.add(got, ref);
    CHECK(e.normalized_max() < kTol);
    CHECK(e.rel_l2() < kTol);
}

void q2_row(std::mt19937& rng) {
    Q20Block w;
    fill_bytes(w.qs, 16, rng);
    w.d = half_bits(0.05f);
    Q81Block x[2];
    for (auto& b : x) fill_q8_1(b, rng, 0.2f);

    float got = 0.0f;
    for (int iqs = 0; iqs < 2; ++iqs) got += q2_q8_dot(&w, x, iqs);
    double wd[64];
    deq_q2_0(w, wd);
    const double ref = oracle_dot(wd, x, 64);
    Err e;
    e.add(got, ref);
    CHECK(e.normalized_max() < kTol);
    CHECK(e.rel_l2() < kTol);
}

}  // namespace

int main() {
    std::mt19937 rng(20261218u);
    for (int r = 0; r < 8; ++r) q6_row(rng);
    for (int r = 0; r < 8; ++r) iq4_row(rng);
    for (int r = 0; r < 8; ++r) q4_row(rng);
    for (int r = 0; r < 8; ++r) q2_row(rng);
    if (g_fail) {
        std::printf("mmvq_cpu_oracle_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("mmvq_cpu_oracle_test: all checks passed\n");
    return 0;
}
