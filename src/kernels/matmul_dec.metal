// Quantized decode matmul: Y = X * W^T for 1 row (r1) or 8 rows (r8) of X.
//
// Every threadgroup produces MM_OUT output columns. Codes are expanded to small integers, which
// half holds exactly. Scales and sums stay in float, so no weight is ever rounded.
//
// r8: one simdgroup reads each weight block once for all 8 rows. It computes tiles
// Y^T[out 8, row 8] += W[out 8, k 8] * X^T[k 8, row 8] with simdgroup_matrix. Lanes put their
// decoded weights straight into the tile registers, so weights never pass through threadgroup
// memory. n_in is split across the S simdgroups, and their sums are added at the end.
//
// r1: plain multiply-adds. Memory bandwidth is the limit, so lanes only read each byte once.
//
// The order of the 8 columns k of a tile is free as long as W and X agree. Within a run of 16
// weights, a tile holds k = 4 * i + 2 * c + t for i in 0..3, c in 0..1, and tile t in 0..1. Lane
// column i then owns 4 adjacent code bytes, and one mask turns two codes into two halves.

constant uint MM_OUT = 16;      // output columns per threadgroup, matches enc_matmul.blood
constant uint MM_TILES = 2;     // r8: output tiles per simdgroup
constant uint MM_R1_OUT = 4;    // r1: output columns per simdgroup

// Blocks are only 2-byte aligned.
static inline uint mm_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }
static inline float mm_half(const device uchar *p) { return float(*(const device half *)p); }

template <typename T>
static inline simdgroup_matrix<T, 8, 8> mm_tile(vec<T, 2> v) {
    simdgroup_matrix<T, 8, 8> m;
    reinterpret_cast<thread vec<T, 2> &>(m.thread_elements()) = v;
    return m;
}
static inline float2 mm_part(simdgroup_float8x8 m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }

// Two 4-bit codes n at bits 6..9 and 22..25, plus anything elsewhere, to n + 16 - bias.
static inline half2 mm_code4(uint v, half bias) { return as_type<half2>((v & 0x03C003C0u) | 0x4C004C00u) - (16.0h + bias); }
// Two 6-bit codes v at bits 4..9 and 20..25 to v - 32.
static inline half2 mm_code6(uint v) { return as_type<half2>((v & 0x03F003F0u) | 0x54005400u) - 96.0h; }

// Four words of 6-bit codes, one code per byte, for k offsets 0, 32, 64, and 96. `a` and `b` are
// the words at lo[i] and lo[i + 32], and `hi` is the word at hi[i].
static inline uint4 mm_codes6(uint a, uint b, uint hi) {
    return (uint4(a, b, a >> 4, b >> 4) & 0x0F0F0F0Fu) | (uint4(hi << 4, hi << 2, hi, hi >> 2) & 0x30303030u);
}

// Lane view of X^T for r8. A lane holds one k and two neighboring rows of each tile.
struct MmX8 {
    const device float *a, *b;
    MmX8(const device float *x, uint n_in, uint2 pos) : a(x + 2 * pos.y * n_in + 4 * (pos.x / 2) + 2 * (pos.x % 2)), b(a + n_in) {}
    // Tiles t = 0 and t = 1 of the 16 inputs from k.
    void load(uint k, thread float2 *v) const thread {
        const float2 r0 = *(const device packed_float2 *)(a + k), r1 = *(const device packed_float2 *)(b + k);
        v[0] = float2(r0.x, r1.x);
        v[1] = float2(r0.y, r1.y);
    }
};

// Q4_0 (HAS_MIN false, w = (n - 8) * d) and Q4_1 (HAS_MIN true, w = n * d + m).
template <bool HAS_MIN>
struct MmQ4 {
    static constexpr constant uint SG8 = 16;                    // simdgroups per threadgroup in r8
    static constexpr constant uint UNIT = 64;
    static constexpr constant uint HEAD = HAS_MIN ? 4 : 2;      // bytes before the codes
    static constexpr constant uint BLOCK = HEAD + 16;
    static constexpr constant half BIAS = HAS_MIN ? 0.0h : 8.0h;

    // Inputs k0..k1 for 8 rows. pos is (row, column / 2) of this lane in a tile.
    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc) {
        constexpr uint U = 2;   // blocks per pass, requested together to hide memory latency
        const MmX8 xt(x, n_in, pos);
        const uint tile_bytes = 8 * row_bytes;
        const device uchar *row = w + pos.x * row_bytes + k0 / 32 * BLOCK;
        for (uint k = k0; k < k1; k += 32 * U, row += U * BLOCK) {
            float2 xv[U][4];
            uint q[MM_TILES][U];
            float d[MM_TILES][U], m[MM_TILES][U];
            for (uint u = 0; u < U; u++) {
                xt.load(k + 32 * u, xv[u]);
                xt.load(k + 32 * u + 16, xv[u] + 2);
            }
            for (uint f = 0; f < MM_TILES; f++) {
                for (uint u = 0; u < U; u++) {
                    const device uchar *b = row + (f * tile_bytes + u * BLOCK);
                    q[f][u] = mm_u32(b + HEAD + 4 * pos.y);
                    d[f][u] = mm_half(b);
                    if (HAS_MIN) m[f][u] = mm_half(b + 2);
                }
            }
            for (uint u = 0; u < U; u++) {
                simdgroup_float8x8 sx;
                if (HAS_MIN) simdgroup_multiply(sx, make_filled_simdgroup_matrix<half, 8, 8>(1.0h), mm_tile<float>(xv[u][0] + xv[u][1] + xv[u][2] + xv[u][3]));
                for (uint f = 0; f < MM_TILES; f++) {
                    const uint v = q[f][u];
                    simdgroup_float8x8 s;
                    simdgroup_multiply(s, mm_tile<half>(mm_code4(v << 6, BIAS)), mm_tile<float>(xv[u][0]));
                    simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(v >> 2, BIAS)), mm_tile<float>(xv[u][1]), s);
                    simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(v << 2, BIAS)), mm_tile<float>(xv[u][2]), s);
                    simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(v >> 6, BIAS)), mm_tile<float>(xv[u][3]), s);
                    acc[f] += d[f][u] * mm_part(s);
                    if (HAS_MIN) acc[f] += m[f][u] * mm_part(sx);
                }
            }
        }
    }

    // Single-pass 16-row decode with MM_OUT16=32 (4 output tiles/TG, S=8 -> 256 threads, 4x fewer
    // X loads than MM_OUT=8, 2x fewer than MM_OUT=16, reads every weight block ONCE for all 16 rows!).
    static void r16_t4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc0, thread float2 *acc1) {
        const MmX8 xt0(x, n_in, pos);
        const MmX8 xt1(x + 8 * n_in, n_in, pos);
        const uint tile_bytes = 8 * row_bytes;
        const device uchar *row = w + pos.x * row_bytes + k0 / 32 * BLOCK;
        for (uint k = k0; k < k1; k += 32, row += BLOCK) {
            float2 xv0[4], xv1[4];
            xt0.load(k, xv0);
            xt0.load(k + 16, xv0 + 2);
            xt1.load(k, xv1);
            xt1.load(k + 16, xv1 + 2);
            simdgroup_float8x8 sx0, sx1;
            if (HAS_MIN) {
                const simdgroup_half8x8 ones = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
                simdgroup_multiply(sx0, ones, mm_tile<float>(xv0[0] + xv0[1] + xv0[2] + xv0[3]));
                simdgroup_multiply(sx1, ones, mm_tile<float>(xv1[0] + xv1[1] + xv1[2] + xv1[3]));
            }
            uint q[4];
            float d[4], m[4];
            for (uint f = 0; f < 4; f++) {
                const device uchar *b = row + f * tile_bytes;
                q[f] = mm_u32(b + HEAD + 4 * pos.y);
                d[f] = mm_half(b);
                if (HAS_MIN) m[f] = mm_half(b + 2);
            }
            for (uint f = 0; f < 4; f++) {
                const uint v = q[f];
                const simdgroup_half8x8 w0 = mm_tile<half>(mm_code4(v << 6, BIAS));
                const simdgroup_half8x8 w1 = mm_tile<half>(mm_code4(v >> 2, BIAS));
                const simdgroup_half8x8 w2 = mm_tile<half>(mm_code4(v << 2, BIAS));
                const simdgroup_half8x8 w3 = mm_tile<half>(mm_code4(v >> 6, BIAS));
                simdgroup_float8x8 s0, s1;
                simdgroup_multiply(s0, w0, mm_tile<float>(xv0[0]));
                simdgroup_multiply_accumulate(s0, w1, mm_tile<float>(xv0[1]), s0);
                simdgroup_multiply_accumulate(s0, w2, mm_tile<float>(xv0[2]), s0);
                simdgroup_multiply_accumulate(s0, w3, mm_tile<float>(xv0[3]), s0);
                acc0[f] += d[f] * mm_part(s0);
                if (HAS_MIN) acc0[f] += m[f] * mm_part(sx0);

                simdgroup_multiply(s1, w0, mm_tile<float>(xv1[0]));
                simdgroup_multiply_accumulate(s1, w1, mm_tile<float>(xv1[1]), s1);
                simdgroup_multiply_accumulate(s1, w2, mm_tile<float>(xv1[2]), s1);
                simdgroup_multiply_accumulate(s1, w3, mm_tile<float>(xv1[3]), s1);
                acc1[f] += d[f] * mm_part(s1);
                if (HAS_MIN) acc1[f] += m[f] * mm_part(sx1);
            }
        }
    }

    // One row. A simdgroup covers 8 blocks per pass, and a lane owns 4 code bytes.
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane % 4;
        for (uint b = lane / 4; b < n_in / 32; b += 8) {
            const float4 x0 = float4(*(const device packed_float4 *)(x + 32 * b + 4 * i));
            const float4 x1 = float4(*(const device packed_float4 *)(x + 32 * b + 4 * i + 16));
            const float sx = HAS_MIN ? dot(x0 + x1, float4(1.0f)) : 0.0f;
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const uint q = mm_u32(p + HEAD + 4 * i);
                const float4 n0 = float4(as_type<uchar4>(q & 0x0F0F0F0Fu)) - float(BIAS);
                const float4 n1 = float4(as_type<uchar4>((q >> 4) & 0x0F0F0F0Fu)) - float(BIAS);
                acc[f] += mm_half(p) * (dot(n0, x0) + dot(n1, x1));
                if (HAS_MIN) acc[f] += mm_half(p + 2) * sx;
            }
        }
    }
};

struct MmQ6 {
    static constexpr constant uint SG8 = 8;
    static constexpr constant uint UNIT = 128;
    static constexpr constant uint BLOCK = 210;

    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc) {
        const MmX8 xt(x, n_in, pos);
        for (uint k = k0; k < k1; k += 128) {
            const uint h = k / 128 % 2;
            for (uint g = 0; g < 2; g++) {
                float2 xv[4][2];
                for (uint s = 0; s < 4; s++) xt.load(k + 32 * s + 16 * g, xv[s]);
                for (uint f = 0; f < MM_TILES; f++) {
                    const device uchar *b = w + (f * 8 + pos.x) * row_bytes + k / 256 * BLOCK;
                    const device uchar *lo = b + 64 * h + 16 * g + 4 * pos.y;
                    const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(b + 128 + 32 * h + 16 * g + 4 * pos.y));
                    const device char *scale = (const device char *)(b + 192 + 8 * h + g);
                    float2 sum = 0.0f;
                    for (uint s = 0; s < 4; s++) {
                        simdgroup_float8x8 t;
                        simdgroup_multiply(t, mm_tile<half>(mm_code6(v[s] << 4)), mm_tile<float>(xv[s][0]));
                        simdgroup_multiply_accumulate(t, mm_tile<half>(mm_code6(v[s] >> 4)), mm_tile<float>(xv[s][1]), t);
                        sum += float(scale[2 * s]) * mm_part(t);
                    }
                    acc[f] += mm_half(b + 208) * sum;
                }
            }
        }
    }

    static void r16_t4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc0, thread float2 *acc1) {
        const MmX8 xt0(x, n_in, pos);
        const MmX8 xt1(x + 8 * n_in, n_in, pos);
        for (uint k = k0; k < k1; k += 128) {
            const uint h = k / 128 % 2;
            for (uint g = 0; g < 2; g++) {
                float2 xv0[4][2], xv1[4][2];
                for (uint s = 0; s < 4; s++) {
                    xt0.load(k + 32 * s + 16 * g, xv0[s]);
                    xt1.load(k + 32 * s + 16 * g, xv1[s]);
                }
                for (uint f = 0; f < 4; f++) {
                    const device uchar *b = w + (f * 8 + pos.x) * row_bytes + k / 256 * BLOCK;
                    const device uchar *lo = b + 64 * h + 16 * g + 4 * pos.y;
                    const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(b + 128 + 32 * h + 16 * g + 4 * pos.y));
                    const device char *scale = (const device char *)(b + 192 + 8 * h + g);
                    float2 sum0 = 0.0f, sum1 = 0.0f;
                    for (uint s = 0; s < 4; s++) {
                        const simdgroup_half8x8 w0 = mm_tile<half>(mm_code6(v[s] << 4));
                        const simdgroup_half8x8 w1 = mm_tile<half>(mm_code6(v[s] >> 4));
                        const float sc = float(scale[2 * s]);
                        simdgroup_float8x8 t0, t1;
                        simdgroup_multiply(t0, w0, mm_tile<float>(xv0[s][0]));
                        simdgroup_multiply_accumulate(t0, w1, mm_tile<float>(xv0[s][1]), t0);
                        sum0 += sc * mm_part(t0);

                        simdgroup_multiply(t1, w0, mm_tile<float>(xv1[s][0]));
                        simdgroup_multiply_accumulate(t1, w1, mm_tile<float>(xv1[s][1]), t1);
                        sum1 += sc * mm_part(t1);
                    }
                    const float df = mm_half(b + 208);
                    acc0[f] += df * sum0;
                    acc1[f] += df * sum1;
                }
            }
        }
    }

    // One row. A simdgroup covers 2 blocks per pass, and a lane owns 16 weights of one block.
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane % 4, g = lane / 4 % 2, h = lane / 8 % 2;
        for (uint b = lane / 16; b < n_in / 256; b += 2) {
            float4 xv[4];
            for (uint s = 0; s < 4; s++) xv[s] = float4(*(const device packed_float4 *)(x + 256 * b + 128 * h + 32 * s + 16 * g + 4 * i));
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const device uchar *lo = p + 64 * h + 16 * g + 4 * i;
                const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(p + 128 + 32 * h + 16 * g + 4 * i));
                const device char *scale = (const device char *)(p + 192 + 8 * h + g);
                float sum = 0.0f;
                for (uint s = 0; s < 4; s++) sum += float(scale[2 * s]) * dot(float4(as_type<uchar4>(v[s])) - 32.0f, xv[s]);
                acc[f] += mm_half(p + 208) * sum;
            }
        }
    }
};

// Metal structs cannot inherit, so this macro adds the r8 and r16 entry points to a struct that
// has run<NB, NF>, which covers NB groups of 8 rows and NF tiles of 8 outputs.
#define MM_ENTRY_POINTS                                                                          \
    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc) { \
        float2 a[1][2] = {};                                                                     \
        run<1, 2>(w, row_bytes, x, n_in, k0, k1, pos, a);                                        \
        acc[0] = a[0][0]; acc[1] = a[0][1];                                                      \
    }                                                                                            \
    static void r16_t4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 *acc0, thread float2 *acc1) { \
        float2 a[2][4] = {};                                                                     \
        run<2, 4>(w, row_bytes, x, n_in, k0, k1, pos, a);                                        \
        for (uint f = 0; f < 4; f++) { acc0[f] = a[0][f]; acc1[f] = a[1][f]; }                   \
    }

// Q4_K: 144 bytes per 256 weights. d @0, dmin @2, scales[12] @4, codes[128] @16.
struct MmQ4K {
    static constexpr constant uint BLOCK = 144;
    // The 4 scales (x) and 4 mins (y) of half h of a block, one per byte.
    static uint2 scales(const device uchar *b, uint h) {
        const uint u0 = mm_u32(b + 4), u1 = mm_u32(b + 8), u2 = mm_u32(b + 12);
        const uint2 lo = uint2(u0, u1) & 0x3F3F3F3Fu;
        const uint2 hi = (uint2(u2, u2 >> 4) & 0x0F0F0F0Fu) | ((uint2(u0, u1) >> 2) & 0x30303030u);
        return select(lo, hi, h != 0);
    }
    template <uint NB, uint NF>
    static void run(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 (&acc)[NB][NF]) {
        const simdgroup_half8x8 ones = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
        for (uint k = k0; k < k1; k += 128) {
            const uint h = k / 128 % 2;
            const device uchar *b0 = w + pos.x * row_bytes + k / 256 * BLOCK;
            float2 ls[NF][2], lm[NF][2];
            for (uint f = 0; f < NF; f++) {
                const device uchar *b = b0 + f * 8 * row_bytes;
                const uint2 sm = scales(b, h);
                const float4 s4 = float4(as_type<uchar4>(sm.x)) * mm_half(b), m4 = float4(as_type<uchar4>(sm.y)) * mm_half(b + 2);
                ls[f][0] = s4.xy; ls[f][1] = s4.zw;
                lm[f][0] = m4.xy; lm[f][1] = m4.zw;
            }
            for (uint c = 0; c < 2; c++) {
                float2 lo[NB][4], hi[NB][4], sl[NB], sh[NB];
                for (uint n = 0; n < NB; n++) {
                    const MmX8 xt(x + n * 8 * n_in, n_in, pos);
                    xt.load(k + 64 * c, lo[n]);
                    xt.load(k + 64 * c + 16, lo[n] + 2);
                    xt.load(k + 64 * c + 32, hi[n]);
                    xt.load(k + 64 * c + 48, hi[n] + 2);
                    simdgroup_float8x8 t;
                    simdgroup_multiply(t, ones, mm_tile<float>(lo[n][0] + lo[n][1] + lo[n][2] + lo[n][3]));
                    sl[n] = mm_part(t);
                    simdgroup_multiply(t, ones, mm_tile<float>(hi[n][0] + hi[n][1] + hi[n][2] + hi[n][3]));
                    sh[n] = mm_part(t);
                }
                for (uint f = 0; f < NF; f++) {
                    const device uchar *q = b0 + f * 8 * row_bytes + 16 + 64 * h + 32 * c + 4 * pos.y;
                    const uint v0 = mm_u32(q), v1 = mm_u32(q + 16);
                    const simdgroup_half8x8 l0 = mm_tile<half>(mm_code4(v0 << 6, 0.0h)), l1 = mm_tile<half>(mm_code4(v0 >> 2, 0.0h));
                    const simdgroup_half8x8 l2 = mm_tile<half>(mm_code4(v1 << 6, 0.0h)), l3 = mm_tile<half>(mm_code4(v1 >> 2, 0.0h));
                    const simdgroup_half8x8 h0 = mm_tile<half>(mm_code4(v0 << 2, 0.0h)), h1 = mm_tile<half>(mm_code4(v0 >> 6, 0.0h));
                    const simdgroup_half8x8 h2 = mm_tile<half>(mm_code4(v1 << 2, 0.0h)), h3 = mm_tile<half>(mm_code4(v1 >> 6, 0.0h));
                    for (uint n = 0; n < NB; n++) {
                        simdgroup_float8x8 s;
                        simdgroup_multiply(s, l0, mm_tile<float>(lo[n][0]));
                        simdgroup_multiply_accumulate(s, l1, mm_tile<float>(lo[n][1]), s);
                        simdgroup_multiply_accumulate(s, l2, mm_tile<float>(lo[n][2]), s);
                        simdgroup_multiply_accumulate(s, l3, mm_tile<float>(lo[n][3]), s);
                        acc[n][f] += ls[f][c].x * mm_part(s) - lm[f][c].x * sl[n];
                        simdgroup_multiply(s, h0, mm_tile<float>(hi[n][0]));
                        simdgroup_multiply_accumulate(s, h1, mm_tile<float>(hi[n][1]), s);
                        simdgroup_multiply_accumulate(s, h2, mm_tile<float>(hi[n][2]), s);
                        simdgroup_multiply_accumulate(s, h3, mm_tile<float>(hi[n][3]), s);
                        acc[n][f] += ls[f][c].y * mm_part(s) - lm[f][c].y * sh[n];
                    }
                }
            }
        }
    }
    MM_ENTRY_POINTS
    static constexpr constant uint SG8 = 8;
    static constexpr constant uint UNIT = 128;
    // One row. A lane owns 4 code bytes (8 weights) of each 64-weight chunk of one half block.
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane % 8, h = lane / 8 % 2;
        for (uint b = lane / 16; b < n_in / 256; b += 2) {
            float4 xl[2], xh[2];
            float2 sl, sh;
            for (uint c = 0; c < 2; c++) {
                const device float *px = x + 256 * b + 128 * h + 64 * c + 4 * i;
                xl[c] = float4(*(const device packed_float4 *)px);
                xh[c] = float4(*(const device packed_float4 *)(px + 32));
                sl[c] = dot(xl[c], float4(1.0f));
                sh[c] = dot(xh[c], float4(1.0f));
            }
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const uint2 sm = scales(p, h);
                const float4 s4 = float4(as_type<uchar4>(sm.x)), m4 = float4(as_type<uchar4>(sm.y));
                float sum = 0.0f;
                for (uint c = 0; c < 2; c++) {
                    const uint v = mm_u32(p + 16 + 64 * h + 32 * c + 4 * i);
                    sum += s4[2 * c] * dot(float4(as_type<uchar4>(v & 0x0F0F0F0Fu)), xl[c]);
                    sum += s4[2 * c + 1] * dot(float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)), xh[c]);
                }
                const float mins = dot(m4, float4(sl[0], sh[0], sl[1], sh[1]));
                acc[f] += mm_half(p) * sum - mm_half(p + 2) * mins;
            }
        }
    }
};

// Q8_0: 34 bytes per 32 weights. d @0, int8 codes[32] @2.
struct MmQ80 {
    static constexpr constant uint BLOCK = 34;
    template <uint NB, uint NF>
    static void run(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 (&acc)[NB][NF]) {
        const device uchar *row = w + pos.x * row_bytes + k0 / 32 * BLOCK;
        for (uint k = k0; k < k1; k += 32, row += BLOCK) {
            float2 xv[NB][4];
            for (uint n = 0; n < NB; n++) {
                const MmX8 xt(x + n * 8 * n_in, n_in, pos);
                xt.load(k, xv[n]);
                xt.load(k + 16, xv[n] + 2);
            }
            for (uint f = 0; f < NF; f++) {
                const device uchar *b = row + f * 8 * row_bytes;
                const half4 a0 = half4(as_type<char4>(mm_u32(b + 2 + 4 * pos.y))), a1 = half4(as_type<char4>(mm_u32(b + 18 + 4 * pos.y)));
                const float d = mm_half(b);
                const simdgroup_half8x8 w0 = mm_tile<half>(a0.xz), w1 = mm_tile<half>(a0.yw), w2 = mm_tile<half>(a1.xz), w3 = mm_tile<half>(a1.yw);
                for (uint n = 0; n < NB; n++) {
                    simdgroup_float8x8 s;
                    simdgroup_multiply(s, w0, mm_tile<float>(xv[n][0]));
                    simdgroup_multiply_accumulate(s, w1, mm_tile<float>(xv[n][1]), s);
                    simdgroup_multiply_accumulate(s, w2, mm_tile<float>(xv[n][2]), s);
                    simdgroup_multiply_accumulate(s, w3, mm_tile<float>(xv[n][3]), s);
                    acc[n][f] += d * mm_part(s);
                }
            }
        }
    }
    MM_ENTRY_POINTS
    static constexpr constant uint SG8 = 8;
    static constexpr constant uint UNIT = 32;
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane % 8;
        for (uint b = lane / 8; b < n_in / 32; b += 4) {
            const float4 xv = float4(*(const device packed_float4 *)(x + 32 * b + 4 * i));
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                acc[f] += mm_half(p) * dot(float4(as_type<char4>(mm_u32(p + 2 + 4 * i))), xv);
            }
        }
    }
};

// F16 and BF16: 2 bytes per weight. F16 tiles stay half, BF16 tiles are float.
template <typename T>
struct MmFloat {
    static vec<T, 4> load4(const device uchar *p) {
        if (is_same_v<T, half>) return vec<T, 4>(half4(*(const device packed_half4 *)p));
        return vec<T, 4>(as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)p)) << 16));
    }
    template <uint NB, uint NF>
    static void run(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint k0, uint k1, uint2 pos, thread float2 (&acc)[NB][NF]) {
        simdgroup_float8x8 s[NB][NF];
        for (uint n = 0; n < NB; n++) for (uint f = 0; f < NF; f++) s[n][f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const device uchar *row = w + pos.x * row_bytes + 8 * pos.y;
        for (uint k = k0; k < k1; k += 16) {
            float2 xv[NB][2];
            for (uint n = 0; n < NB; n++) MmX8(x + n * 8 * n_in, n_in, pos).load(k, xv[n]);
            for (uint f = 0; f < NF; f++) {
                const vec<T, 4> v = load4(row + f * 8 * row_bytes + 2 * k);
                const simdgroup_matrix<T, 8, 8> w0 = mm_tile<T>(v.xz), w1 = mm_tile<T>(v.yw);
                for (uint n = 0; n < NB; n++) {
                    simdgroup_multiply_accumulate(s[n][f], w0, mm_tile<float>(xv[n][0]), s[n][f]);
                    simdgroup_multiply_accumulate(s[n][f], w1, mm_tile<float>(xv[n][1]), s[n][f]);
                }
            }
        }
        for (uint n = 0; n < NB; n++) for (uint f = 0; f < NF; f++) acc[n][f] = mm_part(s[n][f]);
    }
    MM_ENTRY_POINTS
    static constexpr constant uint SG8 = 8;
    static constexpr constant uint UNIT = 32;
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        for (uint k = 4 * lane; k < n_in; k += 128) {
            const float4 xv = float4(*(const device packed_float4 *)(x + k));
            for (uint f = 0; f < MM_R1_OUT; f++) acc[f] += dot(float4(load4(w + f * row_bytes + 2 * k)), xv);
        }
    }
};

template <typename Q, uint Groups = 0>
[[max_total_threads_per_threadgroup((Groups ? Groups : Q::SG8) * 32)]]
kernel void mul_mm_dec_r8(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = Groups ? Groups : Q::SG8;
    threadgroup union {
        half order[64];
        float2 part[S][MM_TILES][32];
    } smem;

    // Which two elements of a tile a lane holds is not specified and differs between GPUs, so
    // ask: load a tile whose elements are their own index. The two are neighbors in a row.
    if (tid < 64) smem.order[tid] = half(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 t;
    simdgroup_load(t, smem.order, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = uint(reinterpret_cast<thread half2 &>(t.thread_elements()).x);
    const uint2 pos(e / 8, e % 8 / 2);

    float2 acc[MM_TILES] = {};
    const uint units = p.n_in / Q::UNIT;
    Q::r8(w + tg * MM_OUT * p.row_bytes, p.row_bytes, x, p.n_in, sg * units / S * Q::UNIT, (sg + 1) * units / S * Q::UNIT, pos, acc);

    for (uint f = 0; f < MM_TILES; f++) smem.part[sg][f][lane] = acc[f];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= MM_TILES) return;
    float2 sum = 0.0f;
    for (uint s = 0; s < S; s++) sum += smem.part[s][sg][lane];
    device float *out = y + 2 * pos.y * p.n_out + tg * MM_OUT + sg * 8 + pos.x;
    out[0] = sum.x;
    out[p.n_out] = sum.y;
}

template <typename Q>
[[max_total_threads_per_threadgroup(MM_OUT / MM_R1_OUT * 32)]]
kernel void mul_mm_dec_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float acc[MM_R1_OUT] = {};
    const uint first = tg * MM_OUT + sg * MM_R1_OUT;
    Q::r1(w + first * p.row_bytes, p.row_bytes, x, p.n_in, lane, acc);
    for (uint f = 0; f < MM_R1_OUT; f++) {
        const float s = simd_sum(acc[f]);
        if (lane == 0) y[first + f] = s;
    }
}

// 16-row single-pass decode (MM_OUT=32, 4 output tiles/TG, S=8 -> 256 threads, 16 KB part SMEM).
template <typename Q, uint S = 8>
[[max_total_threads_per_threadgroup(S * 32)]]
kernel void mul_mm_dec_r16(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        half order[64];
        float2 part[S][2][4][32];
    } smem;

    if (tid < 64) smem.order[tid] = half(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 t;
    simdgroup_load(t, smem.order, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = uint(reinterpret_cast<thread half2 &>(t.thread_elements()).x);
    const uint2 pos(e / 8, e % 8 / 2);

    float2 acc0[4] = {};
    float2 acc1[4] = {};
    const uint units = p.n_in / Q::UNIT;
    Q::r16_t4(w + ulong(tg) * 32 * p.row_bytes, p.row_bytes, x, p.n_in, sg * units / S * Q::UNIT, (sg + 1) * units / S * Q::UNIT, pos, acc0, acc1);

    for (uint f = 0; f < 4; f++) {
        smem.part[sg][0][f][lane] = acc0[f];
        smem.part[sg][1][f][lane] = acc1[f];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Four groups match the M5 eight-row expansion's reduction order.
    for (uint tile = sg; tile < 8; tile += S) {
        const uint b = tile / 4, f = tile & 3;
        float2 sum = 0.0f;
        for (uint s = 0; s < S; s++) sum += smem.part[s][b][f][lane];
        device float *out = y + ulong(8 * b + 2 * pos.y) * p.n_out + tg * 32 + f * 8 + pos.x;
        out[0] = sum.x;
        out[p.n_out] = sum.y;
    }
}

#define MM_DEC(NAME, Q)                                                                         \
    template [[host_name("mul_mm_dec_" NAME "_r16")]] kernel void mul_mm_dec_r16<Q>(            \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint, uint);                                                                \
    template [[host_name("mul_mm_dec_" NAME "_r8")]] kernel void mul_mm_dec_r8<Q>(              \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint, uint);                                                                \
    template [[host_name("mul_mm_dec_" NAME "_r1")]] kernel void mul_mm_dec_r1<Q>(              \
        const device uchar *, const device float *, device float *, constant MmParams &,        \
        uint, uint, uint);
MM_DEC("q4_0", MmQ4<false>)
MM_DEC("q4_1", MmQ4<true>)
MM_DEC("q6_K", MmQ6)
MM_DEC("q4_K", MmQ4K)
MM_DEC("q8_0", MmQ80)
MM_DEC("f16", MmFloat<half>)
MM_DEC("bf16", MmFloat<float>)
#undef MM_DEC
#undef MM_ENTRY_POINTS

// M5 Glimmer expansion projections have enough output parallelism
// to reduce four partial sums per tile instead of eight.
template [[host_name("muse_q6_expand")]] kernel void mul_mm_dec_r8<MmQ6, 4>(
    const device uchar *, const device float *, device float *, constant MmParams &,
    uint, uint, uint, uint);

template [[host_name("muse_q6_pair_expand")]] kernel void mul_mm_dec_r16<MmQ6, 4>(
    const device uchar *, const device float *, device float *, constant MmParams &,
    uint, uint, uint, uint);
