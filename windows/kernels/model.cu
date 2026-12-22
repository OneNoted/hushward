
__device__ __forceinline__ float4 zero4() { return make_float4(0.f, 0.f, 0.f, 0.f); }

__device__ __forceinline__ void axpy(float4 &y, float a, float4 x) {
    y.x = fmaf(a, x.x, y.x);
    y.y = fmaf(a, x.y, y.y);
    y.z = fmaf(a, x.z, y.z);
    y.w = fmaf(a, x.w, y.w);
}

__device__ __forceinline__ void tile(float4 &y, float4 x, const float4 *w) {
    axpy(y, x.x, w[0]);
    axpy(y, x.y, w[1]);
    axpy(y, x.z, w[2]);
    axpy(y, x.w, w[3]);
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.f + exp2f(x * -1.4426950408889634f));
}

__device__ __forceinline__ float4 silu4(float4 v) {
    return make_float4(silu(v.x), silu(v.y), silu(v.z), silu(v.w));
}

__device__ __forceinline__ float at(float4 v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

struct MambaWeights {
    float4 in[64][64];
    float4 gate[64][64];
    float4 xp[256][9];
    float4 out[256][16];
    float4 decay[256][4];
    float4 conv[256];
    float4 dt[256];
    float conv_bias[256];
    float dt_bias[256];
    float skip[256];
};

struct FinishWeights {
    float4 proj[64][16];
    float4 bias[16];
    float4 norm[16];
    float4 norm_bias[16];
};

template <int N>
__device__ __forceinline__ void lane_sum(float4 &v) {
#pragma unroll
    for (int d = 1; d < N; d <<= 1) {
        v.x += __shfl_xor_sync(~0u, v.x, d);
        v.y += __shfl_xor_sync(~0u, v.y, d);
        v.z += __shfl_xor_sync(~0u, v.z, d);
        v.w += __shfl_xor_sync(~0u, v.w, d);
    }
}

constexpr int TILE = 16, STEP = TILE - 3;

__device__ __forceinline__ int spread() { return blockIdx.x * 7 + (blockIdx.x >> 4); }

template <int DIR, int ROWS>
__device__ __forceinline__ void step(float4 (&acc)[ROWS], const float4 *__restrict__ x, int width,
                                     const float4 *__restrict__ w, int stride) {
    float4 v[ROWS];
    const float4 m[4] = {w[0], w[stride], w[2 * stride], w[3 * stride]};
#pragma unroll
    for (int j = 0; j < ROWS; j++) v[j] = x[DIR * j * width];
#pragma unroll
    for (int j = 0; j < ROWS; j++) tile(acc[j], v[j], m);
}

template <int DIR>
__device__ __forceinline__ void project_tile(const float4 *__restrict__ x, const MambaWeights *__restrict__ w,
                                             float4 *__restrict__ xc, int base, int len, int col) {
    const int count = min(TILE, len - base), skip = base ? 3 : 0, spin = spread();
    const int start = DIR > 0 ? base : len - 1 - base;
    float4 acc[TILE];
#pragma unroll
    for (int j = 0; j < TILE; j++) acc[j] = zero4();
#pragma unroll 1
    for (int n = 0; n < 16; n++) {
        const int k = (n + spin) & 15;
        step<DIR>(acc, x + start * 16 + k, 16, w->in[4 * k] + col, 64);
    }
    const float4 t0 = w->conv[4 * col], t1 = w->conv[4 * col + 1], t2 = w->conv[4 * col + 2],
                 t3 = w->conv[4 * col + 3];
    const float4 bias = reinterpret_cast<const float4 *>(w->conv_bias)[col];
    xc += start * 64 + col;
#pragma unroll
    for (int j = 0; j < TILE; j++) {
        const float4 a = j > 2 ? acc[j - 3] : zero4(), b = j > 1 ? acc[j - 2] : zero4(),
                     c = j > 0 ? acc[j - 1] : zero4(), d = acc[j];
        if (j >= skip && j < count) {
            xc[DIR * j * 64] = silu4(make_float4(bias.x + t0.x * a.x + t0.y * b.x + t0.z * c.x + t0.w * d.x,
                                                 bias.y + t1.x * a.y + t1.y * b.y + t1.z * c.y + t1.w * d.y,
                                                 bias.z + t2.x * a.z + t2.y * b.z + t2.z * c.z + t2.w * d.z,
                                                 bias.w + t3.x * a.w + t3.y * b.w + t3.z * c.w + t3.w * d.w));
        }
    }
}

extern "C" __global__ void project(const float4 *__restrict__ x, const MambaWeights *__restrict__ weights,
                                   float4 *__restrict__ xc, int seqs, int len, int chunks) {
    const int jobs = seqs * chunks, lane = threadIdx.x;
    const int index = (blockIdx.x >> 3) * 4 + (lane >> 3), col = (blockIdx.x & 7) * 8 + (lane & 7);
    if (index >= jobs) return;
    const int seq = index / chunks, base = (index % chunks) * STEP;
    x += (size_t)seq * len * 16;
    xc += (size_t)seq * len * 64;
    if (blockIdx.y == 0) project_tile<1>(x, weights, xc, base, len, col);
    else project_tile<-1>(x, weights + 1, xc + (size_t)seqs * len * 64, base, len, col);
}

constexpr int SPLIT = 4;

extern "C" __global__ void parameters(const float4 *__restrict__ xc, const MambaWeights *__restrict__ weights,
                                      float4 *__restrict__ ssm, int tokens) {
    const int id = blockIdx.x * 32 + threadIdx.x, part = id / SPLIT, segment = id % SPLIT;
    const int group = part % 9, base = part / 9 * TILE, spin = spread();
    const MambaWeights *__restrict__ w = weights + blockIdx.y;
    float4 acc[TILE];
#pragma unroll
    for (int j = 0; j < TILE; j++) acc[j] = zero4();
    if (base < tokens) {
        const float4 *__restrict__ from = xc + ((size_t)blockIdx.y * tokens + base) * 64;
#pragma unroll 1
        for (int n = 0; n < 64 / SPLIT; n++) {
            const int k = ((n + spin) & (64 / SPLIT - 1)) * SPLIT + segment;
            step<1>(acc, from + k, 64, w->xp[4 * k] + group, 9);
        }
    }
    ssm += ((size_t)blockIdx.y * tokens + base) * 9 + group;
#pragma unroll
    for (int j = 0; j < TILE; j++) {
        lane_sum<SPLIT>(acc[j]);
        if (segment == 0 && base + j < tokens) ssm[j * 9] = acc[j];
    }
}

constexpr int LOOK = 16, LANES = 64;

extern "C" __global__ void scan(float *__restrict__ xc, const float4 *__restrict__ ssm,
                                const MambaWeights *__restrict__ weights, int seqs, int len) {
    __shared__ float4 rows[LOOK][9];
    constexpr int PARTS = 256 / LANES;
    const int c = (blockIdx.x % PARTS) * LANES + threadIdx.x, seq = blockIdx.x / PARTS;
    const bool back = seq >= seqs;
    const int dir = back ? -1 : 1, start = back ? len - 1 : 0;
    const MambaWeights *__restrict__ w = weights + (back ? 1 : 0);
    float decay[16], state[16];
#pragma unroll
    for (int n = 0; n < 4; n++) {
        const float4 v = w->decay[c][n];
        decay[4 * n] = v.x;
        decay[4 * n + 1] = v.y;
        decay[4 * n + 2] = v.z;
        decay[4 * n + 3] = v.w;
    }
#pragma unroll
    for (int n = 0; n < 16; n++) state[n] = 0.f;
    const float4 dt = w->dt[c];
    const float bias = w->dt_bias[c], skip = w->skip[c];
    xc += ((size_t)seq * len + start) * 256 + c;
    ssm += ((size_t)seq * len + start) * 9;
    for (int base = 0; base < len; base += LOOK) {
        const int count = min(LOOK, len - base);
        float input[LOOK], delta[LOOK];
#pragma unroll
        for (int p = 0; p < LOOK; p++) input[p] = xc[dir * (base + min(p, count - 1)) * 256];
        for (int cell = threadIdx.x; cell < count * 9; cell += LANES)
            rows[cell / 9][cell % 9] = ssm[dir * (base + cell / 9) * 9 + cell % 9];
        __syncthreads();
#pragma unroll
        for (int p = 0; p < LOOK; p++) {
            const float4 r = rows[p][0];
            const float raw = bias + r.x * dt.x + r.y * dt.y + r.z * dt.z + r.w * dt.w;
            delta[p] = raw > 20.f ? raw : log1pf(expf(raw));
        }
#pragma unroll
        for (int p = 0; p < LOOK; p++) {
            if (p >= count) break;
            const float drive = delta[p] * input[p];
            float sum[4];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const float4 b = rows[p][1 + n], o = rows[p][5 + n];
                float *s = state + 4 * n;
                const float *d = decay + 4 * n;
                s[0] = fmaf(exp2f(delta[p] * d[0]), s[0], drive * b.x);
                s[1] = fmaf(exp2f(delta[p] * d[1]), s[1], drive * b.y);
                s[2] = fmaf(exp2f(delta[p] * d[2]), s[2], drive * b.z);
                s[3] = fmaf(exp2f(delta[p] * d[3]), s[3], drive * b.w);
                sum[n] = fmaf(s[0], o.x, s[1] * o.y) + fmaf(s[2], o.z, s[3] * o.w);
            }
            xc[dir * (base + p) * 256] = fmaf(skip, input[p], (sum[0] + sum[1]) + (sum[2] + sum[3]));
        }
        __syncthreads();
    }
}

extern "C" __global__ void gate(const float4 *__restrict__ x, const MambaWeights *__restrict__ weights,
                                float4 *__restrict__ y, int tokens) {
    const int lane = threadIdx.x, base = ((blockIdx.x >> 3) * 4 + (lane >> 3)) * TILE;
    const int col = (blockIdx.x & 7) * 8 + (lane & 7), spin = spread();
    if (base >= tokens) return;
    const MambaWeights *__restrict__ w = weights + blockIdx.y;
    x += (size_t)base * 16;
    y += ((size_t)blockIdx.y * tokens + base) * 64 + col;
    float4 acc[TILE];
#pragma unroll
    for (int j = 0; j < TILE; j++) acc[j] = zero4();
#pragma unroll 1
    for (int n = 0; n < 16; n++) {
        const int k = (n + spin) & 15;
        step<1>(acc, x + k, 16, w->gate[4 * k] + col, 64);
    }
    float4 v[TILE];
#pragma unroll
    for (int j = 0; j < TILE; j++) v[j] = y[j * 64];
#pragma unroll
    for (int j = 0; j < TILE; j++) {
        const float4 g = silu4(acc[j]);
        if (base + j < tokens) y[j * 64] = make_float4(v[j].x * g.x, v[j].y * g.y, v[j].z * g.z, v[j].w * g.w);
    }
}

constexpr int ROWS = 8, HALVES = 2;

__device__ __forceinline__ float channel_sum(float4 v) {
    float t = (v.x + v.y) + (v.z + v.w);
#pragma unroll
    for (int d = HALVES; d < 16 * HALVES; d <<= 1) t += __shfl_xor_sync(~0u, t, d);
    return t;
}

extern "C" __global__ void merge(const float4 *__restrict__ x, const float4 *__restrict__ y,
                                 const MambaWeights *__restrict__ weights, const FinishWeights *__restrict__ f,
                                 float4 *__restrict__ out, int seqs, int len, int keep) {
    const int half = threadIdx.x % HALVES, group = (threadIdx.x / HALVES) & 15;
    const int first = (blockIdx.x * (blockDim.x / (16 * HALVES)) + threadIdx.x / (16 * HALVES)) * ROWS, total = seqs * len, spin = spread();
    const float4 *__restrict__ row = x + (size_t)first * 16;
    float4 acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; j++) acc[j] = zero4();
#pragma unroll 1
    for (int n = 0; n < 16 / HALVES; n++) {
        const int k = ((n + spin) & (16 / HALVES - 1)) * HALVES + half;
        step<1>(acc, row + k, 16, f->proj[4 * k] + group, 16);
    }
#pragma unroll 1
    for (int d = 0; d < 2; d++) {
        const float4 *__restrict__ from = y + ((size_t)d * total + first) * 64;
        const MambaWeights *__restrict__ w = weights + d;
#pragma unroll 1
        for (int n = 0; n < 64 / HALVES; n++) {
            const int k = ((n + spin) & (64 / HALVES - 1)) * HALVES + half;
            step<1>(acc, from + k, 64, w->out[4 * k] + group, 16);
        }
    }
    const float4 bias = f->bias[group], scale = f->norm[group], shift = f->norm_bias[group];
#pragma unroll
    for (int j = 0; j < ROWS; j++) {
        float4 v = acc[j];
        lane_sum<HALVES>(v);
        axpy(v, 1.f, bias);
        const float mean = channel_sum(v) * (1.f / 64.f);
        v = make_float4(v.x - mean, v.y - mean, v.z - mean, v.w - mean);
        const float var = channel_sum(make_float4(v.x * v.x, v.y * v.y, v.z * v.z, v.w * v.w)) * (1.f / 64.f);
        const int r = first + j;
        if (half == 0 && r < total) {
            const float inv = 1.f / sqrtf(var + 1e-5f);
            const float4 skip = row[j * 16 + group];
            const int seq = r / len, pos = r - seq * len;
            out[(keep ? (size_t)r : (size_t)pos * seqs + seq) * 16 + group] =
                make_float4(v.x * inv * scale.x + shift.x + skip.x, v.y * inv * scale.y + shift.y + skip.y,
                            v.z * inv * scale.z + shift.z + skip.z, v.w * inv * scale.w + shift.w + skip.w);
        }
    }
}

struct Conv {
    const float4 *in[4];
    const float4 *weight;
    const float4 *bias;
    float4 *out;
    double *stats;
    int groups, time, freq, out_time, out_freq;
    int dilation, stride, pad_time, pad_freq, factor, layout;
};

template <int KT, int KF, int SF>
__device__ __forceinline__ void conv(const Conv &a) {
    constexpr int COLS = 7 * SF + KF;
    __shared__ float4 means[8][16], spreads[8][16];
    __shared__ int counts[8];
    const int og = threadIdx.x & 15, slot = threadIdx.x >> 4;
    const int per_row = (a.out_freq + 7) / 8, per_factor = per_row * a.out_time;
    const int run = blockIdx.x * 8 + slot;
    int valid = 0;
    float4 mean = zero4(), spread = zero4();
    if (run < per_factor * a.factor) {
        const int r = run / per_factor, to = (run % per_factor) / per_row, f0 = (run % per_row) * 8;
        const int left = f0 * SF - a.pad_freq;
        float4 acc[8];
        const float4 bias = a.bias[r * 16 + og];
#pragma unroll
        for (int j = 0; j < 8; j++) acc[j] = bias;
        for (int g = 0; g < a.groups; g++) {
#pragma unroll 1
            for (int kt = 0; kt < KT; kt++) {
                const int ti = to * a.stride + kt * a.dilation - a.pad_time;
                if (ti < 0 || ti >= a.time) continue;
                const float4 *row = a.in[g] + (size_t)ti * a.freq * 16;
                const float4 *weight = a.weight + (size_t)((r * a.groups + g) * KT + kt) * KF * 64 * 16 + og;
#pragma unroll 1
                for (int k = 0; k < 16; k++) {
                    float4 v[COLS];
#pragma unroll
                    for (int i = 0; i < COLS; i++) {
                        const int fi = left + i;
                        v[i] = (unsigned)fi < (unsigned)a.freq ? row[fi * 16 + k] : zero4();
                    }
#pragma unroll
                    for (int kf = 0; kf < KF; kf++) {
                        float4 m[4];
#pragma unroll
                        for (int i = 0; i < 4; i++) m[i] = weight[(kf * 64 + 4 * k + i) * 16];
#pragma unroll
                        for (int j = 0; j < 8; j++) tile(acc[j], v[j * SF + kf], m);
                    }
                }
            }
        }
        valid = min(8, a.out_freq - f0);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j < valid) {
                const int f = f0 + j;
                const size_t dest = a.layout == 1   ? (size_t)(to * a.factor + r) * a.out_freq + f
                                    : a.layout == 2 ? (size_t)f * a.out_time + to
                                                    : (size_t)to * a.out_freq * a.factor + f * a.factor + r;
                a.out[dest * 16 + og] = acc[j];
                axpy(mean, 1.f, acc[j]);
            }
        }
        const float inv = 1.f / valid;
        mean = make_float4(mean.x * inv, mean.y * inv, mean.z * inv, mean.w * inv);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (j < valid) {
                const float4 d = make_float4(acc[j].x - mean.x, acc[j].y - mean.y, acc[j].z - mean.z, acc[j].w - mean.w);
                spread.x += d.x * d.x;
                spread.y += d.y * d.y;
                spread.z += d.z * d.z;
                spread.w += d.w * d.w;
            }
        }
    }
    means[slot][og] = mean;
    spreads[slot][og] = spread;
    if (og == 0) counts[slot] = valid;
    __syncthreads();
    const int ch = threadIdx.x & 63;
    double total = 0.0;
    for (int s = 0; s < 8; s++) {
        const double m = reinterpret_cast<const float *>(means[s])[ch], n = counts[s];
        total += threadIdx.x < 64 ? n * m : n * m * m + reinterpret_cast<const float *>(spreads[s])[ch];
    }
    atomicAdd(a.stats + threadIdx.x, total);
}

extern "C" __global__ void conv3x3(Conv a) { conv<3, 3, 1>(a); }
extern "C" __global__ void conv_down(Conv a) { conv<1, 3, 2>(a); }
extern "C" __global__ void conv_freq(Conv a) { conv<1, 3, 1>(a); }
extern "C" __global__ void conv_time(Conv a) { conv<3, 1, 1>(a); }

struct NormWeights {
    float scale[64], bias[64], slope[64];
};

struct Affine {
    float scale, shift, slope;
};

__device__ __forceinline__ Affine affine(const double *stats, const NormWeights *w, int ch, double inv_count) {
    const double mean = stats[ch] * inv_count;
    const double var = stats[64 + ch] * inv_count - mean * mean;
    const float scale = w->scale[ch] / sqrtf((float)var + 1e-5f);
    return {scale, w->bias[ch] - (float)mean * scale, w->slope[ch]};
}

__device__ __forceinline__ float activate(const Affine &a, float v) {
    const float y = fmaf(v, a.scale, a.shift);
    return y > 0.f ? y : a.slope * y;
}

extern "C" __global__ void normalize(float4 *__restrict__ x, const double *__restrict__ stats,
                                     const NormWeights *__restrict__ w, int positions) {
    const int og = threadIdx.x & 15;
    const double inv = 1.0 / positions;
    Affine a[4];
#pragma unroll
    for (int i = 0; i < 4; i++) a[i] = affine(stats, w, og * 4 + i, inv);
    for (int i = 0; i < 16; i++) {
        const int pos = (blockIdx.x * 16 + i) * (blockDim.x >> 4) + (threadIdx.x >> 4);
        if (pos >= positions) break;
        const float4 v = x[(size_t)pos * 16 + og];
        x[(size_t)pos * 16 + og] = make_float4(activate(a[0], v.x), activate(a[1], v.y), activate(a[2], v.z), activate(a[3], v.w));
    }
}

extern "C" __global__ void encode(const float2 *__restrict__ spec, const float4 *__restrict__ weight,
                                  const float4 *__restrict__ bias, float4 *__restrict__ out, double *stats, int frames,
                                  int bins) {
    __shared__ float4 values[8][16];
    const int time = frames + 2, freq = bins + 2, og = threadIdx.x & 15, slot = threadIdx.x >> 4;
    const int pos = blockIdx.x * 8 + slot;
    float4 v = zero4();
    if (pos < time * freq) {
        const int t = pos / freq, f = pos % freq;
        float mag = 0.f, phase = 0.f;
        if (t < frames && f < bins) {
            const float2 s = spec[(size_t)t * bins + f];
            mag = log1pf(sqrtf(s.x * s.x + s.y * s.y));
            phase = atan2f(s.y, s.x);
        }
        v = bias[og];
        axpy(v, mag, weight[og]);
        axpy(v, phase, weight[16 + og]);
        out[(size_t)pos * 16 + og] = v;
    }
    values[slot][og] = v;
    __syncthreads();
    const int ch = threadIdx.x & 63;
    double total = 0.0;
    for (int s = 0; s < 8; s++) {
        const double m = reinterpret_cast<const float *>(values[s])[ch];
        total += threadIdx.x < 64 ? m : m * m;
    }
    atomicAdd(stats + threadIdx.x, total);
}

struct Heads {
    NormWeights norm[2];
    float weight[3][64];
    float bias[3];
};

extern "C" __global__ void decode(const float *__restrict__ mag, const float *__restrict__ phase,
                                  const double *__restrict__ mag_stats, const double *__restrict__ phase_stats,
                                  const Heads *__restrict__ w, float2 *__restrict__ out, int positions, int freq,
                                  int bins, int first, int frames) {
    __shared__ Affine table[2][64];
    const double inv = 1.0 / positions;
    if (threadIdx.x < 128) {
        const int d = threadIdx.x >> 6, ch = threadIdx.x & 63;
        table[d][ch] = affine(d ? phase_stats : mag_stats, w->norm + d, ch, inv);
    }
    __syncthreads();
    for (int i = 0; i < 4; i++) {
        const int pos = (blockIdx.x * 4 + i) * blockDim.x + threadIdx.x;
        if (pos >= frames * bins) break;
        const size_t src = ((size_t)(first + pos / bins) * freq + pos % bins) * 64;
        float m = w->bias[0], re = w->bias[1], im = w->bias[2];
        for (int ch = 0; ch < 64; ch++) {
            m = fmaf(activate(table[0][ch], mag[src + ch]), w->weight[0][ch], m);
            const float p = activate(table[1][ch], phase[src + ch]);
            re = fmaf(p, w->weight[1][ch], re);
            im = fmaf(p, w->weight[2][ch], im);
        }
        const float amp = m > 0.f ? expm1f(m) : 0.f;
        const float norm = sqrtf(re * re + im * im);
        out[pos] = norm > 0.f ? make_float2(amp * (re / norm), amp * (im / norm)) : make_float2(amp, 0.f);
    }
}
