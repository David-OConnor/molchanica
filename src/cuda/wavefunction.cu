// Samples Molden wavefunctions on a regular grid, one thread per point. Mirrors
// `bio_files::molden` (screening, normalized shells, solid harmonics) in f32.

// Orbitals accumulated per pass by the density kernel. Must match `CHUNK` in `wavefunction/gpu.rs`.
#define WF_DENSITY_CHUNK 16

__device__ __forceinline__ float wf_ipow(float x, int n) {
    float r = 1.f;
    for (int i = 0; i < n; i++) {
        r *= x;
    }
    return r;
}

// acc[c] += row[c] * v. Rows are 16-byte aligned when CHUNK is a multiple of 4.
template <int CHUNK>
__device__ __forceinline__ void wf_accumulate(float (&acc)[CHUNK], const float* __restrict__ row, float v) {
    if constexpr (CHUNK % 4 == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
#pragma unroll
        for (int c = 0; c < CHUNK / 4; c++) {
            const float4 q = __ldg(row4 + c);
            acc[4 * c] += q.x * v;
            acc[4 * c + 1] += q.y * v;
            acc[4 * c + 2] += q.z * v;
            acc[4 * c + 3] += q.w * v;
        }
    } else {
#pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            acc[c] += __ldg(row + c) * v;
        }
    }
}

// Orbitals are processed CHUNK at a time so accumulators stay in registers; basis functions are
// recomputed per chunk. `orbital_coefs` is `[function * width + orbital]`, with `width` a multiple
// of CHUNK. SQUARE gives sum(weight * value²); otherwise the sum of amplitudes.
template <int CHUNK, bool SQUARE>
__device__ void wf_sample(
    float* __restrict__ out,
    const float* __restrict__ centers,
    const int* __restrict__ ls,
    const int* __restrict__ pures,
    const float* __restrict__ cutoffs,
    const int* __restrict__ prim_starts,
    const int* __restrict__ fn_starts,
    const float* __restrict__ exps,
    const float* __restrict__ coefs,
    const float* __restrict__ factors,
    const int* __restrict__ powers,
    const float* __restrict__ orbital_coefs,
    const float* __restrict__ weights,
    float ox, float oy, float oz,
    float sx, float sy, float sz,
    int nx, int ny,
    int start, int count,
    int n_shells, int width
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }

    const int point = start + idx;
    const float px = ox + sx * (point % nx);
    const float py = oy + sy * ((point / nx) % ny);
    const float pz = oz + sz * (point / (nx * ny));

    float total = 0.f;
    for (int o0 = 0; o0 < width; o0 += CHUNK) {
        float acc[CHUNK];
#pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            acc[c] = 0.f;
        }

        for (int s = 0; s < n_shells; s++) {
            const float x = px - centers[3 * s];
            const float y = py - centers[3 * s + 1];
            const float z = pz - centers[3 * s + 2];
            const float r2 = x * x + y * y + z * z;
            if (r2 > cutoffs[s]) {
                continue;
            }

            float radial = 0.f;
            for (int p = prim_starts[s]; p < prim_starts[s + 1]; p++) {
                radial += coefs[p] * __expf(-exps[p] * r2);
            }

            const int l = ls[s];
            const int f = fn_starts[s];
            const float* row = orbital_coefs + f * width + o0;

            if (pures[s]) {
                // Regular solid harmonics r^l P_l^m(z/r) exp(i m phi), without the Condon-Shortley phase.
                float re = 1.f;
                float im = 0.f;
                for (int m = 0; m <= l; m++) {
                    float prev = 0.f;
                    float curr = 1.f;
                    for (int n = m + 1; n <= l; n++) {
                        const float next = ((float)(2 * n - 1) * z * curr - (float)(n + m - 1) * r2 * prev) / (float)(n - m);
                        prev = curr;
                        curr = next;
                    }
                    const int c = m == 0 ? 0 : 2 * m - 1;
                    wf_accumulate<CHUNK>(acc, row + c * width, radial * curr * re * factors[f + c]);
                    if (m > 0) {
                        wf_accumulate<CHUNK>(acc, row + (c + 1) * width, radial * curr * im * factors[f + c + 1]);
                    }
                    const float k = (float)(2 * m + 1);
                    const float re_next = k * (x * re - y * im);
                    im = k * (y * re + x * im);
                    re = re_next;
                }
            } else {
                const int n_comp = (l + 1) * (l + 2) / 2;
                for (int c = 0; c < n_comp; c++) {
                    const int* pw = powers + 3 * (f + c);
                    const float v = radial * factors[f + c] * wf_ipow(x, pw[0]) * wf_ipow(y, pw[1]) * wf_ipow(z, pw[2]);
                    wf_accumulate<CHUNK>(acc, row + c * width, v);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            total += SQUARE ? weights[o0 + c] * acc[c] * acc[c] : acc[c];
        }
    }

    out[point] = total;
}

#define WF_PARAMS \
    float* out, const float* centers, const int* ls, const int* pures, const float* cutoffs, \
    const int* prim_starts, const int* fn_starts, const float* exps, const float* coefs, \
    const float* factors, const int* powers, const float* orbital_coefs, const float* weights, \
    float ox, float oy, float oz, float sx, float sy, float sz, int nx, int ny, int start, \
    int count, int n_shells, int width

#define WF_ARGS \
    out, centers, ls, pures, cutoffs, prim_starts, fn_starts, exps, coefs, factors, powers, \
    orbital_coefs, weights, ox, oy, oz, sx, sy, sz, nx, ny, start, count, n_shells, width

// Weighted sum of squared orbitals: electron or spin density.
extern "C" __global__ void wavefunction_density(WF_PARAMS) {
    wf_sample<WF_DENSITY_CHUNK, true>(WF_ARGS);
}

// Signed orbital amplitude.
extern "C" __global__ void wavefunction_orbital(WF_PARAMS) {
    wf_sample<1, false>(WF_ARGS);
}
