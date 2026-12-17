#include "sm_solver.h"
#include "sm_kernels.h"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace sm {

namespace {

#define SM_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "[SoftMatterCore CUDA] %s failed at %s:%d: %s\n", \
                         #call, __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return false;                                                       \
        }                                                                       \
    } while (0)

#define SM_CUDA_CHECK_VOID(call)                                                \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "[SoftMatterCore CUDA] %s failed at %s:%d: %s\n", \
                         #call, __FILE__, __LINE__, cudaGetErrorString(err__)); \
        }                                                                       \
    } while (0)

constexpr uint32_t BLOCK_SIZE = 256;

inline uint32_t grid_blocks(uint32_t n) {
    return (n + BLOCK_SIZE - 1u) / BLOCK_SIZE;
}

template <typename T>
bool alloc_dev(T*& ptr, size_t count) {
    if (count == 0) { ptr = nullptr; return true; }
    SM_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    return true;
}

template <typename T>
void free_dev(T*& ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

// ---------------------------------------------------------------------------
// Opt-In Emitter Spawning Kernel (FEAT_SOURCES_SINKS)
// ---------------------------------------------------------------------------
__global__ void k_emit_particles(
    uint32_t start_idx, uint32_t to_spawn,
    uint32_t seq_start, uint32_t next_pid_start,
    EmitterDesc em, SimParams params,
    const MaterialClass* __restrict__ mats,
    Float4* __restrict__ pos_h,
    Float4* __restrict__ vel_mass,
    Float4* __restrict__ vel_eval,
    Float4* __restrict__ force_density,
    Float4* __restrict__ pressure_visc,
    Uint4* __restrict__ mat_body_flags,
    uint32_t* __restrict__ particle_id,
    float* __restrict__ state_channels,
    uint32_t max_bonds_per_particle,
    uint32_t* __restrict__ bond_partner,
    uint32_t* __restrict__ bond_type_flags,
    Float4* __restrict__ phase_latent,
    Float4* __restrict__ active_react,
    Float4* __restrict__ optical_brdf) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= to_spawn) return;

    const uint32_t idx = start_idx + k;
    const uint32_t mid = (em.mat_body_active.x < params.features.y) ? em.mat_body_active.x : 0u;
    const MaterialClass mat = mats[mid];

    float ox, oy, oz;
    sample_emitter_disk(em, seq_start + k, ox, oy, oz);
    const float use_h = (em.mass_h_moist_acc.y > 0.0f) ? em.mass_h_moist_acc.y : params.cell_size_h.z;

    pos_h[idx]          = Float4{ox, oy, oz, use_h};
    vel_mass[idx]       = Float4{em.vel_rate.x, em.vel_rate.y, em.vel_rate.z, em.mass_h_moist_acc.x};
    vel_eval[idx]       = Float4{em.vel_rate.x, em.vel_rate.y, em.vel_rate.z, 0.0f};
    force_density[idx]  = Float4{0.0f, 0.0f, 0.0f, mat.rest_density};
    pressure_visc[idx]  = Float4{0.0f, mat.viscosity, 0.0f, 10.0f};
    mat_body_flags[idx] = Uint4{mid, em.mat_body_active.y, em.mat_body_active.w, PFLAG_ACTIVE | PFLAG_FLUID_PHASE};
    particle_id[idx]    = next_pid_start + k;

    const uint32_t flags = params.features.x;
    if ((flags & FEAT_STATE_DIFFUSION) && state_channels != nullptr) {
        const size_t max_p = params.counts.y;
        const uint32_t C   = params.counts.w;
        if (C > CHAN_TEMPERATURE) {
            const float T = (em.dir_temp.w > 0.0f) ? em.dir_temp.w : params.ambient_params.x;
            state_channels[static_cast<size_t>(CHAN_TEMPERATURE) * max_p + idx] = T;
        }
        if (C > CHAN_MOISTURE) {
            state_channels[static_cast<size_t>(CHAN_MOISTURE) * max_p + idx] = em.mass_h_moist_acc.z;
        }
    }
    if ((flags & FEAT_FIBROUS_SOLIDS) && bond_partner != nullptr) {
        const size_t base = static_cast<size_t>(idx) * max_bonds_per_particle;
        for (uint32_t b = 0; b < max_bonds_per_particle; ++b) {
            bond_partner[base + b]    = INVALID_INDEX;
            bond_type_flags[base + b] = 0u;
        }
    }
    if ((flags & FEAT_PHASE_CHANGE) && phase_latent != nullptr) {
        phase_latent[idx] = Float4{1.0f, 1.0f, 1.0f, 0.0f};
    }
    if ((flags & FEAT_ACTIVE_BEHAVIOUR) && active_react != nullptr) {
        active_react[idx] = Float4{0.0f, 0.0f, 1.0f, 0.0f};
        optical_brdf[idx] = Float4{mat.albedo_r, mat.albedo_g, mat.albedo_b, mat.roughness};
    }
}

// ---------------------------------------------------------------------------
// Spatial Hash Binning + Optional Sentinel-Bucket Sink Retirement
// ---------------------------------------------------------------------------
__global__ void k_bin_particles(uint32_t N, uint32_t G, SimParams params,
                                const SinkDesc* __restrict__ sinks,
                                const Float4* __restrict__ pos_h,
                                const Float4* __restrict__ vel_mass,
                                const Uint4* __restrict__ mat_body_flags,
                                uint32_t* __restrict__ grid_cell,
                                uint32_t* __restrict__ grid_local_idx,
                                uint32_t* __restrict__ cell_count,
                                float* __restrict__ sink_mass_accum) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const Float4 p = pos_h[i];
    const Uint4 mbf = mat_body_flags[i];
    const bool retired = (mbf.w & PFLAG_ACTIVE) == 0u;
    bool sunk = false;
    const uint32_t num_sinks = params.features.w;
    if (!retired && (params.features.x & FEAT_SOURCES_SINKS) && sinks != nullptr && num_sinks > 0u) {
        const uint32_t mid = mbf.x;
        for (uint32_t s = 0; s < num_sinks; ++s) {
            if (point_in_sink(sinks[s], p.x, p.y, p.z, mid)) {
                sunk = true;
                break;
            }
        }
    }
    uint32_t cell;
    if (retired) {
        cell = G;
    } else if (sunk) {
        cell = G;
        if (sink_mass_accum != nullptr) {
            atomicAdd(sink_mass_accum, vel_mass[i].w);
        }
    } else {
        cell = static_cast<uint32_t>(
            pos_to_cell(p.x, p.y, p.z, params.domain_min, params.cell_size_h.y, params.grid_res));
    }
    grid_cell[i]      = cell;
    grid_local_idx[i] = atomicAdd(&cell_count[cell], 1u);
}

__global__ void k_compute_old_to_new(uint32_t N,
                                     const uint32_t* __restrict__ grid_cell,
                                     const uint32_t* __restrict__ grid_local_idx,
                                     const uint32_t* __restrict__ cell_offset,
                                     uint32_t* __restrict__ old_to_new) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    old_to_new[i] = cell_offset[grid_cell[i]] + grid_local_idx[i];
}

__global__ void k_scatter_core(uint32_t N, uint32_t new_active,
                               const uint32_t* __restrict__ old_to_new,
                               const Float4* __restrict__ src_pos, Float4* __restrict__ dst_pos,
                               const Float4* __restrict__ src_vel, Float4* __restrict__ dst_vel,
                               const Float4* __restrict__ src_veval, Float4* __restrict__ dst_veval,
                               const Float4* __restrict__ src_fd, Float4* __restrict__ dst_fd,
                               const Float4* __restrict__ src_pv, Float4* __restrict__ dst_pv,
                               const Uint4* __restrict__ src_mbf, Uint4* __restrict__ dst_mbf,
                               const uint32_t* __restrict__ src_pid, uint32_t* __restrict__ dst_pid) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint32_t j = old_to_new[i];
    if (j >= new_active) return;
    dst_pos[j]   = src_pos[i];
    dst_vel[j]   = src_vel[i];
    dst_veval[j] = src_veval[i];
    dst_fd[j]    = src_fd[i];
    dst_pv[j]    = src_pv[i];
    dst_mbf[j]   = src_mbf[i];
    dst_pid[j]   = src_pid[i];
}

template <typename T>
__global__ void k_scatter_array(uint32_t N, uint32_t new_active,
                                const uint32_t* __restrict__ old_to_new,
                                const T* __restrict__ src,
                                T* __restrict__ dst) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint32_t j = old_to_new[i];
    if (j < new_active) dst[j] = src[i];
}

__global__ void k_scatter_and_remap_bonds(
    uint32_t N, uint32_t new_active, uint32_t K, bool has_deform,
    const uint32_t* __restrict__ old_to_new,
    const uint32_t* __restrict__ src_partner, uint32_t* __restrict__ dst_partner,
    const float* __restrict__ src_restlen, float* __restrict__ dst_restlen,
    const float* __restrict__ src_stiff, float* __restrict__ dst_stiff,
    const float* __restrict__ src_limit, float* __restrict__ dst_limit,
    const float* __restrict__ src_damp, float* __restrict__ dst_damp,
    const uint32_t* __restrict__ src_tf, uint32_t* __restrict__ dst_tf,
    const float* __restrict__ src_dmg, float* __restrict__ dst_dmg,
    const float* __restrict__ src_pl, float* __restrict__ dst_pl) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint32_t new_i = old_to_new[i];
    if (new_i >= new_active) return;
    const size_t src_base = static_cast<size_t>(i) * K;
    const size_t dst_base = static_cast<size_t>(new_i) * K;
    for (uint32_t b = 0; b < K; ++b) {
        const uint32_t old_p = src_partner[src_base + b];
        uint32_t new_p = INVALID_INDEX;
        uint32_t tf    = src_tf[src_base + b];
        if (old_p != INVALID_INDEX && old_p < N) {
            const uint32_t mapped = old_to_new[old_p];
            if (mapped < new_active) {
                new_p = mapped;
            } else {
                tf = (tf & ~BFLAG_INTACT) | BFLAG_BROKEN;
            }
        }
        dst_partner[dst_base + b] = new_p;
        dst_restlen[dst_base + b] = src_restlen[src_base + b];
        dst_stiff[dst_base + b]   = src_stiff[src_base + b];
        dst_limit[dst_base + b]   = src_limit[src_base + b];
        dst_damp[dst_base + b]    = src_damp[src_base + b];
        dst_tf[dst_base + b]      = tf;
        if (has_deform) {
            dst_dmg[dst_base + b] = src_dmg[src_base + b];
            dst_pl[dst_base + b]  = src_pl[src_base + b];
        }
    }
}

// ---------------------------------------------------------------------------
// Density & Tait EOS Pressure
// ---------------------------------------------------------------------------
__global__ void k_density_pressure(
    uint32_t N, SimParams params,
    const MaterialClass* __restrict__ mats,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Uint4* __restrict__ mat_body_flags,
    const uint32_t* __restrict__ cell_offset,
    const uint32_t* __restrict__ cell_count,
    Float4* __restrict__ force_density,
    Float4* __restrict__ pressure_visc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const Float4 pi = pos_h[i];
    const float  hi = pi.w;
    const uint32_t mid = mat_body_flags[i].x;
    const MaterialClass mat = mats[mid];

    const Int4 gres = params.grid_res;
    const float inv_cell = params.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params.cell_size_h.w);

    int32_t cx = static_cast<int32_t>(floorf((pi.x - params.domain_min.x) * inv_cell));
    int32_t cy = static_cast<int32_t>(floorf((pi.y - params.domain_min.y) * inv_cell));
    int32_t cz = static_cast<int32_t>(floorf((pi.z - params.domain_min.z) * inv_cell));
    cx = max(0, min(cx, gres.x - 1));
    cy = max(0, min(cy, gres.y - 1));
    cz = max(0, min(cz, gres.z - 1));

    float rho = 0.0f;
    for (int32_t dz = -1; dz <= 1; ++dz) {
        const int32_t nz = cz + dz;
        if (nz < 0 || nz >= gres.z) continue;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = cy + dy;
            if (ny < 0 || ny >= gres.y) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const int32_t nx = cx + dx;
                if (nx < 0 || nx >= gres.x) continue;

                const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                const uint32_t start = cell_offset[cell];
                const uint32_t end   = start + cell_count[cell];

                for (uint32_t j = start; j < end; ++j) {
                    const Float4 pj = pos_h[j];
                    const float rx = pi.x - pj.x;
                    const float ry = pi.y - pj.y;
                    const float rz = pi.z - pj.z;
                    const float r2 = rx * rx + ry * ry + rz * rz;
                    const float hmax = sm_max(hi, pj.w);
                    if (r2 < hmax * hmax) {
                        const float r = sqrtf(r2);
                        const float mj = vel_mass[j].w;
                        rho += mj * sph_W_sym(r, hi, pj.w, ktype);
                    }
                }
            }
        }
    }

    const float safe_rho = sm_max(rho, 1e-3f * mat.rest_density);
    const float P  = tait_pressure(safe_rho, mat.rest_density, mat.eos_stiffness, mat.eos_gamma);
    const float cs = sqrtf(sm_max(mat.eos_stiffness * mat.eos_gamma / sm_max(mat.rest_density, 1e-3f), 1.0f));

    force_density[i].w = safe_rho;
    pressure_visc[i]   = Float4{P, mat.viscosity, 0.0f, cs};
}

// ---------------------------------------------------------------------------
// Opt-In Surface Normals (Akinci) + Non-Newtonian Shear Rate Viscosity
// ---------------------------------------------------------------------------
__global__ void k_surface_and_shear(
    uint32_t N, SimParams params,
    const MaterialClass* __restrict__ mats,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Float4* __restrict__ force_density,
    const Uint4* __restrict__ mat_body_flags,
    const uint32_t* __restrict__ cell_offset,
    const uint32_t* __restrict__ cell_count,
    Float4* __restrict__ surface_normal,
    float* __restrict__ shear_rate,
    Float4* __restrict__ pressure_visc) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const bool do_st = (params.features.x & FEAT_SURFACE_TENSION) != 0;
    const bool do_nn = (params.features.x & FEAT_NON_NEWTONIAN) != 0;

    const Float4 pi   = pos_h[i];
    const Float4 vi   = vel_mass[i];
    const float  hi   = pi.w;
    const Uint4  mbfi = mat_body_flags[i];
    const uint32_t midi = mbfi.x;
    const bool is_fluid_i = (mbfi.w & PFLAG_FLUID_PHASE) != 0;

    const Int4 gres = params.grid_res;
    const float inv_cell = params.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params.cell_size_h.w);

    int32_t cx = static_cast<int32_t>(floorf((pi.x - params.domain_min.x) * inv_cell));
    int32_t cy = static_cast<int32_t>(floorf((pi.y - params.domain_min.y) * inv_cell));
    int32_t cz = static_cast<int32_t>(floorf((pi.z - params.domain_min.z) * inv_cell));
    cx = max(0, min(cx, gres.x - 1));
    cy = max(0, min(cy, gres.y - 1));
    cz = max(0, min(cz, gres.z - 1));

    float snx = 0.0f, sny = 0.0f, snz = 0.0f;
    float L00 = 0, L01 = 0, L02 = 0;
    float L10 = 0, L11 = 0, L12 = 0;
    float L20 = 0, L21 = 0, L22 = 0;

    for (int32_t dz = -1; dz <= 1; ++dz) {
        const int32_t nz = cz + dz;
        if (nz < 0 || nz >= gres.z) continue;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = cy + dy;
            if (ny < 0 || ny >= gres.y) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const int32_t nx = cx + dx;
                if (nx < 0 || nx >= gres.x) continue;

                const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                const uint32_t start = cell_offset[cell];
                const uint32_t end   = start + cell_count[cell];

                for (uint32_t j = start; j < end; ++j) {
                    if (j == i) continue;
                    const Float4 pj = pos_h[j];
                    const float rx = pi.x - pj.x;
                    const float ry = pi.y - pj.y;
                    const float rz = pi.z - pj.z;
                    const float r2 = rx * rx + ry * ry + rz * rz;
                    const float hmax = sm_max(hi, pj.w);
                    if (r2 >= hmax * hmax || r2 < 1e-16f) continue;

                    const float r    = sqrtf(r2);
                    const float mj   = vel_mass[j].w;
                    const float rhoj = force_density[j].w;
                    const float volj = mj / rhoj;
                    const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                    const float gx = gfac * rx;
                    const float gy = gfac * ry;
                    const float gz = gfac * rz;

                    const Uint4 mbfj = mat_body_flags[j];
                    if (do_st && is_fluid_i && (mbfj.w & PFLAG_FLUID_PHASE) && mbfj.x == midi) {
                        // Outward surface normal: n_i = -h * sum (m_j / rho_j) * grad_i W_ij
                        snx -= hi * volj * gx;
                        sny -= hi * volj * gy;
                        snz -= hi * volj * gz;
                    }
                    if (do_nn) {
                        const Float4 vj = vel_mass[j];
                        const float dvx = vj.x - vi.x;
                        const float dvy = vj.y - vi.y;
                        const float dvz = vj.z - vi.z;
                        L00 += volj * dvx * gx; L01 += volj * dvx * gy; L02 += volj * dvx * gz;
                        L10 += volj * dvy * gx; L11 += volj * dvy * gy; L12 += volj * dvy * gz;
                        L20 += volj * dvz * gx; L21 += volj * dvz * gy; L22 += volj * dvz * gz;
                    }
                }
            }
        }
    }

    if (do_st && surface_normal != nullptr) {
        surface_normal[i] = Float4{snx, sny, snz, sqrtf(snx * snx + sny * sny + snz * snz)};
    }
    if (do_nn && shear_rate != nullptr) {
        const float E00 = L00, E11 = L11, E22 = L22;
        const float E01 = 0.5f * (L01 + L10);
        const float E02 = 0.5f * (L02 + L20);
        const float E12 = 0.5f * (L12 + L21);
        const float trE2 = E00 * E00 + E11 * E11 + E22 * E22 + 2.0f * (E01 * E01 + E02 * E02 + E12 * E12);
        const float gdot = sqrtf(sm_max(2.0f * trE2, 0.0f));
        shear_rate[i] = gdot;
        pressure_visc[i].y = non_newtonian_viscosity(mats[midi], gdot);
    }
}

// ---------------------------------------------------------------------------
// Opt-In Hidden-State Diffusion (FEAT_STATE_DIFFUSION, Double-Buffered)
// ---------------------------------------------------------------------------
__global__ void k_state_diffusion(
    uint32_t N, SimParams params, float dt,
    const MaterialClass* __restrict__ mats,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Float4* __restrict__ force_density,
    const Uint4* __restrict__ mat_body_flags,
    const uint32_t* __restrict__ cell_offset,
    const uint32_t* __restrict__ cell_count,
    const float* __restrict__ src_state,
    float* __restrict__ dst_state) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const uint32_t C    = params.counts.w;
    const size_t stride = params.counts.y;
    const Float4 pi   = pos_h[i];
    const float  hi   = pi.w;
    const float  rhoi = force_density[i].w;
    const Uint4  mbfi = mat_body_flags[i];
    const uint32_t midi = mbfi.x;
    const MaterialClass mati = mats[midi];

    const Int4 gres = params.grid_res;
    const float inv_cell = params.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params.cell_size_h.w);

    int32_t cx = static_cast<int32_t>(floorf((pi.x - params.domain_min.x) * inv_cell));
    int32_t cy = static_cast<int32_t>(floorf((pi.y - params.domain_min.y) * inv_cell));
    int32_t cz = static_cast<int32_t>(floorf((pi.z - params.domain_min.z) * inv_cell));
    cx = max(0, min(cx, gres.x - 1));
    cy = max(0, min(cy, gres.y - 1));
    cz = max(0, min(cz, gres.z - 1));

    float dphi[MAX_STATE_CHANNELS];
    for (uint32_t c = 0; c < C; ++c) dphi[c] = 0.0f;
    const float inv_rho_cp = 1.0f / sm_max(rhoi * mati.specific_heat, 1e-3f);

    for (int32_t dz = -1; dz <= 1; ++dz) {
        const int32_t nz = cz + dz;
        if (nz < 0 || nz >= gres.z) continue;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = cy + dy;
            if (ny < 0 || ny >= gres.y) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const int32_t nx = cx + dx;
                if (nx < 0 || nx >= gres.x) continue;

                const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                const uint32_t start = cell_offset[cell];
                const uint32_t end   = start + cell_count[cell];

                for (uint32_t j = start; j < end; ++j) {
                    if (j == i) continue;
                    const Float4 pj = pos_h[j];
                    const float rx = pi.x - pj.x;
                    const float ry = pi.y - pj.y;
                    const float rz = pi.z - pj.z;
                    const float r2 = rx * rx + ry * ry + rz * rz;
                    const float hmax = sm_max(hi, pj.w);
                    if (r2 >= hmax * hmax || r2 < 1e-16f) continue;

                    const float r    = sqrtf(r2);
                    const float mj   = vel_mass[j].w;
                    const float rhoj = force_density[j].w;
                    const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                    const float eps2 = 0.01f * hmax * hmax;
                    const float w_lap = 2.0f * (mj / rhoj) * (gfac * r2 / (r2 + eps2));

                    const Uint4 mbfj = mat_body_flags[j];
                    const uint32_t midj = mbfj.x;
                    const MaterialClass matj = mats[midj];

                    const float k_eff = harmonic_mean(mati.thermal_conductivity, matj.thermal_conductivity);
                    if (k_eff > 0.0f) {
                        const float Ti = src_state[CHAN_TEMPERATURE * stride + i];
                        const float Tj = src_state[CHAN_TEMPERATURE * stride + j];
                        dphi[CHAN_TEMPERATURE] += inv_rho_cp * k_eff * (Ti - Tj) * w_lap;
                    }

                    const bool same_comp = (mbfi.z == mbfj.z) || materials_can_adhere(mati, midi, matj, midj);
                    if (same_comp && C > 1u) {
                        const float D_eff = harmonic_mean(mati.moisture_diffusivity, matj.moisture_diffusivity);
                        if (D_eff > 0.0f) {
                            for (uint32_t c = 1u; c < C; ++c) {
                                const float phii = src_state[c * stride + i];
                                const float phij = src_state[c * stride + j];
                                dphi[c] += D_eff * (phii - phij) * w_lap;
                            }
                        }
                    }
                }
            }
        }
    }

    if (mati.ambient_exchange > 0.0f) {
        const float Ti = src_state[CHAN_TEMPERATURE * stride + i];
        dphi[CHAN_TEMPERATURE] += mati.ambient_exchange * (params.ambient_params.x - Ti);
        if (C > CHAN_MOISTURE) {
            const float wi = src_state[CHAN_MOISTURE * stride + i];
            dphi[CHAN_MOISTURE] += mati.ambient_exchange * (params.ambient_params.y - wi);
        }
    }

    const bool is_fixed = (mbfi.w & PFLAG_FIXED) != 0;
    for (uint32_t c = 0; c < C; ++c) {
        float val = src_state[c * stride + i];
        if (!is_fixed) {
            val += dt * dphi[c];
            val = (c == CHAN_TEMPERATURE) ? sm_max(val, 1.0f) : sm_clamp(val, 0.0f, 1.0f);
        }
        dst_state[c * stride + i] = val;
    }
}

// ---------------------------------------------------------------------------
// Opt-In Phase Change & Active Particle Reactions (FEAT_PHASE_CHANGE | FEAT_ACTIVE_BEHAVIOUR)
// ---------------------------------------------------------------------------
__global__ void k_phase_and_reactions(
    uint32_t N, SimParams params, float dt,
    const MaterialClass* __restrict__ mats,
    Uint4* __restrict__ mat_body_flags,
    Float4* __restrict__ pressure_visc,
    float* __restrict__ state_channels,
    Float4* __restrict__ phase_latent,
    Float4* __restrict__ active_react,
    Float4* __restrict__ optical_brdf) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const uint32_t flags  = params.features.x;
    const bool has_diff   = (flags & FEAT_STATE_DIFFUSION) != 0 && state_channels != nullptr;
    const bool has_phase  = (flags & FEAT_PHASE_CHANGE) != 0 && phase_latent != nullptr;
    const bool has_act    = (flags & FEAT_ACTIVE_BEHAVIOUR) != 0 && active_react != nullptr;
    const size_t stride = params.counts.y;
    const uint32_t C    = params.counts.w;

    const uint32_t mid = mat_body_flags[i].x;
    const MaterialClass mat = mats[mid];

    float temp_K   = has_diff ? state_channels[CHAN_TEMPERATURE * stride + i] : params.ambient_params.x;
    float moisture = (has_diff && C > CHAN_MOISTURE) ? state_channels[CHAN_MOISTURE * stride + i] : params.ambient_params.y;
    uint32_t pflags = mat_body_flags[i].w;
    Float4 phase_lat = has_phase ? phase_latent[i] : Float4{0, 0, 0, 0};
    Float4 act_react = has_act   ? active_react[i] : Float4{0, 0, 1, 0};
    Float4 opt_brdf  = has_act   ? optical_brdf[i] : Float4{mat.albedo_r, mat.albedo_g, mat.albedo_b, mat.roughness};
    float mu_eff     = pressure_visc[i].y;

    update_phase_and_reactions_particle(dt, flags, mat, temp_K, moisture, pflags,
                                        phase_lat, act_react, opt_brdf, mu_eff);

    if (has_diff && !(pflags & PFLAG_FIXED)) {
        state_channels[CHAN_TEMPERATURE * stride + i] = temp_K;
        if (C > CHAN_MOISTURE) {
            state_channels[CHAN_MOISTURE * stride + i] = moisture;
        }
    }
    mat_body_flags[i].w = pflags;
    pressure_visc[i].y  = mu_eff;
    if (has_phase) phase_latent[i] = phase_lat;
    if (has_act) {
        active_react[i] = act_react;
        optical_brdf[i] = opt_brdf;
    }
}

// ---------------------------------------------------------------------------
// Opt-In Kinematic Geometric Cutting Kernel (FEAT_PERMANENT_DEFORM)
// ---------------------------------------------------------------------------
__global__ void k_apply_cutting(
    uint32_t N, uint32_t K, CuttingBladeDesc blade,
    const Float4* __restrict__ pos_h,
    const uint32_t* __restrict__ bond_partner,
    const float* __restrict__ bond_restlen,
    const float* __restrict__ bond_stiffness,
    uint32_t* __restrict__ bond_type_flags,
    Uint4* __restrict__ mat_body_flags,
    float* __restrict__ reaction_accum) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const Float4 pi = pos_h[i];
    const size_t base = static_cast<size_t>(i) * K;
    const float r2_cut = blade.p1.w * blade.p1.w;
    bool particle_cut = false;

    const float mx0 = 0.5f * (blade.p0.x + blade.prev_p0.x);
    const float my0 = 0.5f * (blade.p0.y + blade.prev_p0.y);
    const float mz0 = 0.5f * (blade.p0.z + blade.prev_p0.z);
    const float mx1 = 0.5f * (blade.p1.x + blade.prev_p1.x);
    const float my1 = 0.5f * (blade.p1.y + blade.prev_p1.y);
    const float mz1 = 0.5f * (blade.p1.z + blade.prev_p1.z);

    const float bvx = blade.p0.x - blade.prev_p0.x;
    const float bvy = blade.p0.y - blade.prev_p0.y;
    const float bvz = blade.p0.z - blade.prev_p0.z;
    const float bvlen = sqrtf(bvx * bvx + bvy * bvy + bvz * bvz);

    for (uint32_t b = 0; b < K; ++b) {
        const uint32_t j = bond_partner[base + b];
        if (j == INVALID_INDEX || j >= N) continue;
        uint32_t tf = bond_type_flags[base + b];
        if (!(tf & BFLAG_INTACT)) continue;

        const Float4 pj = pos_h[j];
        float d2_min = segment_segment_dist2(
            pi.x, pi.y, pi.z, pj.x, pj.y, pj.z,
            blade.p0.x, blade.p0.y, blade.p0.z,
            blade.p1.x, blade.p1.y, blade.p1.z);
        const float d2_mid = segment_segment_dist2(
            pi.x, pi.y, pi.z, pj.x, pj.y, pj.z,
            mx0, my0, mz0, mx1, my1, mz1);
        if (d2_mid < d2_min) d2_min = d2_mid;

        if (d2_min <= r2_cut) {
            const float f_res = 0.5f * bond_stiffness[base + b] * bond_restlen[base + b] * 0.05f;
            if (reaction_accum != nullptr) {
                if (bvlen > 1e-9f) {
                    atomicAdd(&reaction_accum[0], -f_res * (bvx / bvlen));
                    atomicAdd(&reaction_accum[1], -f_res * (bvy / bvlen));
                    atomicAdd(&reaction_accum[2], -f_res * (bvz / bvlen));
                } else {
                    atomicAdd(&reaction_accum[1], f_res);
                }
                atomicAdd(&reaction_accum[3], 0.5f);
            }
            bond_type_flags[base + b] = (tf & ~BFLAG_INTACT) | BFLAG_CUT | BFLAG_BROKEN;
            particle_cut = true;
        }
    }
    if (particle_cut) {
        mat_body_flags[i].w |= PFLAG_CUT_SURFACE;
    }
}

// ---------------------------------------------------------------------------
// Gather-Only Forces (SPH + Surface Tension + Contact Friction + Phase 2 Bonds + Walls)
// ---------------------------------------------------------------------------
__global__ void k_compute_forces(
    uint32_t N, SimParams params, float dt,
    const MaterialClass* __restrict__ mats,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Float4* __restrict__ pressure_visc,
    Uint4* __restrict__ mat_body_flags,
    const Float4* __restrict__ surface_normal,
    const Float4* __restrict__ phase_latent,
    const Float4* __restrict__ active_react,
    const uint32_t* __restrict__ cell_offset,
    const uint32_t* __restrict__ cell_count,
    const Float4* __restrict__ orientation_quat,
    const Float4* __restrict__ semi_axes,
    const SurfelDesc* __restrict__ surfels,
    const uint32_t* __restrict__ surfel_cell_offset,
    const uint32_t* __restrict__ surfel_cell_count,
    Uint4* __restrict__ surfel_binding,
    const uint32_t* __restrict__ bond_partner,
    float* __restrict__ bond_restlen,
    const float* __restrict__ bond_stiffness,
    const float* __restrict__ bond_limit,
    const float* __restrict__ bond_damping,
    uint32_t* __restrict__ bond_type_flags,
    float* __restrict__ bond_damage,
    float* __restrict__ bond_plastic,
    Float4* __restrict__ force_density) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const Float4 pi   = pos_h[i];
    const Float4 vi_m = vel_mass[i];
    const float  hi   = pi.w;
    const float  mi   = vi_m.w;
    const float  rhoi = force_density[i].w;
    const Float4 pvi  = pressure_visc[i];
    const float  Pi   = pvi.x;
    const float  mui  = pvi.y;
    const Uint4  mbfi = mat_body_flags[i];
    const uint32_t midi = mbfi.x;
    const MaterialClass mati = mats[midi];
    const bool is_fluid_i     = (mbfi.w & PFLAG_FLUID_PHASE) != 0;
    const bool non_adh_flag_i = (mbfi.w & (PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0;

    const float grav_sign = (mbfi.w & PFLAG_GAS_PHASE) ? -0.8f : 1.0f;
    float fx = grav_sign * mi * params.gravity_dt.x;
    float fy = grav_sign * mi * params.gravity_dt.y;
    float fz = grav_sign * mi * params.gravity_dt.z;

    const uint32_t flags    = params.features.x;
    const bool do_fluid     = (flags & FEAT_FLUID_SPH) != 0;
    const bool do_st        = (flags & FEAT_SURFACE_TENSION) != 0;
    const bool do_contact   = (flags & FEAT_CONTACT_FRICTION) != 0;
    const bool do_ellip     = (flags & FEAT_ELLIPSOIDAL) != 0 && orientation_quat != nullptr && semi_axes != nullptr;
    const bool do_surfels   = (flags & FEAT_SURFEL_COUPLING) != 0 && surfels != nullptr && params.p3_counts.x > 0u;
    const uint32_t ktype    = static_cast<uint32_t>(params.cell_size_h.w);
    const float safe_dt     = sm_max(dt, 1e-7f);

    if (do_fluid || do_contact || do_st || do_surfels) {
        const Int4 gres = params.grid_res;
        const float inv_cell = params.cell_size_h.y;

        int32_t cx = static_cast<int32_t>(floorf((pi.x - params.domain_min.x) * inv_cell));
        int32_t cy = static_cast<int32_t>(floorf((pi.y - params.domain_min.y) * inv_cell));
        int32_t cz = static_cast<int32_t>(floorf((pi.z - params.domain_min.z) * inv_cell));
        cx = max(0, min(cx, gres.x - 1));
        cy = max(0, min(cy, gres.y - 1));
        cz = max(0, min(cz, gres.z - 1));

        const float pi_term = Pi / (rhoi * rhoi);
        const Float4 sni = (do_st && surface_normal != nullptr) ? surface_normal[i] : Float4{0, 0, 0, 0};
        float Ti[6] = {1, 0, 0, 1, 0, 1};
        if (do_ellip) {
            ellipsoid_pressure_tensor(orientation_quat[i], semi_axes[i], rhoi, mati.rest_density, Ti);
        }
        uint32_t best_surfel = INVALID_INDEX;
        uint32_t best_sobj   = 0u;
        float    best_sd2    = 1e18f;

        for (int32_t dz = -1; dz <= 1; ++dz) {
            const int32_t nz = cz + dz;
            if (nz < 0 || nz >= gres.z) continue;
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t ny = cy + dy;
                if (ny < 0 || ny >= gres.y) continue;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t nx = cx + dx;
                    if (nx < 0 || nx >= gres.x) continue;

                    const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                    const uint32_t start = cell_offset[cell];
                    const uint32_t end   = start + cell_count[cell];

                    for (uint32_t j = start; j < end; ++j) {
                        if (j == i) continue;
                        const Float4 pj = pos_h[j];
                        const float rx = pi.x - pj.x;
                        const float ry = pi.y - pj.y;
                        const float rz = pi.z - pj.z;
                        const float r2 = rx * rx + ry * ry + rz * rz;
                        const float hmax = sm_max(hi, pj.w);
                        if (r2 >= hmax * hmax || r2 < 1e-16f) continue;

                        const float r     = sqrtf(r2);
                        const Float4 vj_m = vel_mass[j];
                        const float mj    = vj_m.w;
                        const Uint4 mbfj  = mat_body_flags[j];
                        const uint32_t midj = mbfj.x;
                        const MaterialClass matj = mats[midj];
                        const bool is_fluid_j     = (mbfj.w & PFLAG_FLUID_PHASE) != 0;
                        const bool non_adh_flag_j = (mbfj.w & (PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0;

                        const bool diff_body = (mbfi.y != mbfj.y);
                        const bool both_exposed = non_adh_flag_i && non_adh_flag_j;
                        bool non_adhering_pair = diff_body || !materials_can_adhere(mati, midi, matj, midj);
                        if (!non_adhering_pair && both_exposed) {
                            bool still_bonded = false;
                            if ((flags & FEAT_FIBROUS_SOLIDS) && bond_partner != nullptr) {
                                const uint32_t K = params.counts.z;
                                const size_t base = static_cast<size_t>(i) * K;
                                for (uint32_t b = 0; b < K; ++b) {
                                    if (bond_partner[base + b] == j &&
                                        (bond_type_flags[base + b] & BFLAG_INTACT)) {
                                        still_bonded = true;
                                        break;
                                    }
                                }
                            }
                            non_adhering_pair = !still_bonded;
                        }
                        const bool solid_contact = do_contact && (!is_fluid_i && !is_fluid_j) && non_adhering_pair;

                        if (solid_contact) {
                            const float dc = 0.55f * 0.5f * (hi + pj.w);
                            if (r < dc) {
                                const float inv_r = 1.0f / r;
                                const float nx_c = rx * inv_r;
                                const float ny_c = ry * inv_r;
                                const float nz_c = rz * inv_r;
                                const float pen  = dc - r;

                                const float rvx = vi_m.x - vj_m.x;
                                const float rvy = vi_m.y - vj_m.y;
                                const float rvz = vi_m.z - vj_m.z;
                                const float vn  = rvx * nx_c + rvy * ny_c + rvz * nz_c;

                                const float kc = 0.5f * (mati.contact_stiffness + matj.contact_stiffness);
                                const float cc = 0.5f * (mati.contact_damping + matj.contact_damping);
                                const float fn = sm_max(0.0f, kc * pen - cc * vn);

                                fx += fn * nx_c;
                                fy += fn * ny_c;
                                fz += fn * nz_c;

                                if (fn > 0.0f) {
                                    const float vtx = rvx - vn * nx_c;
                                    const float vty = rvy - vn * ny_c;
                                    const float vtz = rvz - vn * nz_c;
                                    const float vt  = sqrtf(vtx * vtx + vty * vty + vtz * vtz);
                                    if (vt > 1e-12f) {
                                        const float mu_s = sqrtf(sm_max(mati.friction_static * matj.friction_static, 0.0f));
                                        const float mu_d = sqrtf(sm_max(mati.friction_dynamic * matj.friction_dynamic, 0.0f));
                                        const float v_stict = 2.0e-3f;
                                        const bool j_fixed = (mbfj.w & PFLAG_FIXED) != 0;
                                        const float m_eff = j_fixed ? mi : ((mi * mj) / sm_max(mi + mj, 1e-12f));
                                        const float max_arrest = 0.25f * (m_eff / safe_dt) * vt;
                                        const float ft = (vt < v_stict)
                                            ? sm_min(mu_s * fn, max_arrest)
                                            : sm_min(mu_d * fn, max_arrest);
                                        const float scale = -ft / vt;
                                        fx += scale * vtx;
                                        fy += scale * vty;
                                        fz += scale * vtz;
                                    }
                                }
                            }
                            continue;
                        }

                        if (do_fluid) {
                            const float rhoj = force_density[j].w;
                            const Float4 pvj = pressure_visc[j];
                            const float Pj   = pvj.x;
                            const float muj  = pvj.y;

                            const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                            const float pj_term = Pj / (rhoj * rhoj);
                            if (do_ellip) {
                                float Tj[6] = {1, 0, 0, 1, 0, 1};
                                if (semi_axes[j].w < 0.99f) {
                                    ellipsoid_pressure_tensor(orientation_quat[j], semi_axes[j], rhoj, matj.rest_density, Tj);
                                }
                                float tix, tiy, tiz, tjx, tjy, tjz;
                                sym3x3_mul_vec(Ti, rx, ry, rz, tix, tiy, tiz);
                                sym3x3_mul_vec(Tj, rx, ry, rz, tjx, tjy, tjz);
                                const float scale = -mi * mj * gfac;
                                fx += scale * (pi_term * tix + pj_term * tjx);
                                fy += scale * (pi_term * tiy + pj_term * tjy);
                                fz += scale * (pi_term * tiz + pj_term * tjz);
                            } else {
                                const float p_coeff = -mi * mj * (pi_term + pj_term) * gfac;
                                fx += p_coeff * rx;
                                fy += p_coeff * ry;
                                fz += p_coeff * rz;
                            }

                            // Short-range incompressible anti-clumping core repulsion (CFL-safe & identically 0 for r >= 0.30*h)
                            const bool either_gas = ((mbfi.w | mbfj.w) & PFLAG_GAS_PHASE) != 0;
                            const float h_avg  = 0.5f * (hi + pj.w);
                            const float d_core = 0.33f * h_avg;
                            if (!either_gas && r < d_core) {
                                const float inv_r   = 1.0f / r;
                                const float nx_c    = rx * inv_r;
                                const float ny_c    = ry * inv_r;
                                const float nz_c    = rz * inv_r;
                                const float overlap = 1.0f - (r / d_core);
                                const float m_avg   = 0.5f * (mi + mj);
                                const float cs_avg  = 0.5f * (pvi.w + pvj.w);
                                const float k_core  = 0.85f * m_avg * cs_avg * cs_avg / h_avg;
                                const float vn = (vi_m.x - vj_m.x) * nx_c + (vi_m.y - vj_m.y) * ny_c + (vi_m.z - vj_m.z) * nz_c;
                                const float c_core  = 0.20f * sqrtf(sm_max(k_core * m_avg / d_core, 0.0f));
                                const float f_core  = k_core * overlap * overlap + (vn < 0.0f ? (-c_core * overlap * vn) : 0.0f);
                                fx += f_core * nx_c;
                                fy += f_core * ny_c;
                                fz += f_core * nz_c;
                            }

                            const float mu_eff = harmonic_mean(mui, muj);
                            if (mu_eff > 0.0f) {
                                const float eps2 = 0.01f * hmax * hmax;
                                const float v_coeff = mi * mj * (2.0f * mu_eff / (rhoi * rhoj)) * (gfac * r2 / (r2 + eps2));
                                fx += v_coeff * (vi_m.x - vj_m.x);
                                fy += v_coeff * (vi_m.y - vj_m.y);
                                fz += v_coeff * (vi_m.z - vj_m.z);
                            }

                            if (do_st && is_fluid_i) {
                                if (is_fluid_j && midj == midi && mati.surface_tension > 0.0f) {
                                    const float gamma_st = mati.surface_tension;
                                    const float Kij = (2.0f * mati.rest_density) / sm_max(rhoi + rhoj, 1e-3f);
                                    const float C_val = akinci_cohesion_C(r, hmax);
                                    const float coh_coeff = -Kij * gamma_st * mi * mj * C_val / r;
                                    const Float4 snj = surface_normal[j];
                                    const float curv_coeff = -Kij * gamma_st * mi;
                                    fx += coh_coeff * rx + curv_coeff * (sni.x - snj.x);
                                    fy += coh_coeff * ry + curv_coeff * (sni.y - snj.y);
                                    fz += coh_coeff * rz + curv_coeff * (sni.z - snj.z);
                                } else if (!is_fluid_j) {
                                    const float beta = mati.wall_adhesion + matj.wall_adhesion;
                                    if (beta > 0.0f) {
                                        const float A_val = akinci_adhesion_A(r, hmax);
                                        const float adh_coeff = -beta * mi * mj * A_val / r;
                                        fx += adh_coeff * rx;
                                        fy += adh_coeff * ry;
                                        fz += adh_coeff * rz;
                                    }
                                }
                            }
                        }
                    }
                    if (do_surfels) {
                        const uint32_t s_start = surfel_cell_offset[cell];
                        const uint32_t s_end   = s_start + surfel_cell_count[cell];
                        for (uint32_t s = s_start; s < s_end; ++s) {
                            const SurfelDesc sd = surfels[s];
                            const uint32_t smid = (sd.meta.y < params.features.y) ? sd.meta.y : 0u;
                            float sd2 = 1e18f;
                            if (evaluate_surfel_contact(pi, vi_m, hi, mati, sd, mats[smid],
                                                        safe_dt, fx, fy, fz, sd2)) {
                                if (sd2 < best_sd2) {
                                    best_sd2    = sd2;
                                    best_surfel = s;
                                    best_sobj   = sd.meta.x;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (do_surfels && surfel_binding != nullptr) {
            surfel_binding[i] = Uint4{best_surfel, best_sobj, (best_surfel != INVALID_INDEX ? 1u : 0u), 0u};
        }
    }

    // 2. Symmetric Gather-Only Anisotropic Fibrous, Hyper-Elastic, Plastic, Fracture & Muscle Bonds
    if ((flags & FEAT_FIBROUS_SOLIDS) && bond_partner != nullptr) {
        const uint32_t K = params.counts.z;
        const size_t base = static_cast<size_t>(i) * K;
        const bool has_deform = (flags & FEAT_PERMANENT_DEFORM) != 0 && bond_damage != nullptr;
        const bool has_phase  = (flags & FEAT_PHASE_CHANGE) != 0 && phase_latent != nullptr;
        const bool has_act    = (flags & FEAT_ACTIVE_BEHAVIOUR) != 0 && active_react != nullptr;
        const float melt_i = has_phase ? phase_latent[i].z : 0.0f;
        const float act_i  = has_act   ? active_react[i].x : 0.0f;
        const float cook_i = has_act   ? active_react[i].y : 0.0f;
        const float char_i = has_act   ? (1.0f - active_react[i].z) : 0.0f;
        bool any_fractured = false;

        for (uint32_t b = 0; b < K; ++b) {
            const uint32_t j = bond_partner[base + b];
            if (j == INVALID_INDEX || j >= N) continue;
            uint32_t tf = bond_type_flags[base + b];
            if (!(tf & BFLAG_INTACT)) continue;

            float L0 = bond_restlen[base + b];
            if (L0 <= 1e-12f) continue;

            const Float4 pj = pos_h[j];
            const float dx = pj.x - pi.x;
            const float dy = pj.y - pi.y;
            const float dz = pj.z - pi.z;
            const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            if (dist < 1e-12f) continue;

            const float inv_d = 1.0f / dist;
            const float nx = dx * inv_d;
            const float ny = dy * inv_d;
            const float nz = dz * inv_d;

            const Float4 vj = vel_mass[j];
            const float rel_v_axial = (vj.x - vi_m.x) * nx + (vj.y - vi_m.y) * ny + (vj.z - vi_m.z) * nz;

            const MaterialClass matj = mats[mat_body_flags[j].x];
            const float melt_avg = has_phase ? 0.5f * (melt_i + phase_latent[j].z) : 0.0f;
            const float act_avg  = has_act   ? 0.5f * (act_i  + active_react[j].x) : 0.0f;
            const float cook_avg = has_act   ? 0.5f * (cook_i + active_react[j].y) : 0.0f;
            const float char_avg = has_act   ? 0.5f * (char_i + (1.0f - active_react[j].z)) : 0.0f;

            float dmg = has_deform ? bond_damage[base + b] : 0.0f;
            float pl  = has_deform ? bond_plastic[base + b] : 0.0f;
            bool frac_now = false;

            const float f_mag = evaluate_bond_force_and_state(
                tf, L0, dmg, pl, frac_now,
                dist, bond_stiffness[base + b], bond_damping[base + b],
                bond_limit[base + b], rel_v_axial, safe_dt,
                mati, matj, melt_avg, act_avg, cook_avg, char_avg, has_deform);

            bond_type_flags[base + b] = tf;
            bond_restlen[base + b]    = L0;
            if (has_deform) {
                bond_damage[base + b]  = dmg;
                bond_plastic[base + b] = pl;
            }
            if (frac_now) any_fractured = true;

            fx += f_mag * nx;
            fy += f_mag * ny;
            fz += f_mag * nz;
        }
        if (any_fractured) {
            mat_body_flags[i].w |= PFLAG_FRACTURED_SURFACE;
        }
    }

    // 3. Domain Boundary Penalty Walls + Optional Wall Coulomb Friction & Floor Wetting
    const float kw      = params.boundary_params.x;
    const float dw      = params.boundary_params.y;
    const float wall_mu = params.boundary_params.z;
    const float margin  = 0.5f * hi;

    auto apply_wall_friction = [&](float fn, float& ft1, float& ft2, float v1, float v2) {
        if (fn <= 0.0f || wall_mu <= 0.0f) return;
        const float req1 = -ft1 - (mi / safe_dt) * v1;
        const float req2 = -ft2 - (mi / safe_dt) * v2;
        const float req_mag = sqrtf(req1 * req1 + req2 * req2);
        const float vt = sqrtf(v1 * v1 + v2 * v2);
        const float max_f = wall_mu * fn;
        if (vt < 1.0e-3f && req_mag <= max_f) {
            ft1 += req1;
            ft2 += req2;
        } else if (vt > 1e-12f) {
            const float s = -max_f / vt;
            ft1 += s * v1;
            ft2 += s * v2;
        } else if (req_mag > 1e-12f) {
            const float s = max_f / req_mag;
            ft1 += s * req1;
            ft2 += s * req2;
        }
    };

    auto wall_normal_force = [&](float pen, float v_into_wall) -> float {
        const float f_el = kw * pen;
        const float dw_eff = sm_min(dw, 0.5f * mi / safe_dt);
        return sm_max(0.0f, f_el + dw_eff * v_into_wall);
    };

    if (pi.x < params.domain_min.x + margin) {
        const float fn = wall_normal_force((params.domain_min.x + margin) - pi.x, -vi_m.x);
        fx += fn;
        apply_wall_friction(fn, fy, fz, vi_m.y, vi_m.z);
    } else if (pi.x > params.domain_max.x - margin) {
        const float fn = wall_normal_force(pi.x - (params.domain_max.x - margin), vi_m.x);
        fx -= fn;
        apply_wall_friction(fn, fy, fz, vi_m.y, vi_m.z);
    }

    if (pi.y < params.domain_min.y + margin) {
        const float fn = wall_normal_force((params.domain_min.y + margin) - pi.y, -vi_m.y);
        fy += fn;
        apply_wall_friction(fn, fx, fz, vi_m.x, vi_m.z);
    } else if (pi.y > params.domain_max.y - margin) {
        const float fn = wall_normal_force(pi.y - (params.domain_max.y - margin), vi_m.y);
        fy -= fn;
        apply_wall_friction(fn, fx, fz, vi_m.x, vi_m.z);
    }
    if (do_st && is_fluid_i && mati.wall_adhesion > 0.0f) {
        const float dist_floor = pi.y - params.domain_min.y;
        if (dist_floor > 0.5f * hi && dist_floor < hi) {
            const float A_val = akinci_adhesion_A(dist_floor, hi);
            fy -= mati.wall_adhesion * mi * mi * A_val;
        }
    }

    if (pi.z < params.domain_min.z + margin) {
        const float fn = wall_normal_force((params.domain_min.z + margin) - pi.z, -vi_m.z);
        fz += fn;
        apply_wall_friction(fn, fx, fy, vi_m.x, vi_m.y);
    } else if (pi.z > params.domain_max.z - margin) {
        const float fn = wall_normal_force(pi.z - (params.domain_max.z - margin), vi_m.z);
        fz -= fn;
        apply_wall_friction(fn, fx, fy, vi_m.x, vi_m.y);
    }

    force_density[i].x = fx;
    force_density[i].y = fy;
    force_density[i].z = fz;
}

__global__ void k_integrate(uint32_t N, SimParams params, float dt,
                            const Uint4* __restrict__ mat_body_flags,
                            const Float4* __restrict__ force_density,
                            Float4* __restrict__ pos_h,
                            Float4* __restrict__ vel_mass,
                            Float4* __restrict__ vel_eval) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (mat_body_flags[i].w & PFLAG_FIXED) return;

    Float4 vm = vel_mass[i];
    if (vm.w <= 0.0f) return;
    const float inv_m = 1.0f / vm.w;

    const Float4 fd = force_density[i];
    float ax = fd.x * inv_m;
    float ay = fd.y * inv_m;
    float az = fd.z * inv_m;

    const float a_lim = params.limits_time.x;
    const float v_lim = params.limits_time.y;

    if (a_lim > 0.0f) {
        const float a2 = ax * ax + ay * ay + az * az;
        if (a2 > a_lim * a_lim) {
            const float s = a_lim / sqrtf(a2);
            ax *= s; ay *= s; az *= s;
        }
    }

    float vx = vm.x + ax * dt;
    float vy = vm.y + ay * dt;
    float vz = vm.z + az * dt;

    if (v_lim > 0.0f) {
        const float v2 = vx * vx + vy * vy + vz * vz;
        if (v2 > v_lim * v_lim) {
            const float s = v_lim / sqrtf(v2);
            vx *= s; vy *= s; vz *= s;
        }
    }

    vel_eval[i] = Float4{0.5f * (vm.x + vx), 0.5f * (vm.y + vy), 0.5f * (vm.z + vz), 0.0f};
    vel_mass[i] = Float4{vx, vy, vz, vm.w};

    Float4 p = pos_h[i];
    p.x += vx * dt;
    p.y += vy * dt;
    p.z += vz * dt;
    pos_h[i] = p;
}

// ---------------------------------------------------------------------------
// Phase 3A: CUDA Ellipsoidal WPCA + Cardano 3x3 Eigen + Vorticity Advection
// ---------------------------------------------------------------------------
__global__ void k_ellipsoidal_anisotropy(
    uint32_t N, SimParams params, float dt,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Float4* __restrict__ force_density,
    Uint4* __restrict__ mat_body_flags,
    const uint32_t* __restrict__ cell_offset,
    const uint32_t* __restrict__ cell_count,
    Float4* __restrict__ orientation_quat,
    Float4* __restrict__ semi_axes) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const Float4 pi   = pos_h[i];
    const Float4 vi   = vel_mass[i];
    const float  hi   = pi.w;
    const Uint4  mbfi = mat_body_flags[i];
    const bool is_thin  = (mbfi.w & PFLAG_THIN_STRUCTURE) != 0;
    const bool auto_pca = (params.p3_counts.w & P3FLAG_AUTO_PCA_ANISO) != 0;
    const float r_pca   = 1.25f * hi;
    const float r_pca2  = r_pca * r_pca;

    const Int4 gres = params.grid_res;
    const float inv_cell = params.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params.cell_size_h.w);

    int32_t cx = static_cast<int32_t>(floorf((pi.x - params.domain_min.x) * inv_cell));
    int32_t cy = static_cast<int32_t>(floorf((pi.y - params.domain_min.y) * inv_cell));
    int32_t cz = static_cast<int32_t>(floorf((pi.z - params.domain_min.z) * inv_cell));
    cx = max(0, min(cx, gres.x - 1));
    cy = max(0, min(cy, gres.y - 1));
    cz = max(0, min(cz, gres.z - 1));

    float w_sum = 0.0f;
    float mx = 0.0f, my = 0.0f, mz = 0.0f;
    float omx = 0.0f, omy = 0.0f, omz = 0.0f;
    uint32_t nbr_cnt = 0;

    for (int32_t dz = -1; dz <= 1; ++dz) {
        const int32_t nz = cz + dz; if (nz < 0 || nz >= gres.z) continue;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = cy + dy; if (ny < 0 || ny >= gres.y) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const int32_t nx = cx + dx; if (nx < 0 || nx >= gres.x) continue;
                const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                const uint32_t start = cell_offset[cell];
                const uint32_t end   = start + cell_count[cell];
                for (uint32_t j = start; j < end; ++j) {
                    if (j == i) continue;
                    if (mat_body_flags[j].y != mbfi.y) continue;
                    const Float4 pj = pos_h[j];
                    const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
                    const float r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 >= r_pca2 || r2 < 1e-16f) continue;
                    const float r = sqrtf(r2);
                    const float q = r / r_pca;
                    const float w = 1.0f - q * q * q;
                    w_sum += w;
                    mx += w * pj.x; my += w * pj.y; mz += w * pj.z;
                    if (r < hi) {
                        nbr_cnt++;
                        if (is_thin) {
                            const Float4 vj = vel_mass[j];
                            const float volj = vj.w / sm_max(force_density[j].w, 1e-3f);
                            const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                            const float gx = gfac * rx, gy = gfac * ry, gz = gfac * rz;
                            const float dvx = vj.x - vi.x, dvy = vj.y - vi.y, dvz = vj.z - vi.z;
                            omx += 0.5f * volj * (dvy * gz - dvz * gy);
                            omy += 0.5f * volj * (dvz * gx - dvx * gz);
                            omz += 0.5f * volj * (dvx * gy - dvy * gx);
                        }
                    }
                }
            }
        }
    }

    if (w_sum > 1e-6f) { mx /= w_sum; my /= w_sum; mz /= w_sum; }
    else               { mx = pi.x; my = pi.y; mz = pi.z; }

    const float com_off = sqrtf((mx - pi.x) * (mx - pi.x) + (my - pi.y) * (my - pi.y) + (mz - pi.z) * (mz - pi.z));
    const bool is_surface = is_thin || (nbr_cnt < 18u) || (com_off > 0.12f * hi) ||
                            ((mbfi.w & (PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0u);
    if (is_surface) mat_body_flags[i].w |=  PFLAG_SURFACE_PARTICLE;
    else            mat_body_flags[i].w &= ~PFLAG_SURFACE_PARTICLE;

    if (is_thin) {
        orientation_quat[i] = quat_integrate_omega(orientation_quat[i], omx, omy, omz, dt);
        return;
    }
    if (!auto_pca) return;

    const float r0 = 0.5f * hi;
    if (!is_surface || w_sum <= 1e-6f || nbr_cnt < 4u) {
        orientation_quat[i] = Float4{0.0f, 0.0f, 0.0f, 1.0f};
        semi_axes[i]        = Float4{r0, r0, r0, 1.0f};
        return;
    }

    float c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
    for (int32_t dz = -1; dz <= 1; ++dz) {
        const int32_t nz = cz + dz; if (nz < 0 || nz >= gres.z) continue;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = cy + dy; if (ny < 0 || ny >= gres.y) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const int32_t nx = cx + dx; if (nx < 0 || nx >= gres.x) continue;
                const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                const uint32_t start = cell_offset[cell];
                const uint32_t end   = start + cell_count[cell];
                for (uint32_t j = start; j < end; ++j) {
                    if (mat_body_flags[j].y != mbfi.y) continue;
                    const Float4 pj = pos_h[j];
                    const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
                    const float r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 >= r_pca2) continue;
                    const float q = sqrtf(r2) / r_pca;
                    const float w = (1.0f - q * q * q) / w_sum;
                    const float ux = pj.x - mx, uy = pj.y - my, uz = pj.z - mz;
                    c00 += w * ux * ux; c01 += w * ux * uy; c02 += w * ux * uz;
                    c11 += w * uy * uy; c12 += w * uy * uz; c22 += w * uz * uz;
                }
            }
        }
    }

    float lam[3], e1[3], e2[3], e3[3];
    sym3x3_eigen(c00, c01, c02, c11, c12, c22, lam, e1, e2, e3);
    const float s1_raw = sqrtf(sm_max(lam[0], 1e-10f));
    const float s2_raw = sm_max(sqrtf(sm_max(lam[1], 0.0f)), 0.25f * s1_raw);
    const float s3_raw = sm_max(sqrtf(sm_max(lam[2], 0.0f)), 0.25f * s1_raw);
    const float vol_scale = r0 / sm_max(cbrtf(s1_raw * s2_raw * s3_raw), 1e-8f);
    const float a1 = s1_raw * vol_scale;
    const float a2 = s2_raw * vol_scale;
    const float a3 = s3_raw * vol_scale;

    orientation_quat[i] = mat3_to_quat(e1, e2, e3);
    semi_axes[i]        = Float4{a1, a2, a3, a3 / sm_max(a1, 1e-8f)};
}

// ---------------------------------------------------------------------------
// Phase 3B: CUDA Surfel Kinematics & Spatial Grid Binning (FEAT_SURFEL_COUPLING)
// ---------------------------------------------------------------------------
__global__ void k_bin_surfels(uint32_t S, SimParams params, float dt,
                              SurfelDesc* __restrict__ surfels,
                              uint32_t* __restrict__ surfel_cell,
                              uint32_t* __restrict__ surfel_local_idx,
                              uint32_t* __restrict__ surfel_cell_count) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    SurfelDesc sd = surfels[s];
    if (sd.meta.z & SFLAG_KINEMATIC) {
        sd.pos_radius.x += sd.vel_conf.x * dt;
        sd.pos_radius.y += sd.vel_conf.y * dt;
        sd.pos_radius.z += sd.vel_conf.z * dt;
        surfels[s] = sd;
    }
    const uint32_t c = static_cast<uint32_t>(
        pos_to_cell(sd.pos_radius.x, sd.pos_radius.y, sd.pos_radius.z,
                    params.domain_min, params.cell_size_h.y, params.grid_res));
    surfel_cell[s]      = c;
    surfel_local_idx[s] = atomicAdd(&surfel_cell_count[c], 1u);
}

__global__ void k_scatter_surfels(uint32_t S,
                                  const uint32_t* __restrict__ surfel_cell,
                                  const uint32_t* __restrict__ surfel_local_idx,
                                  const uint32_t* __restrict__ surfel_cell_offset,
                                  const SurfelDesc* __restrict__ src,
                                  SurfelDesc* __restrict__ dst) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    dst[surfel_cell_offset[surfel_cell[s]] + surfel_local_idx[s]] = src[s];
}

// ---------------------------------------------------------------------------
// Phase 3C: CUDA Multi-Resolution Dynamic Foveation Split & Merge (FEAT_MULTI_RES)
// ---------------------------------------------------------------------------
__global__ void k_mr_classify(
    uint32_t N, SimParams params,
    const MaterialClass* __restrict__ mats,
    const FoveationDesc* __restrict__ rois,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Uint4* __restrict__ mat_body_flags,
    uint32_t* __restrict__ resolution_level,
    float* __restrict__ target_mass,
    uint32_t* __restrict__ merge_elig,
    uint32_t* __restrict__ split_flag) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const Uint4 mbf = mat_body_flags[i];
    uint32_t meta = resolution_level[i];
    uint32_t cd = res_get_cooldown(meta);
    uint32_t bl = res_get_blend(meta);
    if (cd > 0u) cd--;
    if (bl > 0u) bl--;

    const uint32_t mid = (mbf.x < params.features.y) ? mbf.x : 0u;
    const float rho0 = sm_max(mats[mid].rest_density, 1e-3f);
    float ht = params.p3_multi_res.x, mt = vel_mass[i].w;
    uint32_t lvl = 0u;
    evaluate_foveation_target(pos_h[i].x, pos_h[i].y, pos_h[i].z,
                              rho0, rois, params.p3_counts.y,
                              params.p3_multi_res.x, params.p3_multi_res.y, ht, mt, lvl);
    resolution_level[i] = pack_res_meta(lvl, cd, bl);
    target_mass[i] = mt;

    uint32_t me = 0u, sf = 0u;
    const bool is_adaptable = ((mbf.w & PFLAG_ACTIVE) != 0u) &&
                              ((mbf.w & PFLAG_FLUID_PHASE) != 0u) &&
                              ((mbf.w & PFLAG_FIXED) == 0u);
    if (is_adaptable && cd == 0u) {
        const float mi = vel_mass[i].w;
        if (mi < params.p3_multi_res.w * mt)      me = 1u;
        else if (mi > params.p3_multi_res.z * mt) sf = 1u;
    }
    merge_elig[i] = me;
    split_flag[i] = sf;
}

__global__ void k_mr_find_merge_partner(
    uint32_t N, SimParams params,
    const Float4* __restrict__ pos_h,
    const Float4* __restrict__ vel_mass,
    const Uint4* __restrict__ mat_body_flags,
    const uint32_t* __restrict__ particle_id,
    const uint32_t* __restrict__ cell_offset,
    const uint32_t* __restrict__ cell_count,
    const float* __restrict__ target_mass,
    const uint32_t* __restrict__ merge_elig,
    uint32_t* __restrict__ merge_partner) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (merge_elig[i] == 0u) { merge_partner[i] = INVALID_INDEX; return; }

    const Float4 pi  = pos_h[i];
    const Uint4 mbfi = mat_body_flags[i];
    const float mi   = vel_mass[i].w;
    const float mti  = target_mass[i];

    const Int4 gres = params.grid_res;
    const float inv_cell = params.cell_size_h.y;
    int32_t cx = max(0, min(static_cast<int32_t>(floorf((pi.x - params.domain_min.x) * inv_cell)), gres.x - 1));
    int32_t cy = max(0, min(static_cast<int32_t>(floorf((pi.y - params.domain_min.y) * inv_cell)), gres.y - 1));
    int32_t cz = max(0, min(static_cast<int32_t>(floorf((pi.z - params.domain_min.z) * inv_cell)), gres.z - 1));

    uint32_t best_j = INVALID_INDEX;
    float best_d2 = 1e18f;
    uint32_t best_pid = INVALID_INDEX;

    for (int32_t dz = -1; dz <= 1; ++dz) {
        const int32_t nz = cz + dz; if (nz < 0 || nz >= gres.z) continue;
        for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t ny = cy + dy; if (ny < 0 || ny >= gres.y) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
                const int32_t nx = cx + dx; if (nx < 0 || nx >= gres.x) continue;
                const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                const uint32_t start = cell_offset[cell];
                const uint32_t end   = start + cell_count[cell];
                for (uint32_t j = start; j < end; ++j) {
                    if (j == i || merge_elig[j] == 0u) continue;
                    const Uint4 mbfj = mat_body_flags[j];
                    if (mbfj.x != mbfi.x || mbfj.y != mbfi.y) continue;
                    const float mj = vel_mass[j].w;
                    if (mi + mj > 1.35f * mti || mi + mj > 1.35f * target_mass[j]) continue;
                    const Float4 pj = pos_h[j];
                    const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
                    const float d2 = rx * rx + ry * ry + rz * rz;
                    const float rmax = 0.85f * sm_min(pi.w, pj.w);
                    if (d2 >= rmax * rmax) continue;
                    const uint32_t pidj = particle_id[j];
                    if (d2 < best_d2 - 1e-12f || (fabsf(d2 - best_d2) <= 1e-12f && pidj < best_pid)) {
                        best_d2  = d2;
                        best_j   = j;
                        best_pid = pidj;
                    }
                }
            }
        }
    }
    merge_partner[i] = best_j;
}

__global__ void k_mr_apply_merge(
    uint32_t N, SimParams params,
    const MaterialClass* __restrict__ mats,
    const uint32_t* __restrict__ merge_partner,
    const uint32_t* __restrict__ particle_id,
    Float4* __restrict__ pos_h,
    Float4* __restrict__ vel_mass,
    Float4* __restrict__ vel_eval,
    Uint4* __restrict__ mat_body_flags,
    float* __restrict__ state_channels,
    Float4* __restrict__ orientation_quat,
    Float4* __restrict__ semi_axes,
    uint32_t* __restrict__ resolution_level,
    uint32_t* __restrict__ mr_counters) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint32_t j = merge_partner[i];
    if (j == INVALID_INDEX || j >= N || merge_partner[j] != i) return;

    if (particle_id[i] < particle_id[j]) {
        const float mi = vel_mass[i].w;
        const float mj = vel_mass[j].w;
        const float m_ab = mi + mj;
        const float wi = mi / m_ab, wj = mj / m_ab;
        const uint32_t mid = (mat_body_flags[i].x < params.features.y) ? mat_body_flags[i].x : 0u;
        const float rho0 = sm_max(mats[mid].rest_density, 1e-3f);
        const float h_ab = sm_clamp(2.0f * cbrtf(m_ab / rho0), params.p3_multi_res.x, params.p3_multi_res.y);

        const Float4 pi = pos_h[i], pj = pos_h[j];
        const Float4 vi = vel_mass[i], vj = vel_mass[j];
        const Float4 ei = vel_eval[i], ej = vel_eval[j];
        pos_h[i]    = Float4{wi * pi.x + wj * pj.x, wi * pi.y + wj * pj.y, wi * pi.z + wj * pj.z, h_ab};
        vel_mass[i] = Float4{wi * vi.x + wj * vj.x, wi * vi.y + wj * vj.y, wi * vi.z + wj * vj.z, m_ab};
        vel_eval[i] = Float4{wi * ei.x + wj * ej.x, wi * ei.y + wj * ej.y, wi * ei.z + wj * ej.z, 0.0f};

        const uint32_t flags = params.features.x;
        if ((flags & FEAT_STATE_DIFFUSION) && state_channels != nullptr) {
            const size_t stride = params.counts.y;
            for (uint32_t c = 0; c < params.counts.w; ++c) {
                state_channels[static_cast<size_t>(c) * stride + i] =
                    wi * state_channels[static_cast<size_t>(c) * stride + i] +
                    wj * state_channels[static_cast<size_t>(c) * stride + j];
            }
        }
        if ((flags & FEAT_ELLIPSOIDAL) && orientation_quat != nullptr) {
            const float r0 = 0.5f * h_ab;
            orientation_quat[i] = Float4{0, 0, 0, 1};
            semi_axes[i]        = Float4{r0, r0, r0, 1.0f};
        }
        const uint32_t lvl = res_get_level(resolution_level[i]);
        resolution_level[i] = pack_res_meta(lvl, params.p3_counts.z, 4u);
        if (mr_counters != nullptr) atomicAdd(&mr_counters[1], 1u);
    }
}

__global__ void k_mr_retire_merged(
    uint32_t N,
    const uint32_t* __restrict__ merge_partner,
    const uint32_t* __restrict__ particle_id,
    Float4* __restrict__ vel_mass,
    Uint4* __restrict__ mat_body_flags) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint32_t j = merge_partner[i];
    if (j == INVALID_INDEX || j >= N || merge_partner[j] != i) return;
    if (particle_id[i] > particle_id[j]) {
        mat_body_flags[i].w &= ~PFLAG_ACTIVE;
        vel_mass[i]          = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    }
}

__global__ void k_mr_apply_split(
    uint32_t N, uint32_t step_idx, SimParams params,
    const MaterialClass* __restrict__ mats,
    const uint32_t* __restrict__ split_flag,
    const uint32_t* __restrict__ split_offset,
    Float4* __restrict__ pos_h,
    Float4* __restrict__ vel_mass,
    Float4* __restrict__ vel_eval,
    Float4* __restrict__ force_density,
    Float4* __restrict__ pressure_visc,
    Uint4* __restrict__ mat_body_flags,
    uint32_t* __restrict__ particle_id,
    float* __restrict__ state_channels,
    Float4* __restrict__ phase_latent,
    Float4* __restrict__ active_react,
    Float4* __restrict__ optical_brdf,
    Float4* __restrict__ orientation_quat,
    Float4* __restrict__ semi_axes,
    Uint4* __restrict__ surfel_binding,
    uint32_t* __restrict__ bond_partner,
    uint32_t* __restrict__ bond_type_flags,
    uint32_t* __restrict__ resolution_level) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || split_flag[i] == 0u) return;

    const uint32_t dst = N + split_offset[i];
    if (dst >= params.counts.y) return;

    const Float4 pi = pos_h[i];
    const Float4 vi = vel_mass[i];
    const float m_half = 0.5f * vi.w;
    const uint32_t mid = (mat_body_flags[i].x < params.features.y) ? mat_body_flags[i].x : 0u;
    const float rho0 = sm_max(mats[mid].rest_density, 1e-3f);
    const float h_new = sm_clamp(2.0f * cbrtf(m_half / rho0), params.p3_multi_res.x, params.p3_multi_res.y);
    const float delta = 0.16f * h_new;

    const uint32_t pid = particle_id[i];
    const uint32_t axis = pid % 3u;
    const float ox = (axis == 0u) ? delta : 0.0f;
    const float oy = (axis == 1u) ? delta : 0.0f;
    const float oz = (axis == 2u) ? delta : 0.0f;

    pos_h[i]   = Float4{pi.x - ox, pi.y - oy, pi.z - oz, h_new};
    pos_h[dst] = Float4{pi.x + ox, pi.y + oy, pi.z + oz, h_new};

    vel_mass[i]        = Float4{vi.x, vi.y, vi.z, m_half};
    vel_mass[dst]      = Float4{vi.x, vi.y, vi.z, m_half};
    vel_eval[dst]      = vel_eval[i];
    force_density[dst] = force_density[i];
    pressure_visc[dst] = pressure_visc[i];
    mat_body_flags[dst]= mat_body_flags[i];
    particle_id[dst]   = 0x80000000u | (((pid * 2654435761u) ^ ((step_idx + 1u) * 2246822519u)) & 0x7FFFFFFFu);

    const uint32_t flags = params.features.x;
    if ((flags & FEAT_STATE_DIFFUSION) && state_channels != nullptr) {
        const size_t stride = params.counts.y;
        for (uint32_t c = 0; c < params.counts.w; ++c) {
            state_channels[static_cast<size_t>(c) * stride + dst] =
                state_channels[static_cast<size_t>(c) * stride + i];
        }
    }
    if ((flags & FEAT_PHASE_CHANGE) && phase_latent != nullptr) phase_latent[dst] = phase_latent[i];
    if ((flags & FEAT_ACTIVE_BEHAVIOUR) && active_react != nullptr) {
        active_react[dst] = active_react[i];
        optical_brdf[dst] = optical_brdf[i];
    }
    if ((flags & FEAT_ELLIPSOIDAL) && orientation_quat != nullptr) {
        const float r0 = 0.5f * h_new;
        orientation_quat[i]   = Float4{0, 0, 0, 1};
        semi_axes[i]          = Float4{r0, r0, r0, 1.0f};
        orientation_quat[dst] = Float4{0, 0, 0, 1};
        semi_axes[dst]        = Float4{r0, r0, r0, 1.0f};
    }
    if ((flags & FEAT_SURFEL_COUPLING) && surfel_binding != nullptr) {
        surfel_binding[dst] = Uint4{INVALID_INDEX, 0u, 0u, 0u};
    }
    if ((flags & FEAT_FIBROUS_SOLIDS) && bond_partner != nullptr) {
        const uint32_t K = params.counts.z;
        const size_t base = static_cast<size_t>(dst) * K;
        for (uint32_t b = 0; b < K; ++b) {
            bond_partner[base + b]    = INVALID_INDEX;
            bond_type_flags[base + b] = 0u;
        }
    }

    const uint32_t lvl = res_get_level(resolution_level[i]);
    const uint32_t new_meta = pack_res_meta(lvl, params.p3_counts.z, 4u);
    resolution_level[i]   = new_meta;
    resolution_level[dst] = new_meta;
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Device Buffer Container (Only Allocates Enabled FeatureFlags)
// ---------------------------------------------------------------------------
struct CudaSolverState {
    MaterialClass* d_materials    = nullptr;
    SinkDesc*      d_sinks        = nullptr;
    float*         d_sink_mass    = nullptr;
    float*         d_blade_react  = nullptr; // 4 floats (fx, fy, fz, cuts)

    Float4*   d_pos_h          = nullptr; Float4*   d_tmp_pos_h          = nullptr;
    Float4*   d_vel_mass       = nullptr; Float4*   d_tmp_vel_mass       = nullptr;
    Float4*   d_vel_eval       = nullptr; Float4*   d_tmp_vel_eval       = nullptr;
    Float4*   d_force_density  = nullptr; Float4*   d_tmp_force_density  = nullptr;
    Float4*   d_pressure_visc  = nullptr; Float4*   d_tmp_pressure_visc  = nullptr;
    Uint4*    d_mat_body_flags = nullptr; Uint4*    d_tmp_mat_body_flags = nullptr;
    uint32_t* d_particle_id    = nullptr; uint32_t* d_tmp_particle_id    = nullptr;

    uint32_t* d_grid_cell      = nullptr;
    uint32_t* d_grid_local_idx = nullptr;
    uint32_t* d_cell_count     = nullptr; // size G + 1
    uint32_t* d_cell_offset    = nullptr; // size G + 1
    uint32_t* d_old_to_new     = nullptr;

    uint32_t* d_bond_partner    = nullptr; uint32_t* d_tmp_bond_partner    = nullptr;
    float*    d_bond_restlen    = nullptr; float*    d_tmp_bond_restlen    = nullptr;
    float*    d_bond_stiffness  = nullptr; float*    d_tmp_bond_stiffness  = nullptr;
    float*    d_bond_limit      = nullptr; float*    d_tmp_bond_limit      = nullptr;
    float*    d_bond_damping    = nullptr; float*    d_tmp_bond_damping    = nullptr;
    uint32_t* d_bond_type_flags = nullptr; uint32_t* d_tmp_bond_type_flags = nullptr;

    float*    d_bond_damage     = nullptr; float*    d_tmp_bond_damage     = nullptr;
    float*    d_bond_plastic    = nullptr; float*    d_tmp_bond_plastic    = nullptr;

    float*    d_state_channels  = nullptr; float*    d_tmp_state_channels  = nullptr;

    float*    d_shear_rate      = nullptr; float*    d_tmp_shear_rate      = nullptr;
    Float4*   d_surface_normal  = nullptr; Float4*   d_tmp_surface_normal  = nullptr;
    Float4*   d_phase_latent    = nullptr; Float4*   d_tmp_phase_latent    = nullptr;
    Float4*   d_active_react    = nullptr; Float4*   d_tmp_active_react    = nullptr;
    Float4*   d_optical_brdf    = nullptr; Float4*   d_tmp_optical_brdf    = nullptr;

    // Phase 3 opt-in buffers
    Float4*       d_orientation_quat = nullptr; Float4*     d_tmp_orientation_quat = nullptr;
    Float4*       d_semi_axes        = nullptr; Float4*     d_tmp_semi_axes        = nullptr;
    Uint4*        d_surfel_binding   = nullptr; Uint4*      d_tmp_surfel_binding   = nullptr;
    SurfelDesc*   d_surfels          = nullptr; SurfelDesc* d_tmp_surfels          = nullptr;
    uint32_t*     d_surfel_cell      = nullptr;
    uint32_t*     d_surfel_local_idx = nullptr;
    uint32_t*     d_surfel_cell_count= nullptr;
    uint32_t*     d_surfel_cell_off  = nullptr;
    uint32_t*     d_resolution_level = nullptr; uint32_t*   d_tmp_resolution_level = nullptr;
    FoveationDesc*d_foveation_rois   = nullptr;
    float*        d_target_mass      = nullptr;
    uint32_t*     d_merge_elig       = nullptr;
    uint32_t*     d_merge_partner    = nullptr;
    uint32_t*     d_split_flag       = nullptr;
    uint32_t*     d_split_offset     = nullptr;
    uint32_t*     d_mr_counters      = nullptr;
};

bool SoftMatterSolver::cuda_init() {
    cuda_destroy();
    cuda_ = new CudaSolverState();
    auto* c = cuda_;

    const uint32_t max_p = host_.max_particles;
    const uint32_t G     = host_.total_cells;
    const uint32_t flags = host_.feature_flags;

    if (!alloc_dev(c->d_materials, MAX_MATERIALS)) return false;
    if (flags & FEAT_SOURCES_SINKS) {
        if (!alloc_dev(c->d_sinks, MAX_SINKS)) return false;
        if (!alloc_dev(c->d_sink_mass, 1)) return false;
    }

    if (!alloc_dev(c->d_pos_h, max_p) || !alloc_dev(c->d_tmp_pos_h, max_p)) return false;
    if (!alloc_dev(c->d_vel_mass, max_p) || !alloc_dev(c->d_tmp_vel_mass, max_p)) return false;
    if (!alloc_dev(c->d_vel_eval, max_p) || !alloc_dev(c->d_tmp_vel_eval, max_p)) return false;
    if (!alloc_dev(c->d_force_density, max_p) || !alloc_dev(c->d_tmp_force_density, max_p)) return false;
    if (!alloc_dev(c->d_pressure_visc, max_p) || !alloc_dev(c->d_tmp_pressure_visc, max_p)) return false;
    if (!alloc_dev(c->d_mat_body_flags, max_p) || !alloc_dev(c->d_tmp_mat_body_flags, max_p)) return false;
    if (!alloc_dev(c->d_particle_id, max_p) || !alloc_dev(c->d_tmp_particle_id, max_p)) return false;

    if (!alloc_dev(c->d_grid_cell, max_p)) return false;
    if (!alloc_dev(c->d_grid_local_idx, max_p)) return false;
    if (!alloc_dev(c->d_cell_count, G + 1u)) return false;
    if (!alloc_dev(c->d_cell_offset, G + 1u)) return false;
    if (!alloc_dev(c->d_old_to_new, max_p)) return false;

    if (flags & FEAT_FIBROUS_SOLIDS) {
        const size_t bt = static_cast<size_t>(max_p) * host_.max_bonds_per_particle;
        if (!alloc_dev(c->d_bond_partner, bt)    || !alloc_dev(c->d_tmp_bond_partner, bt)) return false;
        if (!alloc_dev(c->d_bond_restlen, bt)    || !alloc_dev(c->d_tmp_bond_restlen, bt)) return false;
        if (!alloc_dev(c->d_bond_stiffness, bt)  || !alloc_dev(c->d_tmp_bond_stiffness, bt)) return false;
        if (!alloc_dev(c->d_bond_limit, bt)      || !alloc_dev(c->d_tmp_bond_limit, bt)) return false;
        if (!alloc_dev(c->d_bond_damping, bt)    || !alloc_dev(c->d_tmp_bond_damping, bt)) return false;
        if (!alloc_dev(c->d_bond_type_flags, bt) || !alloc_dev(c->d_tmp_bond_type_flags, bt)) return false;

        if (flags & FEAT_PERMANENT_DEFORM) {
            if (!alloc_dev(c->d_bond_damage, bt)  || !alloc_dev(c->d_tmp_bond_damage, bt)) return false;
            if (!alloc_dev(c->d_bond_plastic, bt) || !alloc_dev(c->d_tmp_bond_plastic, bt)) return false;
            if (!alloc_dev(c->d_blade_react, 4)) return false;
        }
    }

    if (flags & FEAT_STATE_DIFFUSION) {
        const size_t st = static_cast<size_t>(host_.num_state_channels) * max_p;
        if (!alloc_dev(c->d_state_channels, st) || !alloc_dev(c->d_tmp_state_channels, st)) return false;
    }
    if (flags & FEAT_NON_NEWTONIAN) {
        if (!alloc_dev(c->d_shear_rate, max_p) || !alloc_dev(c->d_tmp_shear_rate, max_p)) return false;
    }
    if (flags & FEAT_SURFACE_TENSION) {
        if (!alloc_dev(c->d_surface_normal, max_p) || !alloc_dev(c->d_tmp_surface_normal, max_p)) return false;
    }
    if (flags & FEAT_PHASE_CHANGE) {
        if (!alloc_dev(c->d_phase_latent, max_p) || !alloc_dev(c->d_tmp_phase_latent, max_p)) return false;
    }
    if (flags & FEAT_ACTIVE_BEHAVIOUR) {
        if (!alloc_dev(c->d_active_react, max_p) || !alloc_dev(c->d_tmp_active_react, max_p)) return false;
        if (!alloc_dev(c->d_optical_brdf, max_p) || !alloc_dev(c->d_tmp_optical_brdf, max_p)) return false;
    }
    if (flags & FEAT_ELLIPSOIDAL) {
        if (!alloc_dev(c->d_orientation_quat, max_p) || !alloc_dev(c->d_tmp_orientation_quat, max_p)) return false;
        if (!alloc_dev(c->d_semi_axes, max_p)        || !alloc_dev(c->d_tmp_semi_axes, max_p)) return false;
    }
    if (flags & FEAT_SURFEL_COUPLING) {
        const uint32_t max_s = cfg_.max_surfels > 0 ? cfg_.max_surfels : 65536u;
        if (!alloc_dev(c->d_surfel_binding, max_p)   || !alloc_dev(c->d_tmp_surfel_binding, max_p)) return false;
        if (!alloc_dev(c->d_surfels, max_s)          || !alloc_dev(c->d_tmp_surfels, max_s)) return false;
        if (!alloc_dev(c->d_surfel_cell, max_s)) return false;
        if (!alloc_dev(c->d_surfel_local_idx, max_s)) return false;
        if (!alloc_dev(c->d_surfel_cell_count, G + 1u)) return false;
        if (!alloc_dev(c->d_surfel_cell_off, G + 1u)) return false;
    }
    if (flags & FEAT_MULTI_RES) {
        if (!alloc_dev(c->d_resolution_level, max_p) || !alloc_dev(c->d_tmp_resolution_level, max_p)) return false;
        if (!alloc_dev(c->d_foveation_rois, MAX_FOVEATION_ROIS)) return false;
        if (!alloc_dev(c->d_target_mass, max_p)) return false;
        if (!alloc_dev(c->d_merge_elig, max_p)) return false;
        if (!alloc_dev(c->d_merge_partner, max_p)) return false;
        if (!alloc_dev(c->d_split_flag, max_p)) return false;
        if (!alloc_dev(c->d_split_offset, max_p)) return false;
        if (!alloc_dev(c->d_mr_counters, 2)) return false;
    }
    return true;
}

void SoftMatterSolver::cuda_destroy() {
    if (!cuda_) return;
    auto* c = cuda_;
    free_dev(c->d_materials);
    free_dev(c->d_sinks);
    free_dev(c->d_sink_mass);
    free_dev(c->d_blade_react);
    free_dev(c->d_pos_h);          free_dev(c->d_tmp_pos_h);
    free_dev(c->d_vel_mass);       free_dev(c->d_tmp_vel_mass);
    free_dev(c->d_vel_eval);       free_dev(c->d_tmp_vel_eval);
    free_dev(c->d_force_density);  free_dev(c->d_tmp_force_density);
    free_dev(c->d_pressure_visc);  free_dev(c->d_tmp_pressure_visc);
    free_dev(c->d_mat_body_flags); free_dev(c->d_tmp_mat_body_flags);
    free_dev(c->d_particle_id);    free_dev(c->d_tmp_particle_id);
    free_dev(c->d_grid_cell);
    free_dev(c->d_grid_local_idx);
    free_dev(c->d_cell_count);
    free_dev(c->d_cell_offset);
    free_dev(c->d_old_to_new);
    free_dev(c->d_bond_partner);    free_dev(c->d_tmp_bond_partner);
    free_dev(c->d_bond_restlen);    free_dev(c->d_tmp_bond_restlen);
    free_dev(c->d_bond_stiffness);  free_dev(c->d_tmp_bond_stiffness);
    free_dev(c->d_bond_limit);      free_dev(c->d_tmp_bond_limit);
    free_dev(c->d_bond_damping);    free_dev(c->d_tmp_bond_damping);
    free_dev(c->d_bond_type_flags); free_dev(c->d_tmp_bond_type_flags);
    free_dev(c->d_bond_damage);     free_dev(c->d_tmp_bond_damage);
    free_dev(c->d_bond_plastic);    free_dev(c->d_tmp_bond_plastic);
    free_dev(c->d_state_channels);  free_dev(c->d_tmp_state_channels);
    free_dev(c->d_shear_rate);      free_dev(c->d_tmp_shear_rate);
    free_dev(c->d_surface_normal);  free_dev(c->d_tmp_surface_normal);
    free_dev(c->d_phase_latent);    free_dev(c->d_tmp_phase_latent);
    free_dev(c->d_active_react);    free_dev(c->d_tmp_active_react);
    free_dev(c->d_optical_brdf);    free_dev(c->d_tmp_optical_brdf);
    free_dev(c->d_orientation_quat);free_dev(c->d_tmp_orientation_quat);
    free_dev(c->d_semi_axes);       free_dev(c->d_tmp_semi_axes);
    free_dev(c->d_surfel_binding);  free_dev(c->d_tmp_surfel_binding);
    free_dev(c->d_surfels);         free_dev(c->d_tmp_surfels);
    free_dev(c->d_surfel_cell);
    free_dev(c->d_surfel_local_idx);
    free_dev(c->d_surfel_cell_count);
    free_dev(c->d_surfel_cell_off);
    free_dev(c->d_resolution_level);free_dev(c->d_tmp_resolution_level);
    free_dev(c->d_foveation_rois);
    free_dev(c->d_target_mass);
    free_dev(c->d_merge_elig);
    free_dev(c->d_merge_partner);
    free_dev(c->d_split_flag);
    free_dev(c->d_split_offset);
    free_dev(c->d_mr_counters);
    delete cuda_;
    cuda_ = nullptr;
}

bool SoftMatterSolver::cuda_upload() {
    if (!cuda_) return false;
    auto* c = cuda_;
    const uint32_t N = host_.active_count;
    const uint32_t flags = host_.feature_flags;

    SM_CUDA_CHECK(cudaMemcpy(c->d_materials, palette_.mats, MAX_MATERIALS * sizeof(MaterialClass), cudaMemcpyHostToDevice));
    if ((flags & FEAT_SOURCES_SINKS) && c->d_sinks != nullptr) {
        SM_CUDA_CHECK(cudaMemcpy(c->d_sinks, sinks_, MAX_SINKS * sizeof(SinkDesc), cudaMemcpyHostToDevice));
    }
    if (N == 0) return true;

    SM_CUDA_CHECK(cudaMemcpy(c->d_pos_h,          host_.pos_h.data(),          N * sizeof(Float4),   cudaMemcpyHostToDevice));
    SM_CUDA_CHECK(cudaMemcpy(c->d_vel_mass,       host_.vel_mass.data(),       N * sizeof(Float4),   cudaMemcpyHostToDevice));
    SM_CUDA_CHECK(cudaMemcpy(c->d_vel_eval,       host_.vel_eval.data(),       N * sizeof(Float4),   cudaMemcpyHostToDevice));
    SM_CUDA_CHECK(cudaMemcpy(c->d_force_density,  host_.force_density.data(),  N * sizeof(Float4),   cudaMemcpyHostToDevice));
    SM_CUDA_CHECK(cudaMemcpy(c->d_pressure_visc,  host_.pressure_visc.data(),  N * sizeof(Float4),   cudaMemcpyHostToDevice));
    SM_CUDA_CHECK(cudaMemcpy(c->d_mat_body_flags, host_.mat_body_flags.data(), N * sizeof(Uint4),    cudaMemcpyHostToDevice));
    SM_CUDA_CHECK(cudaMemcpy(c->d_particle_id,    host_.particle_id.data(),    N * sizeof(uint32_t), cudaMemcpyHostToDevice));

    if (flags & FEAT_FIBROUS_SOLIDS) {
        const size_t bn = static_cast<size_t>(N) * host_.max_bonds_per_particle;
        SM_CUDA_CHECK(cudaMemcpy(c->d_bond_partner,    host_.bond_partner.data(),    bn * sizeof(uint32_t), cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_bond_restlen,    host_.bond_restlen.data(),    bn * sizeof(float),    cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_bond_stiffness,  host_.bond_stiffness.data(),  bn * sizeof(float),    cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_bond_limit,      host_.bond_limit.data(),      bn * sizeof(float),    cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_bond_damping,    host_.bond_damping.data(),    bn * sizeof(float),    cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_bond_type_flags, host_.bond_type_flags.data(), bn * sizeof(uint32_t), cudaMemcpyHostToDevice));
        if (flags & FEAT_PERMANENT_DEFORM) {
            SM_CUDA_CHECK(cudaMemcpy(c->d_bond_damage,  host_.bond_damage.data(),         bn * sizeof(float), cudaMemcpyHostToDevice));
            SM_CUDA_CHECK(cudaMemcpy(c->d_bond_plastic, host_.bond_plastic_strain.data(), bn * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    if (flags & FEAT_STATE_DIFFUSION) {
        const size_t st = static_cast<size_t>(host_.num_state_channels) * host_.max_particles;
        SM_CUDA_CHECK(cudaMemcpy(c->d_state_channels, host_.state_channels.data(), st * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (flags & FEAT_PHASE_CHANGE) {
        SM_CUDA_CHECK(cudaMemcpy(c->d_phase_latent, host_.phase_latent.data(), N * sizeof(Float4), cudaMemcpyHostToDevice));
    }
    if (flags & FEAT_ACTIVE_BEHAVIOUR) {
        SM_CUDA_CHECK(cudaMemcpy(c->d_active_react, host_.active_react.data(), N * sizeof(Float4), cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_optical_brdf, host_.optical_brdf.data(), N * sizeof(Float4), cudaMemcpyHostToDevice));
    }
    if (flags & FEAT_ELLIPSOIDAL) {
        SM_CUDA_CHECK(cudaMemcpy(c->d_orientation_quat, host_.orientation_quat.data(), N * sizeof(Float4), cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_semi_axes,        host_.semi_axes.data(),        N * sizeof(Float4), cudaMemcpyHostToDevice));
    }
    if (flags & FEAT_SURFEL_COUPLING) {
        SM_CUDA_CHECK(cudaMemcpy(c->d_surfel_binding, host_.surfel_binding.data(), N * sizeof(Uint4), cudaMemcpyHostToDevice));
        const uint32_t S = static_cast<uint32_t>(host_.surfels.size());
        params_.p3_counts.x = S;
        if (S > 0) {
            SM_CUDA_CHECK(cudaMemcpy(c->d_surfels, host_.surfels.data(), S * sizeof(SurfelDesc), cudaMemcpyHostToDevice));
        }
    }
    if (flags & FEAT_MULTI_RES) {
        SM_CUDA_CHECK(cudaMemcpy(c->d_resolution_level, host_.resolution_level.data(), N * sizeof(uint32_t), cudaMemcpyHostToDevice));
        SM_CUDA_CHECK(cudaMemcpy(c->d_foveation_rois, foveation_rois_, MAX_FOVEATION_ROIS * sizeof(FoveationDesc), cudaMemcpyHostToDevice));
    }
    return true;
}

bool SoftMatterSolver::cuda_download() {
    if (!cuda_) return false;
    auto* c = cuda_;
    const uint32_t N = host_.active_count;
    const uint32_t flags = host_.feature_flags;
    if (N == 0) return true;

    SM_CUDA_CHECK(cudaDeviceSynchronize());
    SM_CUDA_CHECK(cudaMemcpy(host_.pos_h.data(),          c->d_pos_h,          N * sizeof(Float4),   cudaMemcpyDeviceToHost));
    SM_CUDA_CHECK(cudaMemcpy(host_.vel_mass.data(),       c->d_vel_mass,       N * sizeof(Float4),   cudaMemcpyDeviceToHost));
    SM_CUDA_CHECK(cudaMemcpy(host_.vel_eval.data(),       c->d_vel_eval,       N * sizeof(Float4),   cudaMemcpyDeviceToHost));
    SM_CUDA_CHECK(cudaMemcpy(host_.force_density.data(),  c->d_force_density,  N * sizeof(Float4),   cudaMemcpyDeviceToHost));
    SM_CUDA_CHECK(cudaMemcpy(host_.pressure_visc.data(),  c->d_pressure_visc,  N * sizeof(Float4),   cudaMemcpyDeviceToHost));
    SM_CUDA_CHECK(cudaMemcpy(host_.mat_body_flags.data(), c->d_mat_body_flags, N * sizeof(Uint4),    cudaMemcpyDeviceToHost));
    SM_CUDA_CHECK(cudaMemcpy(host_.particle_id.data(),    c->d_particle_id,    N * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (flags & FEAT_NON_NEWTONIAN) {
        SM_CUDA_CHECK(cudaMemcpy(host_.shear_rate.data(), c->d_shear_rate, N * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (flags & FEAT_SURFACE_TENSION) {
        SM_CUDA_CHECK(cudaMemcpy(host_.surface_normal.data(), c->d_surface_normal, N * sizeof(Float4), cudaMemcpyDeviceToHost));
    }
    if (flags & FEAT_FIBROUS_SOLIDS) {
        const size_t bn = static_cast<size_t>(N) * host_.max_bonds_per_particle;
        SM_CUDA_CHECK(cudaMemcpy(host_.bond_partner.data(),    c->d_bond_partner,    bn * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.bond_restlen.data(),    c->d_bond_restlen,    bn * sizeof(float),    cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.bond_stiffness.data(),  c->d_bond_stiffness,  bn * sizeof(float),    cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.bond_limit.data(),      c->d_bond_limit,      bn * sizeof(float),    cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.bond_damping.data(),    c->d_bond_damping,    bn * sizeof(float),    cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.bond_type_flags.data(), c->d_bond_type_flags, bn * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (flags & FEAT_PERMANENT_DEFORM) {
            SM_CUDA_CHECK(cudaMemcpy(host_.bond_damage.data(),         c->d_bond_damage,  bn * sizeof(float), cudaMemcpyDeviceToHost));
            SM_CUDA_CHECK(cudaMemcpy(host_.bond_plastic_strain.data(), c->d_bond_plastic, bn * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    if (flags & FEAT_STATE_DIFFUSION) {
        const size_t st = static_cast<size_t>(host_.num_state_channels) * host_.max_particles;
        SM_CUDA_CHECK(cudaMemcpy(host_.state_channels.data(), c->d_state_channels, st * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (flags & FEAT_PHASE_CHANGE) {
        SM_CUDA_CHECK(cudaMemcpy(host_.phase_latent.data(), c->d_phase_latent, N * sizeof(Float4), cudaMemcpyDeviceToHost));
    }
    if (flags & FEAT_ACTIVE_BEHAVIOUR) {
        SM_CUDA_CHECK(cudaMemcpy(host_.active_react.data(), c->d_active_react, N * sizeof(Float4), cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.optical_brdf.data(), c->d_optical_brdf, N * sizeof(Float4), cudaMemcpyDeviceToHost));
    }
    if (flags & FEAT_ELLIPSOIDAL) {
        SM_CUDA_CHECK(cudaMemcpy(host_.orientation_quat.data(), c->d_orientation_quat, N * sizeof(Float4), cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK(cudaMemcpy(host_.semi_axes.data(),        c->d_semi_axes,        N * sizeof(Float4), cudaMemcpyDeviceToHost));
    }
    if (flags & FEAT_SURFEL_COUPLING) {
        SM_CUDA_CHECK(cudaMemcpy(host_.surfel_binding.data(), c->d_surfel_binding, N * sizeof(Uint4), cudaMemcpyDeviceToHost));
        const uint32_t S = params_.p3_counts.x;
        if (S > 0) {
            host_.surfels.resize(S);
            SM_CUDA_CHECK(cudaMemcpy(host_.surfels.data(), c->d_surfels, S * sizeof(SurfelDesc), cudaMemcpyDeviceToHost));
        }
    }
    if (flags & FEAT_MULTI_RES) {
        SM_CUDA_CHECK(cudaMemcpy(host_.resolution_level.data(), c->d_resolution_level, N * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    return true;
}

void SoftMatterSolver::cuda_step(float dt) {
    if (!cuda_) return;
    auto* c = cuda_;
    const uint32_t G     = host_.total_cells;
    const uint32_t flags = host_.feature_flags;

    // 0. Opt-In Particle Sources (Emitters)
    if ((flags & FEAT_SOURCES_SINKS) && params_.features.z > 0u) {
        for (uint32_t e = 0; e < params_.features.z; ++e) {
            const EmitterDesc& em = emitters_[e];
            if (em.mat_body_active.z == 0u || em.vel_rate.w <= 0.0f) continue;

            emitter_accum_[e] += em.vel_rate.w * dt;
            uint32_t to_spawn = static_cast<uint32_t>(std::floor(emitter_accum_[e]));
            if (to_spawn == 0u) continue;
            emitter_accum_[e] -= static_cast<float>(to_spawn);

            const uint32_t avail = host_.max_particles - host_.active_count;
            if (to_spawn > avail) to_spawn = avail;
            if (to_spawn == 0u) continue;

            const uint32_t start_idx = host_.active_count;
            k_emit_particles<<<grid_blocks(to_spawn), BLOCK_SIZE>>>(
                start_idx, to_spawn, emitter_sample_seq_[e], next_particle_id_,
                em, params_, c->d_materials,
                c->d_pos_h, c->d_vel_mass, c->d_vel_eval, c->d_force_density,
                c->d_pressure_visc, c->d_mat_body_flags, c->d_particle_id,
                c->d_state_channels, host_.max_bonds_per_particle,
                c->d_bond_partner, c->d_bond_type_flags,
                c->d_phase_latent, c->d_active_react, c->d_optical_brdf);

            host_.active_count    += to_spawn;
            params_.counts.x       = host_.active_count;
            emitter_sample_seq_[e]+= to_spawn;
            next_particle_id_     += to_spawn;
            emitted_count_        += to_spawn;
            emitted_mass_kg_      += static_cast<double>(to_spawn) * static_cast<double>(em.mass_h_moist_acc.x);
        }
    }

    const uint32_t N = host_.active_count;
    if (N == 0) return;
    const uint32_t blocks = grid_blocks(N);

    // 1. Spatial Hash + Sink Retirement + Prefix Sum + Bond-Preserving Counting Sort
    const bool check_sinks = ((flags & FEAT_SOURCES_SINKS) != 0) && (params_.features.w > 0u);
    SM_CUDA_CHECK_VOID(cudaMemset(c->d_cell_count, 0, (G + 1u) * sizeof(uint32_t)));
    if (check_sinks && c->d_sink_mass != nullptr) {
        SM_CUDA_CHECK_VOID(cudaMemset(c->d_sink_mass, 0, sizeof(float)));
    }

    k_bin_particles<<<blocks, BLOCK_SIZE>>>(
        N, G, params_, c->d_sinks, c->d_pos_h, c->d_vel_mass, c->d_mat_body_flags,
        c->d_grid_cell, c->d_grid_local_idx, c->d_cell_count, c->d_sink_mass);

    thrust::device_ptr<uint32_t> cnt_ptr(c->d_cell_count);
    thrust::device_ptr<uint32_t> off_ptr(c->d_cell_offset);
    thrust::exclusive_scan(cnt_ptr, cnt_ptr + G + 1u, off_ptr);

    uint32_t new_active = N;
    const bool need_compact = check_sinks || ((flags & FEAT_MULTI_RES) != 0);
    if (need_compact) {
        uint32_t retired_n = 0;
        float sunk_m = 0.0f;
        SM_CUDA_CHECK_VOID(cudaMemcpy(&new_active, c->d_cell_offset + G, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK_VOID(cudaMemcpy(&retired_n,  c->d_cell_count + G,  sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (check_sinks && retired_n > 0 && c->d_sink_mass != nullptr) {
            SM_CUDA_CHECK_VOID(cudaMemcpy(&sunk_m, c->d_sink_mass, sizeof(float), cudaMemcpyDeviceToHost));
            if (sunk_m > 0.0f) {
                sunk_count_   += retired_n;
                sunk_mass_kg_ += static_cast<double>(sunk_m);
            }
        }
    }

    k_compute_old_to_new<<<blocks, BLOCK_SIZE>>>(N, c->d_grid_cell, c->d_grid_local_idx, c->d_cell_offset, c->d_old_to_new);

    k_scatter_core<<<blocks, BLOCK_SIZE>>>(
        N, new_active, c->d_old_to_new,
        c->d_pos_h, c->d_tmp_pos_h,
        c->d_vel_mass, c->d_tmp_vel_mass,
        c->d_vel_eval, c->d_tmp_vel_eval,
        c->d_force_density, c->d_tmp_force_density,
        c->d_pressure_visc, c->d_tmp_pressure_visc,
        c->d_mat_body_flags, c->d_tmp_mat_body_flags,
        c->d_particle_id, c->d_tmp_particle_id);

    std::swap(c->d_pos_h, c->d_tmp_pos_h);
    std::swap(c->d_vel_mass, c->d_tmp_vel_mass);
    std::swap(c->d_vel_eval, c->d_tmp_vel_eval);
    std::swap(c->d_force_density, c->d_tmp_force_density);
    std::swap(c->d_pressure_visc, c->d_tmp_pressure_visc);
    std::swap(c->d_mat_body_flags, c->d_tmp_mat_body_flags);
    std::swap(c->d_particle_id, c->d_tmp_particle_id);

    if (flags & FEAT_FIBROUS_SOLIDS) {
        const bool has_deform = (flags & FEAT_PERMANENT_DEFORM) != 0;
        k_scatter_and_remap_bonds<<<blocks, BLOCK_SIZE>>>(
            N, new_active, host_.max_bonds_per_particle, has_deform, c->d_old_to_new,
            c->d_bond_partner, c->d_tmp_bond_partner,
            c->d_bond_restlen, c->d_tmp_bond_restlen,
            c->d_bond_stiffness, c->d_tmp_bond_stiffness,
            c->d_bond_limit, c->d_tmp_bond_limit,
            c->d_bond_damping, c->d_tmp_bond_damping,
            c->d_bond_type_flags, c->d_tmp_bond_type_flags,
            c->d_bond_damage, c->d_tmp_bond_damage,
            c->d_bond_plastic, c->d_tmp_bond_plastic);
        std::swap(c->d_bond_partner, c->d_tmp_bond_partner);
        std::swap(c->d_bond_restlen, c->d_tmp_bond_restlen);
        std::swap(c->d_bond_stiffness, c->d_tmp_bond_stiffness);
        std::swap(c->d_bond_limit, c->d_tmp_bond_limit);
        std::swap(c->d_bond_damping, c->d_tmp_bond_damping);
        std::swap(c->d_bond_type_flags, c->d_tmp_bond_type_flags);
        if (has_deform) {
            std::swap(c->d_bond_damage, c->d_tmp_bond_damage);
            std::swap(c->d_bond_plastic, c->d_tmp_bond_plastic);
        }
    }

    if (flags & FEAT_STATE_DIFFUSION) {
        for (uint32_t ch = 0; ch < host_.num_state_channels; ++ch) {
            const size_t off = static_cast<size_t>(ch) * host_.max_particles;
            k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new,
                                                    c->d_state_channels + off,
                                                    c->d_tmp_state_channels + off);
        }
        std::swap(c->d_state_channels, c->d_tmp_state_channels);
    }
    if (flags & FEAT_PHASE_CHANGE) {
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_phase_latent, c->d_tmp_phase_latent);
        std::swap(c->d_phase_latent, c->d_tmp_phase_latent);
    }
    if (flags & FEAT_ACTIVE_BEHAVIOUR) {
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_active_react, c->d_tmp_active_react);
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_optical_brdf, c->d_tmp_optical_brdf);
        std::swap(c->d_active_react, c->d_tmp_active_react);
        std::swap(c->d_optical_brdf, c->d_tmp_optical_brdf);
    }
    if (flags & FEAT_ELLIPSOIDAL) {
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_orientation_quat, c->d_tmp_orientation_quat);
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_semi_axes, c->d_tmp_semi_axes);
        std::swap(c->d_orientation_quat, c->d_tmp_orientation_quat);
        std::swap(c->d_semi_axes, c->d_tmp_semi_axes);
    }
    if (flags & FEAT_SURFEL_COUPLING) {
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_surfel_binding, c->d_tmp_surfel_binding);
        std::swap(c->d_surfel_binding, c->d_tmp_surfel_binding);
    }
    if (flags & FEAT_MULTI_RES) {
        k_scatter_array<<<blocks, BLOCK_SIZE>>>(N, new_active, c->d_old_to_new, c->d_resolution_level, c->d_tmp_resolution_level);
        std::swap(c->d_resolution_level, c->d_tmp_resolution_level);
    }

    host_.active_count = new_active;
    params_.counts.x   = new_active;
    if (new_active == 0) return;
    const uint32_t ablocks = grid_blocks(new_active);

    // 1b. Phase 3B: Surfel Kinematics & Spatial Grid Binning (FEAT_SURFEL_COUPLING)
    if ((flags & FEAT_SURFEL_COUPLING) && params_.p3_counts.x > 0u) {
        const uint32_t S = params_.p3_counts.x;
        const uint32_t sblocks = grid_blocks(S);
        SM_CUDA_CHECK_VOID(cudaMemset(c->d_surfel_cell_count, 0, (G + 1u) * sizeof(uint32_t)));
        k_bin_surfels<<<sblocks, BLOCK_SIZE>>>(S, params_, dt, c->d_surfels, c->d_surfel_cell,
                                               c->d_surfel_local_idx, c->d_surfel_cell_count);
        thrust::device_ptr<uint32_t> sc_ptr(c->d_surfel_cell_count);
        thrust::device_ptr<uint32_t> so_ptr(c->d_surfel_cell_off);
        thrust::exclusive_scan(sc_ptr, sc_ptr + G + 1u, so_ptr);
        k_scatter_surfels<<<sblocks, BLOCK_SIZE>>>(S, c->d_surfel_cell, c->d_surfel_local_idx,
                                                   c->d_surfel_cell_off, c->d_surfels, c->d_tmp_surfels);
        std::swap(c->d_surfels, c->d_tmp_surfels);
    }

    // 2. Density & Tait Pressure
    k_density_pressure<<<ablocks, BLOCK_SIZE>>>(
        new_active, params_, c->d_materials, c->d_pos_h, c->d_vel_mass, c->d_mat_body_flags,
        c->d_cell_offset, c->d_cell_count, c->d_force_density, c->d_pressure_visc);

    // 2b. Opt-In Surface Normals + Non-Newtonian Shear Rate
    if (flags & (FEAT_SURFACE_TENSION | FEAT_NON_NEWTONIAN)) {
        k_surface_and_shear<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, c->d_materials, c->d_pos_h, c->d_vel_mass, c->d_force_density,
            c->d_mat_body_flags, c->d_cell_offset, c->d_cell_count,
            c->d_surface_normal, c->d_shear_rate, c->d_pressure_visc);
    }

    // 2c. Phase 3A: Ellipsoidal WPCA + Cardano 3x3 Eigen + Vorticity Advection
    if (flags & FEAT_ELLIPSOIDAL) {
        k_ellipsoidal_anisotropy<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, dt, c->d_pos_h, c->d_vel_mass, c->d_force_density,
            c->d_mat_body_flags, c->d_cell_offset, c->d_cell_count,
            c->d_orientation_quat, c->d_semi_axes);
    }

    // 3. Opt-In Hidden-State Diffusion
    if (flags & FEAT_STATE_DIFFUSION) {
        k_state_diffusion<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, dt, c->d_materials, c->d_pos_h, c->d_vel_mass,
            c->d_force_density, c->d_mat_body_flags, c->d_cell_offset, c->d_cell_count,
            c->d_state_channels, c->d_tmp_state_channels);
        std::swap(c->d_state_channels, c->d_tmp_state_channels);
    }

    // 3b. Opt-In Phase Change & Active Particle Reactions
    if (flags & (FEAT_PHASE_CHANGE | FEAT_ACTIVE_BEHAVIOUR)) {
        k_phase_and_reactions<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, dt, c->d_materials, c->d_mat_body_flags, c->d_pressure_visc,
            c->d_state_channels, c->d_phase_latent, c->d_active_react, c->d_optical_brdf);
    }

    // 4. Gather-Only Forces
    k_compute_forces<<<ablocks, BLOCK_SIZE>>>(
        new_active, params_, dt, c->d_materials, c->d_pos_h, c->d_vel_mass, c->d_pressure_visc,
        c->d_mat_body_flags, c->d_surface_normal, c->d_phase_latent, c->d_active_react,
        c->d_cell_offset, c->d_cell_count,
        c->d_orientation_quat, c->d_semi_axes,
        c->d_surfels, c->d_surfel_cell_off, c->d_surfel_cell_count, c->d_surfel_binding,
        c->d_bond_partner, c->d_bond_restlen, c->d_bond_stiffness, c->d_bond_limit,
        c->d_bond_damping, c->d_bond_type_flags, c->d_bond_damage, c->d_bond_plastic,
        c->d_force_density);

    // 4b. Opt-In Geometric Cutting Blade
    if ((flags & FEAT_PERMANENT_DEFORM) && blade_.p0.w > 0.5f && c->d_blade_react != nullptr) {
        SM_CUDA_CHECK_VOID(cudaMemset(c->d_blade_react, 0, 4 * sizeof(float)));
        k_apply_cutting<<<ablocks, BLOCK_SIZE>>>(
            new_active, host_.max_bonds_per_particle, blade_,
            c->d_pos_h, c->d_bond_partner, c->d_bond_restlen, c->d_bond_stiffness,
            c->d_bond_type_flags, c->d_mat_body_flags, c->d_blade_react);
        float react_host[4] = {0, 0, 0, 0};
        SM_CUDA_CHECK_VOID(cudaMemcpy(react_host, c->d_blade_react, 4 * sizeof(float), cudaMemcpyDeviceToHost));
        blade_.reaction_force.x = react_host[0];
        blade_.reaction_force.y = react_host[1];
        blade_.reaction_force.z = react_host[2];
        blade_.reaction_force.w += react_host[3];
    }

    // 5. Symplectic Leapfrog Integration
    k_integrate<<<ablocks, BLOCK_SIZE>>>(
        new_active, params_, dt, c->d_mat_body_flags, c->d_force_density,
        c->d_pos_h, c->d_vel_mass, c->d_vel_eval);

    // 6. Phase 3C: Multi-Resolution Dynamic Foveation Split & Merge (FEAT_MULTI_RES)
    if ((flags & FEAT_MULTI_RES) && (params_.p3_counts.w & P3FLAG_ENABLE_ADAPT)) {
        // Advect moving foveation ROIs on host and upload small UBO array
        const uint32_t num_rois = params_.p3_counts.y;
        for (uint32_t r = 0; r < num_rois; ++r) {
            if (foveation_rois_[r].r_out_h_range.w >= 0.5f) {
                foveation_rois_[r].center_r_in.x += foveation_rois_[r].vel_mode.x * dt;
                foveation_rois_[r].center_r_in.y += foveation_rois_[r].vel_mode.y * dt;
                foveation_rois_[r].center_r_in.z += foveation_rois_[r].vel_mode.z * dt;
            }
        }
        if (num_rois > 0u) {
            SM_CUDA_CHECK_VOID(cudaMemcpy(c->d_foveation_rois, foveation_rois_,
                                          num_rois * sizeof(FoveationDesc), cudaMemcpyHostToDevice));
        }

        k_mr_classify<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, c->d_materials, c->d_foveation_rois,
            c->d_pos_h, c->d_vel_mass, c->d_mat_body_flags,
            c->d_resolution_level, c->d_target_mass, c->d_merge_elig, c->d_split_flag);

        // Deterministic mutual 2 -> 1 merge
        SM_CUDA_CHECK_VOID(cudaMemset(c->d_mr_counters, 0, 2 * sizeof(uint32_t)));
        k_mr_find_merge_partner<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, c->d_pos_h, c->d_vel_mass, c->d_mat_body_flags, c->d_particle_id,
            c->d_cell_offset, c->d_cell_count, c->d_target_mass, c->d_merge_elig, c->d_merge_partner);
        k_mr_apply_merge<<<ablocks, BLOCK_SIZE>>>(
            new_active, params_, c->d_materials, c->d_merge_partner, c->d_particle_id,
            c->d_pos_h, c->d_vel_mass, c->d_vel_eval, c->d_mat_body_flags,
            c->d_state_channels, c->d_orientation_quat, c->d_semi_axes,
            c->d_resolution_level, c->d_mr_counters);
        k_mr_retire_merged<<<ablocks, BLOCK_SIZE>>>(
            new_active, c->d_merge_partner, c->d_particle_id, c->d_vel_mass, c->d_mat_body_flags);

        // Deterministic 1 -> 2 split via exclusive prefix sum
        thrust::device_ptr<uint32_t> sf_ptr(c->d_split_flag);
        thrust::device_ptr<uint32_t> so_ptr(c->d_split_offset);
        thrust::exclusive_scan(sf_ptr, sf_ptr + new_active, so_ptr);

        uint32_t last_flag = 0, last_off = 0, merges_step = 0;
        SM_CUDA_CHECK_VOID(cudaMemcpy(&last_flag,   c->d_split_flag + (new_active - 1u),   sizeof(uint32_t), cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK_VOID(cudaMemcpy(&last_off,    c->d_split_offset + (new_active - 1u), sizeof(uint32_t), cudaMemcpyDeviceToHost));
        SM_CUDA_CHECK_VOID(cudaMemcpy(&merges_step, c->d_mr_counters + 1,                  sizeof(uint32_t), cudaMemcpyDeviceToHost));
        total_merges_ += merges_step;

        uint32_t num_splits = last_off + last_flag;
        const uint32_t avail = host_.max_particles - new_active;
        if (num_splits > avail) num_splits = avail;
        if (num_splits > 0u) {
            const uint32_t step_idx = static_cast<uint32_t>(params_.limits_time.w);
            k_mr_apply_split<<<ablocks, BLOCK_SIZE>>>(
                new_active, step_idx, params_, c->d_materials, c->d_split_flag, c->d_split_offset,
                c->d_pos_h, c->d_vel_mass, c->d_vel_eval, c->d_force_density, c->d_pressure_visc,
                c->d_mat_body_flags, c->d_particle_id, c->d_state_channels,
                c->d_phase_latent, c->d_active_react, c->d_optical_brdf,
                c->d_orientation_quat, c->d_semi_axes, c->d_surfel_binding,
                c->d_bond_partner, c->d_bond_type_flags, c->d_resolution_level);
            host_.active_count = new_active + num_splits;
            params_.counts.x   = host_.active_count;
            total_splits_     += num_splits;
        }
    }
}

} // namespace sm
