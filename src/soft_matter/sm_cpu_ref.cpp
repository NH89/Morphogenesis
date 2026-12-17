#include "sm_solver.h"
#include "sm_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <unordered_map>

namespace sm {

// Complete empty definition if CUDA backend is compiled separately
SoftMatterSolver::SoftMatterSolver() = default;

SoftMatterSolver::~SoftMatterSolver() {
    if (cfg_.backend == Backend::CUDA) {
        cuda_destroy();
    }
}

bool SoftMatterSolver::init(const SolverConfig& cfg, const MaterialPalette& palette) {
    if (cfg_.backend == Backend::CUDA && cuda_) {
        cuda_destroy();
    }

    cfg_     = cfg;
    palette_ = palette;
    if (palette_.count == 0) {
        palette_.mats[0] = make_default_water();
        palette_.count   = 1;
    }

    // Domain and spatial grid dimensions
    // Uniform mode: cell_size = smoothing_radius h.
    // Multi-res mode (FEAT_MULTI_RES): cell_size = h_max so 3x3x3 cell search covers max(h_i, h_j)!
    const float h_min = (cfg.smoothing_radius > 1e-6f) ? cfg.smoothing_radius : 0.01f;
    const bool  is_mr = (cfg.feature_flags & FEAT_MULTI_RES) != 0;
    const float h_max = is_mr
        ? ((cfg.smoothing_radius_max > h_min) ? cfg.smoothing_radius_max : (2.0f * h_min))
        : h_min;
    const float cell_size = h_max;
    const float inv_cell  = 1.0f / cell_size;

    const float dx = sm_max(cfg.domain_max.x - cfg.domain_min.x, cell_size);
    const float dy = sm_max(cfg.domain_max.y - cfg.domain_min.y, cell_size);
    const float dz = sm_max(cfg.domain_max.z - cfg.domain_min.z, cell_size);

    const int32_t nx = std::max(1, static_cast<int32_t>(std::ceil(dx * inv_cell)));
    const int32_t ny = std::max(1, static_cast<int32_t>(std::ceil(dy * inv_cell)));
    const int32_t nz = std::max(1, static_cast<int32_t>(std::ceil(dz * inv_cell)));
    const uint32_t total_cells = static_cast<uint32_t>(nx) * static_cast<uint32_t>(ny) * static_cast<uint32_t>(nz);

    // Ensure FEAT_PHASE_CHANGE implies FEAT_STATE_DIFFUSION (temperature channel)
    uint32_t flags = cfg.feature_flags;
    if (flags & FEAT_PHASE_CHANGE) {
        flags |= FEAT_STATE_DIFFUSION;
    }
    if (flags & FEAT_PERMANENT_DEFORM) {
        flags |= FEAT_FIBROUS_SOLIDS;
    }
    cfg_.feature_flags = flags;

    const uint32_t state_chans = (flags & FEAT_STATE_DIFFUSION)
        ? std::min(std::max(cfg.num_state_channels, 2u), MAX_STATE_CHANNELS)
        : 0u;
    const uint32_t max_bonds = (flags & FEAT_FIBROUS_SOLIDS) ? cfg.max_bonds_per_particle : 0u;

    host_.allocate(cfg.max_particles, total_cells, flags, max_bonds, state_chans);

    const uint32_t p3_subflags =
        (cfg.auto_pca_anisotropy ? P3FLAG_AUTO_PCA_ANISO : 0u) |
        (cfg.enable_multi_res_adapt ? P3FLAG_ENABLE_ADAPT : 0u);

    params_.domain_min      = cfg.domain_min;
    params_.domain_max      = cfg.domain_max;
    params_.gravity_dt      = Float4{cfg.gravity.x, cfg.gravity.y, cfg.gravity.z, 1e-4f};
    params_.cell_size_h     = Float4{cell_size, inv_cell, h_min, static_cast<float>(cfg.kernel_type)};
    params_.grid_res        = Int4{nx, ny, nz, static_cast<int32_t>(total_cells)};
    params_.counts          = Uint4{0u, cfg.max_particles, max_bonds, state_chans};
    params_.features        = Uint4{flags, palette_.count, 0u, 0u};
    params_.boundary_params = Float4{cfg.wall_stiffness, cfg.wall_damping, cfg.wall_friction_mu, cfg.restitution};
    params_.ambient_params  = Float4{cfg.ambient_temp_K, cfg.ambient_moisture, cfg.cfl_factor, cfg.xsph_eps};
    params_.limits_time     = Float4{cfg.max_accel_diag, cfg.max_vel_diag, 0.0f, 0.0f};
    params_.p3_counts       = Uint4{0u, 0u, cfg.adapt_cooldown_steps, p3_subflags};
    params_.p3_multi_res    = Float4{h_min, h_max, cfg.split_mass_ratio, cfg.merge_mass_ratio};

    std::memset(emitters_, 0, sizeof(emitters_));
    std::memset(sinks_, 0, sizeof(sinks_));
    std::memset(foveation_rois_, 0, sizeof(foveation_rois_));
    std::memset(emitter_accum_, 0, sizeof(emitter_accum_));
    std::memset(emitter_sample_seq_, 0, sizeof(emitter_sample_seq_));
    std::memset(&blade_, 0, sizeof(blade_));

    emitted_mass_kg_  = 0.0;
    sunk_mass_kg_     = 0.0;
    emitted_count_    = 0;
    sunk_count_       = 0;
    total_splits_     = 0;
    total_merges_     = 0;
    next_particle_id_ = 0;

    if (cfg_.backend == Backend::CUDA) {
        return cuda_init();
    }
    return true;
}

uint32_t SoftMatterSolver::add_particle(float x, float y, float z,
                                        float vx, float vy, float vz,
                                        float mass, float h,
                                        uint32_t material_id,
                                        uint32_t body_id,
                                        uint32_t surface_id,
                                        uint32_t flags) {
    if (host_.active_count >= host_.max_particles) return INVALID_INDEX;
    const uint32_t idx = host_.active_count++;
    params_.counts.x   = host_.active_count;

    const uint32_t mid = (material_id < palette_.count) ? material_id : 0u;
    const float use_h  = (h > 0.0f) ? h : params_.cell_size_h.z;

    host_.pos_h[idx]          = Float4{x, y, z, use_h};
    host_.vel_mass[idx]       = Float4{vx, vy, vz, mass};
    host_.vel_eval[idx]       = Float4{vx, vy, vz, 0.0f};
    host_.force_density[idx]  = Float4{0.0f, 0.0f, 0.0f, palette_.mats[mid].rest_density};
    host_.pressure_visc[idx]  = Float4{0.0f, palette_.mats[mid].viscosity, 0.0f, 10.0f};
    host_.mat_body_flags[idx] = Uint4{mid, body_id, surface_id, flags | PFLAG_ACTIVE};
    host_.particle_id[idx]    = next_particle_id_++;

    if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
        if (host_.num_state_channels > CHAN_TEMPERATURE) {
            host_.state_channels[CHAN_TEMPERATURE * host_.max_particles + idx] = params_.ambient_params.x;
        }
        if (host_.num_state_channels > CHAN_MOISTURE) {
            host_.state_channels[CHAN_MOISTURE * host_.max_particles + idx] = params_.ambient_params.y;
        }
    }
    if (host_.feature_flags & FEAT_PHASE_CHANGE) {
        float phase_f = (flags & PFLAG_GAS_PHASE) ? 2.0f : ((flags & PFLAG_FLUID_PHASE) ? 1.0f : 0.0f);
        host_.phase_latent[idx] = Float4{phase_f, phase_f, (phase_f >= 1.0f ? 1.0f : 0.0f), 0.0f};
    }
    if (host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR) {
        const MaterialClass& m = palette_.mats[mid];
        host_.active_react[idx] = Float4{0.0f, 0.0f, 1.0f, 0.0f};
        host_.optical_brdf[idx] = Float4{m.albedo_r, m.albedo_g, m.albedo_b, m.roughness};
    }
    if (host_.feature_flags & FEAT_ELLIPSOIDAL) {
        const float r0 = 0.5f * use_h;
        host_.orientation_quat[idx] = Float4{0.0f, 0.0f, 0.0f, 1.0f};
        host_.semi_axes[idx]        = Float4{r0, r0, r0, 1.0f};
    }
    if (host_.feature_flags & FEAT_SURFEL_COUPLING) {
        host_.surfel_binding[idx] = Uint4{INVALID_INDEX, 0u, 0u, 0u};
    }
    if (host_.feature_flags & FEAT_MULTI_RES) {
        host_.resolution_level[idx] = pack_res_meta(0u, 0u, 0u);
    }
    if (host_.feature_flags & FEAT_MULTI_GPU) {
        host_.global_particle_id[idx] = static_cast<uint64_t>(host_.particle_id[idx]);
    }
    return idx;
}

bool SoftMatterSolver::add_symmetric_bond(uint32_t idx_i, uint32_t idx_j,
                                          float rest_len, float stiffness,
                                          float limit_strain, float damping,
                                          uint32_t bond_type, uint32_t bond_flags) {
    if (!(host_.feature_flags & FEAT_FIBROUS_SOLIDS)) return false;
    if (idx_i >= host_.active_count || idx_j >= host_.active_count || idx_i == idx_j) return false;

    const uint32_t K = host_.max_bonds_per_particle;
    uint32_t slot_i = INVALID_INDEX;
    uint32_t slot_j = INVALID_INDEX;

    for (uint32_t b = 0; b < K; ++b) {
        const uint32_t p = host_.bond_partner[idx_i * K + b];
        if (p == idx_j) return false; // duplicate bond
        if (p == INVALID_INDEX && slot_i == INVALID_INDEX) slot_i = b;
    }
    for (uint32_t b = 0; b < K; ++b) {
        const uint32_t p = host_.bond_partner[idx_j * K + b];
        if (p == idx_i) return false;
        if (p == INVALID_INDEX && slot_j == INVALID_INDEX) slot_j = b;
    }
    if (slot_i == INVALID_INDEX || slot_j == INVALID_INDEX) return false;

    const uint32_t tf = make_bond_type_flags(bond_type, bond_flags);

    auto write_slot = [&](uint32_t p_idx, uint32_t b_slot, uint32_t partner) {
        const size_t s = static_cast<size_t>(p_idx) * K + b_slot;
        host_.bond_partner[s]    = partner;
        host_.bond_restlen[s]    = rest_len;
        host_.bond_stiffness[s]  = stiffness;
        host_.bond_limit[s]      = limit_strain;
        host_.bond_damping[s]    = damping;
        host_.bond_type_flags[s] = tf;
        if (host_.feature_flags & FEAT_PERMANENT_DEFORM) {
            host_.bond_damage[s]         = 0.0f;
            host_.bond_plastic_strain[s] = 0.0f;
        }
    };

    write_slot(idx_i, slot_i, idx_j);
    write_slot(idx_j, slot_j, idx_i);
    return true;
}

void SoftMatterSolver::set_state_channel(uint32_t idx, uint32_t channel, float value) {
    if (!(host_.feature_flags & FEAT_STATE_DIFFUSION)) return;
    if (idx >= host_.max_particles || channel >= host_.num_state_channels) return;
    host_.state_channels[static_cast<size_t>(channel) * host_.max_particles + idx] = value;
}

float SoftMatterSolver::get_state_channel(uint32_t idx, uint32_t channel) const {
    if (!(host_.feature_flags & FEAT_STATE_DIFFUSION)) return 0.0f;
    if (idx >= host_.max_particles || channel >= host_.num_state_channels) return 0.0f;
    return host_.state_channels[static_cast<size_t>(channel) * host_.max_particles + idx];
}

uint32_t SoftMatterSolver::add_emitter(const EmitterDesc& e) {
    if (params_.features.z >= MAX_EMITTERS) return INVALID_INDEX;
    const uint32_t id = params_.features.z++;
    emitters_[id] = e;
    emitter_accum_[id] = 0.0f;
    emitter_sample_seq_[id] = 0u;
    return id;
}

uint32_t SoftMatterSolver::add_sink(const SinkDesc& s) {
    if (params_.features.w >= MAX_SINKS) return INVALID_INDEX;
    const uint32_t id = params_.features.w++;
    sinks_[id] = s;
    return id;
}

void SoftMatterSolver::set_cutting_blade(const CuttingBladeDesc& blade) {
    blade_ = blade;
}

void SoftMatterSolver::set_body_activation(uint32_t body_id, float activation) {
    if (!(host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR)) return;
    const float a = sm_clamp(activation, 0.0f, 1.0f);
    for (uint32_t i = 0; i < host_.active_count; ++i) {
        if (host_.mat_body_flags[i].y == body_id) {
            host_.active_react[i].x = a;
        }
    }
}

void SoftMatterSolver::set_particle_activation(uint32_t idx, float activation) {
    if (!(host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR)) return;
    if (idx < host_.active_count) {
        host_.active_react[idx].x = sm_clamp(activation, 0.0f, 1.0f);
    }
}

void SoftMatterSolver::set_particle_fixed_pos(uint32_t idx, float x, float y, float z,
                                              float vx, float vy, float vz) {
    if (idx >= host_.active_count) return;
    host_.pos_h[idx].x = x;
    host_.pos_h[idx].y = y;
    host_.pos_h[idx].z = z;
    host_.vel_mass[idx].x = vx;
    host_.vel_mass[idx].y = vy;
    host_.vel_mass[idx].z = vz;
    host_.vel_eval[idx].x = vx;
    host_.vel_eval[idx].y = vy;
    host_.vel_eval[idx].z = vz;
}

void SoftMatterSolver::set_particle_ellipsoid(uint32_t idx, const Float4& quat, const Float4& semi_axes, bool mark_thin) {
    if (!(host_.feature_flags & FEAT_ELLIPSOIDAL) || idx >= host_.active_count) return;
    const float qlen = std::sqrt(quat.x * quat.x + quat.y * quat.y + quat.z * quat.z + quat.w * quat.w);
    Float4 q = (qlen > 1e-9f) ? Float4{quat.x / qlen, quat.y / qlen, quat.z / qlen, quat.w / qlen}
                              : Float4{0.0f, 0.0f, 0.0f, 1.0f};
    if (q.w < 0.0f) { q.x = -q.x; q.y = -q.y; q.z = -q.z; q.w = -q.w; }
    const float a1 = sm_max(semi_axes.x, 1e-6f);
    const float a2 = sm_max(semi_axes.y, 1e-6f);
    const float a3 = sm_max(semi_axes.z, 1e-6f);
    host_.orientation_quat[idx] = q;
    host_.semi_axes[idx]        = Float4{a1, a2, a3, a3 / a1};
    if (mark_thin) {
        host_.mat_body_flags[idx].w |= PFLAG_THIN_STRUCTURE;
    }
}

uint32_t SoftMatterSolver::add_surfel(const SurfelDesc& s) {
    if (!(host_.feature_flags & FEAT_SURFEL_COUPLING)) return INVALID_INDEX;
    if (host_.surfels.size() >= cfg_.max_surfels) return INVALID_INDEX;
    SurfelDesc sc = s;
    const float nlen = std::sqrt(sc.normal_minor.x * sc.normal_minor.x +
                                 sc.normal_minor.y * sc.normal_minor.y +
                                 sc.normal_minor.z * sc.normal_minor.z);
    if (nlen > 1e-9f) {
        sc.normal_minor.x /= nlen; sc.normal_minor.y /= nlen; sc.normal_minor.z /= nlen;
    } else {
        sc.normal_minor.x = 0.0f; sc.normal_minor.y = 1.0f; sc.normal_minor.z = 0.0f;
    }
    if (sc.normal_minor.w <= 0.0f) sc.normal_minor.w = sc.pos_radius.w;
    sc.meta.z |= SFLAG_ACTIVE;
    const uint32_t id = static_cast<uint32_t>(host_.surfels.size());
    host_.surfels.push_back(sc);
    params_.p3_counts.x = static_cast<uint32_t>(host_.surfels.size());
    return id;
}

void SoftMatterSolver::set_surfels(const std::vector<SurfelDesc>& surfels) {
    if (!(host_.feature_flags & FEAT_SURFEL_COUPLING)) return;
    host_.surfels.clear();
    const size_t n = std::min<size_t>(surfels.size(), cfg_.max_surfels);
    host_.surfels.reserve(n);
    for (size_t i = 0; i < n; ++i) add_surfel(surfels[i]);
    params_.p3_counts.x = static_cast<uint32_t>(host_.surfels.size());
}

uint32_t SoftMatterSolver::add_foveation_roi(const FoveationDesc& roi) {
    if (params_.p3_counts.y >= MAX_FOVEATION_ROIS) return INVALID_INDEX;
    const uint32_t id = params_.p3_counts.y++;
    foveation_rois_[id] = roi;
    return id;
}

void SoftMatterSolver::set_foveation_roi(uint32_t roi_id, const FoveationDesc& roi) {
    if (roi_id < MAX_FOVEATION_ROIS) {
        foveation_rois_[roi_id] = roi;
        if (roi_id >= params_.p3_counts.y) params_.p3_counts.y = roi_id + 1u;
    }
}

void SoftMatterSolver::clear_foveation_rois() {
    std::memset(foveation_rois_, 0, sizeof(foveation_rois_));
    params_.p3_counts.y = 0u;
}

bool SoftMatterSolver::upload_to_device() {
    if (cfg_.backend == Backend::CUDA) {
        return cuda_upload();
    }
    return true;
}

bool SoftMatterSolver::download_to_host() {
    if (cfg_.backend == Backend::CUDA) {
        return cuda_download();
    }
    return true;
}

// ---------------------------------------------------------------------------
// Step Execution
// ---------------------------------------------------------------------------
void SoftMatterSolver::step(float dt) {
    params_.gravity_dt.w = dt;
    if (cfg_.backend == Backend::CUDA) {
        cuda_step(dt);
        params_.limits_time.z += dt;
        params_.limits_time.w += 1.0f;
        return;
    }

    if (host_.feature_flags & FEAT_SOURCES_SINKS) {
        cpu_sources_and_sinks(dt);
    }
    if (host_.active_count == 0) {
        params_.limits_time.z += dt;
        params_.limits_time.w += 1.0f;
        return;
    }

    cpu_spatial_sort();
    if (host_.feature_flags & FEAT_SURFEL_COUPLING) {
        cpu_bin_surfels();
    }
    cpu_density_pressure_normals();
    if (host_.feature_flags & FEAT_ELLIPSOIDAL) {
        cpu_ellipsoidal_anisotropy(dt);
    }
    if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
        cpu_state_diffusion(dt);
    }
    if (host_.feature_flags & (FEAT_PHASE_CHANGE | FEAT_ACTIVE_BEHAVIOUR)) {
        cpu_phase_and_reactions(dt);
    }
    cpu_compute_forces(dt);
    if ((host_.feature_flags & FEAT_PERMANENT_DEFORM) && blade_.p0.w > 0.5f) {
        cpu_apply_cutting();
    }
    cpu_integrate(dt);
    if ((host_.feature_flags & FEAT_MULTI_RES) && (params_.p3_counts.w & P3FLAG_ENABLE_ADAPT)) {
        cpu_multi_res_adapt(dt);
    }

    params_.limits_time.z += dt;
    params_.limits_time.w += 1.0f;
}

float SoftMatterSolver::step_adaptive(float dt_min, float dt_max) {
    const float cfl = compute_cfl_dt();
    const float dt  = sm_clamp(cfl, dt_min, dt_max);
    step(dt);
    return dt;
}

// ---------------------------------------------------------------------------
// CPU Reference: Spatial Hash + Sink Retirement + Bond-Preserving Sort
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_spatial_sort() {
    const uint32_t N = host_.active_count;
    const uint32_t G = host_.total_cells;
    const float inv_cell = params_.cell_size_h.y;
    const bool check_sinks = ((host_.feature_flags & FEAT_SOURCES_SINKS) != 0) && (params_.features.w > 0);
    const uint32_t num_sinks = params_.features.w;

    std::fill(host_.cell_count.begin(), host_.cell_count.end(), 0u);

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 p = host_.pos_h[i];
        const Uint4 mbf = host_.mat_body_flags[i];
        const uint32_t mid = mbf.x;
        const bool retired = (mbf.w & PFLAG_ACTIVE) == 0u;
        bool sunk = false;
        if (!retired && check_sinks) {
            for (uint32_t s = 0; s < num_sinks; ++s) {
                if (point_in_sink(sinks_[s], p.x, p.y, p.z, mid)) {
                    sunk = true;
                    break;
                }
            }
        }
        uint32_t cell;
        if (retired) {
            cell = G; // Retired by multi-res merge -> compacted out cleanly without sink flux count
        } else if (sunk) {
            cell = G; // Sentinel sink bucket -> compacted out of [0, new_active)
            sunk_count_++;
            sunk_mass_kg_ += static_cast<double>(host_.vel_mass[i].w);
        } else {
            cell = static_cast<uint32_t>(
                pos_to_cell(p.x, p.y, p.z, params_.domain_min, inv_cell, params_.grid_res));
        }
        host_.grid_cell[i]      = cell;
        host_.grid_local_idx[i] = host_.cell_count[cell]++;
    }

    // Exclusive prefix sum over G + 1 buckets (bucket G holds retired particles)
    uint32_t sum = 0;
    for (uint32_t c = 0; c <= G; ++c) {
        host_.cell_offset[c] = sum;
        sum += host_.cell_count[c];
    }
    const uint32_t new_active = host_.cell_offset[G];

    // Compute old_to_new permutation
    for (uint32_t i = 0; i < N; ++i) {
        host_.old_to_new[i] = host_.cell_offset[host_.grid_cell[i]] + host_.grid_local_idx[i];
    }

    // Helper lambda to reorder any per-particle vector of size >= N
    auto reorder = [&](auto& vec) {
        if (vec.empty()) return;
        std::vector<typename std::decay_t<decltype(vec)>::value_type> tmp(N);
        for (uint32_t i = 0; i < N; ++i) {
            tmp[host_.old_to_new[i]] = vec[i];
        }
        std::copy(tmp.begin(), tmp.begin() + new_active, vec.begin());
    };

    reorder(host_.pos_h);
    reorder(host_.vel_mass);
    reorder(host_.vel_eval);
    reorder(host_.force_density);
    reorder(host_.pressure_visc);
    reorder(host_.mat_body_flags);
    reorder(host_.particle_id);

    if (host_.feature_flags & FEAT_NON_NEWTONIAN)   reorder(host_.shear_rate);
    if (host_.feature_flags & FEAT_SURFACE_TENSION) reorder(host_.surface_normal);
    if (host_.feature_flags & FEAT_PHASE_CHANGE)    reorder(host_.phase_latent);
    if (host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR) {
        reorder(host_.active_react);
        reorder(host_.optical_brdf);
    }
    if (host_.feature_flags & FEAT_ELLIPSOIDAL) {
        reorder(host_.orientation_quat);
        reorder(host_.semi_axes);
    }
    if (host_.feature_flags & FEAT_SURFEL_COUPLING) reorder(host_.surfel_binding);
    if (host_.feature_flags & FEAT_MULTI_RES)       reorder(host_.resolution_level);
    if (host_.feature_flags & FEAT_MULTI_GPU)       reorder(host_.global_particle_id);

    // Reorder multi-channel hidden state buffers
    if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
        std::vector<float> tmp(N);
        for (uint32_t c = 0; c < host_.num_state_channels; ++c) {
            const size_t base = static_cast<size_t>(c) * host_.max_particles;
            for (uint32_t i = 0; i < N; ++i) {
                tmp[host_.old_to_new[i]] = host_.state_channels[base + i];
            }
            std::copy(tmp.begin(), tmp.begin() + new_active, host_.state_channels.begin() + base);
        }
    }

    // Reorder bond arrays AND remap bond_partner[] via old_to_new[], severing bonds to retired particles
    if (host_.feature_flags & FEAT_FIBROUS_SOLIDS) {
        const uint32_t K = host_.max_bonds_per_particle;
        const size_t active_bonds = static_cast<size_t>(new_active) * K;
        std::vector<uint32_t> tmp_partner(active_bonds, INVALID_INDEX);
        std::vector<float>    tmp_restlen(active_bonds, 0.0f);
        std::vector<float>    tmp_stiff(active_bonds, 0.0f);
        std::vector<float>    tmp_limit(active_bonds, 0.0f);
        std::vector<float>    tmp_damp(active_bonds, 0.0f);
        std::vector<uint32_t> tmp_tf(active_bonds, 0u);
        std::vector<float>    tmp_dmg;
        std::vector<float>    tmp_pl;
        const bool has_deform = (host_.feature_flags & FEAT_PERMANENT_DEFORM) != 0;
        if (has_deform) {
            tmp_dmg.assign(active_bonds, 0.0f);
            tmp_pl.assign(active_bonds, 0.0f);
        }

        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t new_i = host_.old_to_new[i];
            if (new_i >= new_active) continue; // retired particle
            const size_t src_base = static_cast<size_t>(i) * K;
            const size_t dst_base = static_cast<size_t>(new_i) * K;
            for (uint32_t b = 0; b < K; ++b) {
                const uint32_t old_partner = host_.bond_partner[src_base + b];
                uint32_t new_partner = INVALID_INDEX;
                uint32_t tf = host_.bond_type_flags[src_base + b];
                if (old_partner != INVALID_INDEX && old_partner < N) {
                    const uint32_t mapped = host_.old_to_new[old_partner];
                    if (mapped < new_active) {
                        new_partner = mapped;
                    } else {
                        // Partner entered a sink -> cleanly break bond
                        tf = (tf & ~BFLAG_INTACT) | BFLAG_BROKEN;
                    }
                }
                tmp_partner[dst_base + b] = new_partner;
                tmp_restlen[dst_base + b] = host_.bond_restlen[src_base + b];
                tmp_stiff[dst_base + b]   = host_.bond_stiffness[src_base + b];
                tmp_limit[dst_base + b]   = host_.bond_limit[src_base + b];
                tmp_damp[dst_base + b]    = host_.bond_damping[src_base + b];
                tmp_tf[dst_base + b]      = tf;
                if (has_deform) {
                    tmp_dmg[dst_base + b] = host_.bond_damage[src_base + b];
                    tmp_pl[dst_base + b]  = host_.bond_plastic_strain[src_base + b];
                }
            }
        }

        std::copy(tmp_partner.begin(), tmp_partner.end(), host_.bond_partner.begin());
        std::copy(tmp_restlen.begin(), tmp_restlen.end(), host_.bond_restlen.begin());
        std::copy(tmp_stiff.begin(),   tmp_stiff.end(),   host_.bond_stiffness.begin());
        std::copy(tmp_limit.begin(),   tmp_limit.end(),   host_.bond_limit.begin());
        std::copy(tmp_damp.begin(),    tmp_damp.end(),    host_.bond_damping.begin());
        std::copy(tmp_tf.begin(),      tmp_tf.end(),      host_.bond_type_flags.begin());
        if (has_deform) {
            std::copy(tmp_dmg.begin(), tmp_dmg.end(), host_.bond_damage.begin());
            std::copy(tmp_pl.begin(),  tmp_pl.end(),  host_.bond_plastic_strain.begin());
        }
    }

    // Clear retired tail's bond slots if shrinking
    host_.active_count = new_active;
    params_.counts.x   = new_active;
}

// ---------------------------------------------------------------------------
// CPU Reference: Density, Tait EOS Pressure, Surface Normals & Shear Rate
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_density_pressure_normals() {
    const uint32_t N = host_.active_count;
    const Int4 gres  = params_.grid_res;
    const float inv_cell = params_.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params_.cell_size_h.w);
    const bool do_st     = (host_.feature_flags & FEAT_SURFACE_TENSION) != 0;
    const bool do_nn     = (host_.feature_flags & FEAT_NON_NEWTONIAN) != 0;

    // Pass 1: Density & Pressure
    for (uint32_t i = 0; i < N; ++i) {
        const Float4 pi = host_.pos_h[i];
        const float  hi = pi.w;
        const uint32_t mid = host_.mat_body_flags[i].x;
        const MaterialClass& mat = palette_.mats[mid];

        const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params_.domain_min.x) * inv_cell)), 0, gres.x - 1);
        const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params_.domain_min.y) * inv_cell)), 0, gres.y - 1);
        const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params_.domain_min.z) * inv_cell)), 0, gres.z - 1);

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
                    const uint32_t start = host_.cell_offset[cell];
                    const uint32_t end   = start + host_.cell_count[cell];

                    for (uint32_t j = start; j < end; ++j) {
                        const Float4 pj = host_.pos_h[j];
                        const float rx = pi.x - pj.x;
                        const float ry = pi.y - pj.y;
                        const float rz = pi.z - pj.z;
                        const float r2 = rx * rx + ry * ry + rz * rz;
                        const float hmax = sm_max(hi, pj.w);
                        if (r2 < hmax * hmax) {
                            const float r = std::sqrt(r2);
                            const float mj = host_.vel_mass[j].w;
                            rho += mj * sph_W_sym(r, hi, pj.w, ktype);
                        }
                    }
                }
            }
        }

        const float safe_rho = sm_max(rho, 1e-3f * mat.rest_density);
        const float P  = tait_pressure(safe_rho, mat.rest_density, mat.eos_stiffness, mat.eos_gamma);
        const float cs = std::sqrt(sm_max(mat.eos_stiffness * mat.eos_gamma / sm_max(mat.rest_density, 1e-3f), 1.0f));

        host_.force_density[i].w = safe_rho;
        host_.pressure_visc[i].x = P;
        host_.pressure_visc[i].y = mat.viscosity;
        host_.pressure_visc[i].z = 0.0f;
        host_.pressure_visc[i].w = cs;
    }

    // Pass 2 (Opt-In ONLY): Akinci surface normals + Non-Newtonian strain rate
    if (!do_st && !do_nn) return;

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 pi   = host_.pos_h[i];
        const Float4 vi   = host_.vel_mass[i];
        const float  hi   = pi.w;
        const Uint4  mbfi = host_.mat_body_flags[i];
        const uint32_t midi = mbfi.x;
        const bool is_fluid_i = (mbfi.w & PFLAG_FLUID_PHASE) != 0;

        const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params_.domain_min.x) * inv_cell)), 0, gres.x - 1);
        const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params_.domain_min.y) * inv_cell)), 0, gres.y - 1);
        const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params_.domain_min.z) * inv_cell)), 0, gres.z - 1);

        float snx = 0.0f, sny = 0.0f, snz = 0.0f;
        // 3x3 velocity gradient tensor L_ab = d(v_a)/d(x_b)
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
                    const uint32_t start = host_.cell_offset[cell];
                    const uint32_t end   = start + host_.cell_count[cell];

                    for (uint32_t j = start; j < end; ++j) {
                        if (j == i) continue;
                        const Float4 pj = host_.pos_h[j];
                        const float rx = pi.x - pj.x;
                        const float ry = pi.y - pj.y;
                        const float rz = pi.z - pj.z;
                        const float r2 = rx * rx + ry * ry + rz * rz;
                        const float hmax = sm_max(hi, pj.w);
                        if (r2 >= hmax * hmax || r2 < 1e-16f) continue;

                        const float r    = std::sqrt(r2);
                        const float mj   = host_.vel_mass[j].w;
                        const float rhoj = host_.force_density[j].w;
                        const float volj = mj / rhoj;
                        const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                        const float gx = gfac * rx;
                        const float gy = gfac * ry;
                        const float gz = gfac * rz;

                        const Uint4 mbfj = host_.mat_body_flags[j];
                        if (do_st && is_fluid_i && (mbfj.w & PFLAG_FLUID_PHASE) && mbfj.x == midi) {
                            // Outward surface normal: n_i = -h * sum (m_j / rho_j) * grad_i W_ij
                            snx -= hi * volj * gx;
                            sny -= hi * volj * gy;
                            snz -= hi * volj * gz;
                        }
                        if (do_nn) {
                            const Float4 vj = host_.vel_mass[j];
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

        if (do_st) {
            const float nmag = std::sqrt(snx * snx + sny * sny + snz * snz);
            host_.surface_normal[i] = Float4{snx, sny, snz, nmag};
        }
        if (do_nn) {
            const float E00 = L00, E11 = L11, E22 = L22;
            const float E01 = 0.5f * (L01 + L10);
            const float E02 = 0.5f * (L02 + L20);
            const float E12 = 0.5f * (L12 + L21);
            const float trE2 = E00 * E00 + E11 * E11 + E22 * E22 + 2.0f * (E01 * E01 + E02 * E02 + E12 * E12);
            const float gdot = std::sqrt(sm_max(2.0f * trE2, 0.0f));
            host_.shear_rate[i] = gdot;
            host_.pressure_visc[i].y = non_newtonian_viscosity(palette_.mats[midi], gdot);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Reference: Opt-In Particle Sources (Emitters)
// (Sinks are compacted inside cpu_spatial_sort via sentinel bucket G!)
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_sources_and_sinks(float dt) {
    const uint32_t num_emitters = params_.features.z;
    for (uint32_t e = 0; e < num_emitters; ++e) {
        const EmitterDesc& em = emitters_[e];
        if (em.mat_body_active.z == 0u || em.vel_rate.w <= 0.0f) continue;

        emitter_accum_[e] += em.vel_rate.w * dt;
        const uint32_t to_spawn = static_cast<uint32_t>(std::floor(emitter_accum_[e]));
        if (to_spawn == 0u) continue;
        emitter_accum_[e] -= static_cast<float>(to_spawn);

        for (uint32_t k = 0; k < to_spawn; ++k) {
            if (host_.active_count >= host_.max_particles) break;
            float ox, oy, oz;
            sample_emitter_disk(em, emitter_sample_seq_[e]++, ox, oy, oz);
            const uint32_t idx = add_particle(
                ox, oy, oz,
                em.vel_rate.x, em.vel_rate.y, em.vel_rate.z,
                em.mass_h_moist_acc.x, em.mass_h_moist_acc.y,
                em.mat_body_active.x, em.mat_body_active.y, em.mat_body_active.w,
                PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
            if (idx != INVALID_INDEX) {
                emitted_count_++;
                emitted_mass_kg_ += static_cast<double>(em.mass_h_moist_acc.x);
                if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
                    if (host_.num_state_channels > CHAN_TEMPERATURE && em.dir_temp.w > 0.0f) {
                        set_state_channel(idx, CHAN_TEMPERATURE, em.dir_temp.w);
                    }
                    if (host_.num_state_channels > CHAN_MOISTURE) {
                        set_state_channel(idx, CHAN_MOISTURE, em.mass_h_moist_acc.z);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Reference: Opt-In Hidden-State Diffusion (Brookshaw / Cleary-Monaghan)
// Channel 0 = Temperature [K], Channel 1 = Moisture [0,1], Channel 2+ = Solvent/Morphogens
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_state_diffusion(float dt) {
    const uint32_t N = host_.active_count;
    const uint32_t C = host_.num_state_channels;
    if (N == 0 || C == 0) return;

    const Int4 gres      = params_.grid_res;
    const float inv_cell = params_.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params_.cell_size_h.w);
    const size_t stride  = host_.max_particles;

    std::vector<float> next_state(static_cast<size_t>(C) * N, 0.0f);

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 pi   = host_.pos_h[i];
        const float  hi   = pi.w;
        const float  rhoi = host_.force_density[i].w;
        const Uint4  mbfi = host_.mat_body_flags[i];
        const uint32_t midi = mbfi.x;
        const MaterialClass& mati = palette_.mats[midi];

        const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params_.domain_min.x) * inv_cell)), 0, gres.x - 1);
        const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params_.domain_min.y) * inv_cell)), 0, gres.y - 1);
        const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params_.domain_min.z) * inv_cell)), 0, gres.z - 1);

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
                    const uint32_t start = host_.cell_offset[cell];
                    const uint32_t end   = start + host_.cell_count[cell];

                    for (uint32_t j = start; j < end; ++j) {
                        if (j == i) continue;
                        const Float4 pj = host_.pos_h[j];
                        const float rx = pi.x - pj.x;
                        const float ry = pi.y - pj.y;
                        const float rz = pi.z - pj.z;
                        const float r2 = rx * rx + ry * ry + rz * rz;
                        const float hmax = sm_max(hi, pj.w);
                        if (r2 >= hmax * hmax || r2 < 1e-16f) continue;

                        const float r    = std::sqrt(r2);
                        const float mj   = host_.vel_mass[j].w;
                        const float rhoj = host_.force_density[j].w;
                        const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                        const float eps2 = 0.01f * hmax * hmax;
                        // Brookshaw weight = 2 * (m_j / rho_j) * (r . grad W) / (r^2 + eps^2) <= 0
                        const float w_lap = 2.0f * (mj / rhoj) * (gfac * r2 / (r2 + eps2));

                        const Uint4 mbfj = host_.mat_body_flags[j];
                        const uint32_t midj = mbfj.x;
                        const MaterialClass& matj = palette_.mats[midj];

                        // Channel 0: Heat conduction (crosses interfaces via harmonic conductivity)
                        {
                            const float k_eff = harmonic_mean(mati.thermal_conductivity, matj.thermal_conductivity);
                            if (k_eff > 0.0f) {
                                const float Ti = host_.state_channels[CHAN_TEMPERATURE * stride + i];
                                const float Tj = host_.state_channels[CHAN_TEMPERATURE * stride + j];
                                dphi[CHAN_TEMPERATURE] += inv_rho_cp * k_eff * (Ti - Tj) * w_lap;
                            }
                        }

                        // Channel 1+: Moisture / Solvent / Morphogens (respects compartment barrier when non-adhering)
                        const bool same_comp = (mbfi.z == mbfj.z) || materials_can_adhere(mati, midi, matj, midj);
                        if (same_comp && C > 1u) {
                            const float D_eff = harmonic_mean(mati.moisture_diffusivity, matj.moisture_diffusivity);
                            if (D_eff > 0.0f) {
                                for (uint32_t c = 1u; c < C; ++c) {
                                    const float phii = host_.state_channels[c * stride + i];
                                    const float phij = host_.state_channels[c * stride + j];
                                    dphi[c] += D_eff * (phii - phij) * w_lap;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Ambient convective / evaporative exchange
        if (mati.ambient_exchange > 0.0f) {
            const float Ti = host_.state_channels[CHAN_TEMPERATURE * stride + i];
            dphi[CHAN_TEMPERATURE] += mati.ambient_exchange * (params_.ambient_params.x - Ti);
            if (C > CHAN_MOISTURE) {
                const float wi = host_.state_channels[CHAN_MOISTURE * stride + i];
                dphi[CHAN_MOISTURE] += mati.ambient_exchange * (params_.ambient_params.y - wi);
            }
        }

        // Fixed boundary particles can act as constant-temperature heat baths if desired (skip update if PFLAG_FIXED? No, keep fixed particles holding their prescribed T/moisture!)
        const bool is_fixed = (mbfi.w & PFLAG_FIXED) != 0;
        for (uint32_t c = 0; c < C; ++c) {
            float val = host_.state_channels[c * stride + i];
            if (!is_fixed) {
                val += dt * dphi[c];
                if (c == CHAN_TEMPERATURE) {
                    val = sm_max(val, 1.0f);
                } else {
                    val = sm_clamp(val, 0.0f, 1.0f);
                }
            }
            next_state[static_cast<size_t>(c) * N + i] = val;
        }
    }

    for (uint32_t c = 0; c < C; ++c) {
        std::copy(next_state.begin() + static_cast<size_t>(c) * N,
                  next_state.begin() + static_cast<size_t>(c + 1) * N,
                  host_.state_channels.begin() + static_cast<size_t>(c) * stride);
    }
}

void SoftMatterSolver::cpu_phase_and_reactions(float dt) {
    const uint32_t N = host_.active_count;
    const uint32_t flags = host_.feature_flags;
    const bool has_diff  = (flags & FEAT_STATE_DIFFUSION) != 0;
    const bool has_phase = (flags & FEAT_PHASE_CHANGE) != 0;
    const bool has_act   = (flags & FEAT_ACTIVE_BEHAVIOUR) != 0;
    const size_t stride  = host_.max_particles;

    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t mid = host_.mat_body_flags[i].x;
        const MaterialClass& mat = palette_.mats[mid];
        float temp_K   = has_diff ? host_.state_channels[CHAN_TEMPERATURE * stride + i] : params_.ambient_params.x;
        float moisture = (has_diff && host_.num_state_channels > CHAN_MOISTURE)
            ? host_.state_channels[CHAN_MOISTURE * stride + i] : params_.ambient_params.y;
        uint32_t pflags = host_.mat_body_flags[i].w;
        Float4 phase_lat = has_phase ? host_.phase_latent[i] : Float4{0, 0, 0, 0};
        Float4 act_react = has_act   ? host_.active_react[i] : Float4{0, 0, 1, 0};
        Float4 opt_brdf  = has_act   ? host_.optical_brdf[i] : Float4{mat.albedo_r, mat.albedo_g, mat.albedo_b, mat.roughness};
        float mu_eff     = host_.pressure_visc[i].y;

        update_phase_and_reactions_particle(dt, flags, mat, temp_K, moisture, pflags,
                                            phase_lat, act_react, opt_brdf, mu_eff);

        if (has_diff && !(pflags & PFLAG_FIXED)) {
            host_.state_channels[CHAN_TEMPERATURE * stride + i] = temp_K;
            if (host_.num_state_channels > CHAN_MOISTURE) {
                host_.state_channels[CHAN_MOISTURE * stride + i] = moisture;
            }
        }
        host_.mat_body_flags[i].w = pflags;
        host_.pressure_visc[i].y  = mu_eff;
        if (has_phase) host_.phase_latent[i] = phase_lat;
        if (has_act) {
            host_.active_react[i] = act_react;
            host_.optical_brdf[i] = opt_brdf;
        }
    }
}

void SoftMatterSolver::cpu_apply_cutting() {
    if (!(host_.feature_flags & FEAT_FIBROUS_SOLIDS) || blade_.p0.w <= 0.5f) return;
    const uint32_t N = host_.active_count;
    const uint32_t K = host_.max_bonds_per_particle;
    const float r2_cut = blade_.p1.w * blade_.p1.w;

    float rx_f = 0.0f, ry_f = 0.0f, rz_f = 0.0f;
    uint32_t cut_slots = 0;

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 pi = host_.pos_h[i];
        const size_t base = static_cast<size_t>(i) * K;
        bool particle_cut = false;
        for (uint32_t b = 0; b < K; ++b) {
            const uint32_t j = host_.bond_partner[base + b];
            if (j == INVALID_INDEX || j >= N) continue;
            uint32_t tf = host_.bond_type_flags[base + b];
            if (!(tf & BFLAG_INTACT)) continue;

            const Float4 pj = host_.pos_h[j];
            const float d2_cur = segment_segment_dist2(
                pi.x, pi.y, pi.z, pj.x, pj.y, pj.z,
                blade_.p0.x, blade_.p0.y, blade_.p0.z,
                blade_.p1.x, blade_.p1.y, blade_.p1.z);
            float d2_min = d2_cur;
            // Also check mid-sweep position so fast blades never tunnel through bonds
            const float mx0 = 0.5f * (blade_.p0.x + blade_.prev_p0.x);
            const float my0 = 0.5f * (blade_.p0.y + blade_.prev_p0.y);
            const float mz0 = 0.5f * (blade_.p0.z + blade_.prev_p0.z);
            const float mx1 = 0.5f * (blade_.p1.x + blade_.prev_p1.x);
            const float my1 = 0.5f * (blade_.p1.y + blade_.prev_p1.y);
            const float mz1 = 0.5f * (blade_.p1.z + blade_.prev_p1.z);
            const float d2_mid = segment_segment_dist2(
                pi.x, pi.y, pi.z, pj.x, pj.y, pj.z,
                mx0, my0, mz0, mx1, my1, mz1);
            if (d2_mid < d2_min) d2_min = d2_mid;

            if (d2_min <= r2_cut) {
                // Estimate reaction resistance proportional to bond stiffness * L0
                const float f_res = 0.5f * host_.bond_stiffness[base + b] * host_.bond_restlen[base + b] * 0.05f;
                const float bvx = blade_.p0.x - blade_.prev_p0.x;
                const float bvy = blade_.p0.y - blade_.prev_p0.y;
                const float bvz = blade_.p0.z - blade_.prev_p0.z;
                const float bvlen = std::sqrt(bvx * bvx + bvy * bvy + bvz * bvz);
                if (bvlen > 1e-9f) {
                    rx_f -= f_res * (bvx / bvlen);
                    ry_f -= f_res * (bvy / bvlen);
                    rz_f -= f_res * (bvz / bvlen);
                } else {
                    ry_f += f_res;
                }
                host_.bond_type_flags[base + b] = (tf & ~BFLAG_INTACT) | BFLAG_CUT | BFLAG_BROKEN;
                particle_cut = true;
                cut_slots++;
            }
        }
        if (particle_cut) {
            host_.mat_body_flags[i].w |= PFLAG_CUT_SURFACE;
        }
    }

    blade_.reaction_force.x = rx_f;
    blade_.reaction_force.y = ry_f;
    blade_.reaction_force.z = rz_f;
    blade_.reaction_force.w += 0.5f * static_cast<float>(cut_slots);
}

// ---------------------------------------------------------------------------
// CPU Reference: Gather-Only Forces (SPH + Surface Tension + Contact Friction + Bonds + Walls)
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_compute_forces(float dt) {
    const uint32_t N = host_.active_count;
    const Int4 gres  = params_.grid_res;
    const float inv_cell = params_.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params_.cell_size_h.w);
    const bool do_fluid   = (host_.feature_flags & FEAT_FLUID_SPH) != 0;
    const bool do_st      = (host_.feature_flags & FEAT_SURFACE_TENSION) != 0;
    const bool do_contact = (host_.feature_flags & FEAT_CONTACT_FRICTION) != 0;
    const bool do_bonds   = (host_.feature_flags & FEAT_FIBROUS_SOLIDS) != 0;
    const bool do_ellip   = (host_.feature_flags & FEAT_ELLIPSOIDAL) != 0;
    const bool do_surfels = (host_.feature_flags & FEAT_SURFEL_COUPLING) != 0 && !host_.surfels.empty();
    const float safe_dt   = sm_max(dt, 1e-7f);

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 pi   = host_.pos_h[i];
        const Float4 vi_m = host_.vel_mass[i];
        const float  hi   = pi.w;
        const float  mi   = vi_m.w;
        const float  rhoi = host_.force_density[i].w;
        const float  Pi   = host_.pressure_visc[i].x;
        const float  mui  = host_.pressure_visc[i].y;
        const Uint4  mbfi = host_.mat_body_flags[i];
        const uint32_t midi = mbfi.x;
        const MaterialClass& mati = palette_.mats[midi];
        const bool is_fluid_i = (mbfi.w & PFLAG_FLUID_PHASE) != 0;
        const bool non_adh_flag_i = (mbfi.w & (PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0;

        // Gravity force (N), with upward buoyancy for gas/vapour phase particles!
        const float grav_sign = (mbfi.w & PFLAG_GAS_PHASE) ? -0.8f : 1.0f;
        float fx = grav_sign * mi * params_.gravity_dt.x;
        float fy = grav_sign * mi * params_.gravity_dt.y;
        float fz = grav_sign * mi * params_.gravity_dt.z;

        // 1. Neighbor Loop: SPH Fluid + Akinci Surface Tension + Non-Adhering Contact & Friction + Surfels
        if (do_fluid || do_contact || do_st || do_surfels) {
            const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params_.domain_min.x) * inv_cell)), 0, gres.x - 1);
            const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params_.domain_min.y) * inv_cell)), 0, gres.y - 1);
            const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params_.domain_min.z) * inv_cell)), 0, gres.z - 1);

            const float pi_term = Pi / (rhoi * rhoi);
            const Float4 sni = do_st ? host_.surface_normal[i] : Float4{0, 0, 0, 0};
            float Ti[6] = {1, 0, 0, 1, 0, 1};
            if (do_ellip) {
                ellipsoid_pressure_tensor(host_.orientation_quat[i], host_.semi_axes[i], rhoi, mati.rest_density, Ti);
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
                        const uint32_t start = host_.cell_offset[cell];
                        const uint32_t end   = start + host_.cell_count[cell];

                        for (uint32_t j = start; j < end; ++j) {
                            if (j == i) continue;
                            const Float4 pj = host_.pos_h[j];
                            const float rx = pi.x - pj.x;
                            const float ry = pi.y - pj.y;
                            const float rz = pi.z - pj.z;
                            const float r2 = rx * rx + ry * ry + rz * rz;
                            const float hmax = sm_max(hi, pj.w);
                            if (r2 >= hmax * hmax || r2 < 1e-16f) continue;

                            const float r    = std::sqrt(r2);
                            const Float4 vj_m = host_.vel_mass[j];
                            const float mj   = vj_m.w;
                            const Uint4 mbfj = host_.mat_body_flags[j];
                            const uint32_t midj = mbfj.x;
                            const MaterialClass& matj = palette_.mats[midj];
                            const bool is_fluid_j = (mbfj.w & PFLAG_FLUID_PHASE) != 0;
                            const bool non_adh_flag_j = (mbfj.w & (PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0;

                            // Non-adhering solid-solid or solid-boundary contact & Coulomb friction
                            const bool diff_body = (mbfi.y != mbfj.y);
                            const bool both_exposed = non_adh_flag_i && non_adh_flag_j;
                            bool non_adhering_pair = diff_body || !materials_can_adhere(mati, midi, matj, midj);
                            if (!non_adhering_pair && both_exposed) {
                                // Same-body crack/cut faces interact as non-adhering ONLY if not still bonded!
                                bool still_bonded = false;
                                if (do_bonds) {
                                    const uint32_t K = host_.max_bonds_per_particle;
                                    const size_t base = static_cast<size_t>(i) * K;
                                    for (uint32_t b = 0; b < K; ++b) {
                                        if (host_.bond_partner[base + b] == j &&
                                            (host_.bond_type_flags[base + b] & BFLAG_INTACT)) {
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

                                    // Coulomb stiction-to-sliding friction
                                    if (fn > 0.0f) {
                                        const float vtx = rvx - vn * nx_c;
                                        const float vty = rvy - vn * ny_c;
                                        const float vtz = rvz - vn * nz_c;
                                        const float vt  = std::sqrt(vtx * vtx + vty * vty + vtz * vtz);
                                        if (vt > 1e-12f) {
                                            const float mu_s = std::sqrt(sm_max(mati.friction_static * matj.friction_static, 0.0f));
                                            const float mu_d = std::sqrt(sm_max(mati.friction_dynamic * matj.friction_dynamic, 0.0f));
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
                                continue; // Zero spurious SPH sticking across non-adhering solid interfaces!
                            }

                            // SPH fluid / continuum pressure + viscosity
                            if (do_fluid) {
                                const float rhoj = host_.force_density[j].w;
                                const float Pj   = host_.pressure_visc[j].x;
                                const float muj  = host_.pressure_visc[j].y;

                                const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                                const float pj_term = Pj / (rhoj * rhoj);
                                if (do_ellip) {
                                    float Tj[6] = {1, 0, 0, 1, 0, 1};
                                    if (host_.semi_axes[j].w < 0.99f) {
                                        ellipsoid_pressure_tensor(host_.orientation_quat[j], host_.semi_axes[j], rhoj, matj.rest_density, Tj);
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

                                // Short-range incompressible anti-clumping core repulsion (prevents r -> 0 pairing
                                // collapse on free surfaces where P=0; CFL-safe & identically 0 for r >= 0.30*h)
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
                                    const float cs_avg  = 0.5f * (host_.pressure_visc[i].w + host_.pressure_visc[j].w);
                                    const float k_core  = 0.85f * m_avg * cs_avg * cs_avg / h_avg;
                                    const float vn = (vi_m.x - vj_m.x) * nx_c + (vi_m.y - vj_m.y) * ny_c + (vi_m.z - vj_m.z) * nz_c;
                                    const float c_core  = 0.20f * std::sqrt(sm_max(k_core * m_avg / d_core, 0.0f));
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

                                // Akinci et al. (2013) Surface Tension & Wetting
                                if (do_st && is_fluid_i) {
                                    if (is_fluid_j && midj == midi && mati.surface_tension > 0.0f) {
                                        const float gamma_st = mati.surface_tension;
                                        const float Kij = (2.0f * mati.rest_density) / sm_max(rhoi + rhoj, 1e-3f);
                                        const float C_val = akinci_cohesion_C(r, hmax);
                                        const float coh_coeff = -Kij * gamma_st * mi * mj * C_val / r;
                                        const Float4 snj = host_.surface_normal[j];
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
                            const uint32_t s_start = host_.surfel_cell_offset[cell];
                            const uint32_t s_end   = s_start + host_.surfel_cell_count[cell];
                            for (uint32_t s = s_start; s < s_end; ++s) {
                                const SurfelDesc& sd = host_.surfels[s];
                                const uint32_t smid = (sd.meta.y < palette_.count) ? sd.meta.y : 0u;
                                float sd2 = 1e18f;
                                if (evaluate_surfel_contact(pi, vi_m, hi, mati, sd, palette_.mats[smid],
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
            if (do_surfels) {
                host_.surfel_binding[i] = Uint4{best_surfel, best_sobj, (best_surfel != INVALID_INDEX ? 1u : 0u), 0u};
            }
        }

        // 2. Symmetric Gather-Only Anisotropic Fibrous, Hyper-Elastic, Plastic, Fracture & Muscle Bonds
        if (do_bonds) {
            const uint32_t K = host_.max_bonds_per_particle;
            const size_t base = static_cast<size_t>(i) * K;
            const bool has_deform = (host_.feature_flags & FEAT_PERMANENT_DEFORM) != 0;
            const bool has_phase  = (host_.feature_flags & FEAT_PHASE_CHANGE) != 0;
            const bool has_act    = (host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR) != 0;
            const float melt_i = has_phase ? host_.phase_latent[i].z : 0.0f;
            const float act_i  = has_act   ? host_.active_react[i].x : 0.0f;
            const float cook_i = has_act   ? host_.active_react[i].y : 0.0f;
            const float char_i = has_act   ? (1.0f - host_.active_react[i].z) : 0.0f;
            bool any_fractured = false;

            for (uint32_t b = 0; b < K; ++b) {
                const uint32_t j = host_.bond_partner[base + b];
                if (j == INVALID_INDEX || j >= N) continue;
                uint32_t tf = host_.bond_type_flags[base + b];
                if (!(tf & BFLAG_INTACT)) continue;

                float L0 = host_.bond_restlen[base + b];
                if (L0 <= 1e-12f) continue;

                const Float4 pj = host_.pos_h[j];
                const float dx = pj.x - pi.x;
                const float dy = pj.y - pi.y;
                const float dz = pj.z - pi.z;
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (dist < 1e-12f) continue;

                const float inv_d = 1.0f / dist;
                const float nx = dx * inv_d;
                const float ny = dy * inv_d;
                const float nz = dz * inv_d;

                const Float4 vj = host_.vel_mass[j];
                const float rel_v_axial = (vj.x - vi_m.x) * nx + (vj.y - vi_m.y) * ny + (vj.z - vi_m.z) * nz;

                const MaterialClass& matj = palette_.mats[host_.mat_body_flags[j].x];
                const float melt_avg = has_phase ? 0.5f * (melt_i + host_.phase_latent[j].z) : 0.0f;
                const float act_avg  = has_act   ? 0.5f * (act_i  + host_.active_react[j].x) : 0.0f;
                const float cook_avg = has_act   ? 0.5f * (cook_i + host_.active_react[j].y) : 0.0f;
                const float char_avg = has_act   ? 0.5f * (char_i + (1.0f - host_.active_react[j].z)) : 0.0f;

                float dmg = has_deform ? host_.bond_damage[base + b] : 0.0f;
                float pl  = has_deform ? host_.bond_plastic_strain[base + b] : 0.0f;
                bool frac_now = false;

                const float f_mag = evaluate_bond_force_and_state(
                    tf, L0, dmg, pl, frac_now,
                    dist, host_.bond_stiffness[base + b], host_.bond_damping[base + b],
                    host_.bond_limit[base + b], rel_v_axial, safe_dt,
                    mati, matj, melt_avg, act_avg, cook_avg, char_avg, has_deform);

                host_.bond_type_flags[base + b] = tf;
                host_.bond_restlen[base + b]    = L0;
                if (has_deform) {
                    host_.bond_damage[base + b]         = dmg;
                    host_.bond_plastic_strain[base + b] = pl;
                }
                if (frac_now) any_fractured = true;

                fx += f_mag * nx;
                fy += f_mag * ny;
                fz += f_mag * nz;
            }
            if (any_fractured) {
                host_.mat_body_flags[i].w |= PFLAG_FRACTURED_SURFACE;
            }
        }

        // 3. Domain Boundary Penalty Walls + Exact Moreau-Style Wall Coulomb Stiction/Sliding & Floor Wetting
        const float kw      = params_.boundary_params.x;
        const float dw      = params_.boundary_params.y;
        const float wall_mu = params_.boundary_params.z;
        const float margin  = 0.5f * hi;

        auto apply_wall_friction = [&](float fn, float& ft1, float& ft2, float v1, float v2) {
            if (fn <= 0.0f || wall_mu <= 0.0f) return;
            // Tangential force needed to arrest motion completely in one step
            const float req1 = -ft1 - (mi / safe_dt) * v1;
            const float req2 = -ft2 - (mi / safe_dt) * v2;
            const float req_mag = std::sqrt(req1 * req1 + req2 * req2);
            const float vt = std::sqrt(v1 * v1 + v2 * v2);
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

        // Unconditionally stable wall normal force (caps damping at 0.5*m/dt so small particles never blow up!)
        auto wall_normal_force = [&](float pen, float v_into_wall) -> float {
            const float f_el = kw * pen;
            const float dw_eff = sm_min(dw, 0.5f * mi / safe_dt);
            return sm_max(0.0f, f_el + dw_eff * v_into_wall);
        };

        // X walls
        if (pi.x < params_.domain_min.x + margin) {
            const float fn = wall_normal_force((params_.domain_min.x + margin) - pi.x, -vi_m.x);
            fx += fn;
            apply_wall_friction(fn, fy, fz, vi_m.y, vi_m.z);
        } else if (pi.x > params_.domain_max.x - margin) {
            const float fn = wall_normal_force(pi.x - (params_.domain_max.x - margin), vi_m.x);
            fx -= fn;
            apply_wall_friction(fn, fy, fz, vi_m.y, vi_m.z);
        }

        // Y walls (plus optional floor wetting adhesion when FEAT_SURFACE_TENSION & wall_adhesion > 0)
        if (pi.y < params_.domain_min.y + margin) {
            const float fn = wall_normal_force((params_.domain_min.y + margin) - pi.y, -vi_m.y);
            fy += fn;
            apply_wall_friction(fn, fx, fz, vi_m.x, vi_m.z);
        } else if (pi.y > params_.domain_max.y - margin) {
            const float fn = wall_normal_force(pi.y - (params_.domain_max.y - margin), vi_m.y);
            fy -= fn;
            apply_wall_friction(fn, fx, fz, vi_m.x, vi_m.z);
        }
        if (do_st && is_fluid_i && mati.wall_adhesion > 0.0f) {
            const float dist_floor = pi.y - params_.domain_min.y;
            if (dist_floor > 0.5f * hi && dist_floor < hi) {
                const float A_val = akinci_adhesion_A(dist_floor, hi);
                fy -= mati.wall_adhesion * mi * mi * A_val;
            }
        }

        // Z walls
        if (pi.z < params_.domain_min.z + margin) {
            const float fn = wall_normal_force((params_.domain_min.z + margin) - pi.z, -vi_m.z);
            fz += fn;
            apply_wall_friction(fn, fx, fy, vi_m.x, vi_m.y);
        } else if (pi.z > params_.domain_max.z - margin) {
            const float fn = wall_normal_force(pi.z - (params_.domain_max.z - margin), vi_m.z);
            fz -= fn;
            apply_wall_friction(fn, fx, fy, vi_m.x, vi_m.y);
        }

        host_.force_density[i].x = fx;
        host_.force_density[i].y = fy;
        host_.force_density[i].z = fz;
    }
}

// ---------------------------------------------------------------------------
// CPU Reference: Symplectic Leapfrog Integration
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_integrate(float dt) {
    const uint32_t N = host_.active_count;
    const float a_lim = params_.limits_time.x;
    const float v_lim = params_.limits_time.y;

    for (uint32_t i = 0; i < N; ++i) {
        if (host_.mat_body_flags[i].w & PFLAG_FIXED) continue;

        const float m = host_.vel_mass[i].w;
        if (m <= 0.0f) continue;
        const float inv_m = 1.0f / m;

        float ax = host_.force_density[i].x * inv_m;
        float ay = host_.force_density[i].y * inv_m;
        float az = host_.force_density[i].z * inv_m;

        // Optional diagnostic clamp ONLY if explicitly requested (> 0)
        if (a_lim > 0.0f) {
            const float a2 = ax * ax + ay * ay + az * az;
            if (a2 > a_lim * a_lim) {
                const float s = a_lim / std::sqrt(a2);
                ax *= s; ay *= s; az *= s;
            }
        }

        // Symplectic Euler / leapfrog half-step velocity
        float vx = host_.vel_mass[i].x + ax * dt;
        float vy = host_.vel_mass[i].y + ay * dt;
        float vz = host_.vel_mass[i].z + az * dt;

        if (v_lim > 0.0f) {
            const float v2 = vx * vx + vy * vy + vz * vz;
            if (v2 > v_lim * v_lim) {
                const float s = v_lim / std::sqrt(v2);
                vx *= s; vy *= s; vz *= s;
            }
        }

        host_.vel_eval[i].x = 0.5f * (host_.vel_mass[i].x + vx);
        host_.vel_eval[i].y = 0.5f * (host_.vel_mass[i].y + vy);
        host_.vel_eval[i].z = 0.5f * (host_.vel_mass[i].z + vz);

        host_.vel_mass[i].x = vx;
        host_.vel_mass[i].y = vy;
        host_.vel_mass[i].z = vz;

        host_.pos_h[i].x += vx * dt;
        host_.pos_h[i].y += vy * dt;
        host_.pos_h[i].z += vz * dt;
    }
}

// ---------------------------------------------------------------------------
// Adaptive CFL Timestep Estimator
// dt <= cfl * min(h / (c_s + v_max), sqrt(h / a_max), rho * h^2 / mu_max,
//                 sqrt(m / k_max), h^2 / (2 * D_max))
// ---------------------------------------------------------------------------
float SoftMatterSolver::compute_cfl_dt() const {
    const uint32_t N = host_.active_count;
    if (N == 0) return 1e-4f;

    float min_h     = params_.cell_size_h.z;
    float max_cs    = 1.0f;
    float max_v     = 0.0f;
    float max_a     = 1e-3f;
    float max_nu    = 1e-9f; // kinematic viscosity mu / rho
    float max_D     = 1e-12f;
    float min_m_k   = 1e9f;  // min(m / k_max)

    for (uint32_t i = 0; i < N; ++i) {
        const float hi = host_.pos_h[i].w;
        if (hi > 0.0f && hi < min_h) min_h = hi;

        const Float4 vm = host_.vel_mass[i];
        const float v = std::sqrt(vm.x * vm.x + vm.y * vm.y + vm.z * vm.z);
        if (v > max_v) max_v = v;

        const Float4 fd = host_.force_density[i];
        if (vm.w > 0.0f) {
            const float a = std::sqrt(fd.x * fd.x + fd.y * fd.y + fd.z * fd.z) / vm.w;
            if (a > max_a) max_a = a;
        }

        const float cs = host_.pressure_visc[i].w;
        if (cs > max_cs) max_cs = cs;

        const float nu = host_.pressure_visc[i].y / sm_max(fd.w, 1e-3f);
        if (nu > max_nu) max_nu = nu;

        const uint32_t mid = host_.mat_body_flags[i].x;
        if ((host_.feature_flags & FEAT_STATE_DIFFUSION) && mid < palette_.count) {
            const MaterialClass& mat = palette_.mats[mid];
            const float alpha = mat.thermal_conductivity / sm_max(mat.rest_density * mat.specific_heat, 1e-3f);
            max_D = sm_max(max_D, sm_max(alpha, mat.moisture_diffusivity));
        }

        if (host_.feature_flags & FEAT_FIBROUS_SOLIDS) {
            const uint32_t K = host_.max_bonds_per_particle;
            const size_t base = static_cast<size_t>(i) * K;
            for (uint32_t b = 0; b < K; ++b) {
                if (host_.bond_partner[base + b] != INVALID_INDEX &&
                    (host_.bond_type_flags[base + b] & BFLAG_INTACT)) {
                    const float k = host_.bond_stiffness[base + b];
                    if (k > 1e-9f && vm.w > 0.0f) {
                        min_m_k = sm_min(min_m_k, vm.w / k);
                    }
                }
            }
        }
    }

    const float cfl     = sm_clamp(params_.ambient_params.z, 0.05f, 0.5f);
    const float dt_ac   = cfl * min_h / (max_cs + max_v);
    const float dt_acc  = cfl * std::sqrt(min_h / max_a);
    const float dt_visc = 0.125f * (min_h * min_h) / max_nu;
    const float dt_el   = (min_m_k < 1e8f) ? (cfl * std::sqrt(min_m_k)) : 1e3f;
    const float dt_diff = (host_.feature_flags & FEAT_STATE_DIFFUSION)
        ? (0.2f * min_h * min_h / max_D) : 1e3f;

    return sm_min(sm_min(dt_ac, dt_acc), sm_min(dt_visc, sm_min(dt_el, dt_diff)));
}

// ---------------------------------------------------------------------------
// Aggregate Diagnostics & Energy Accounting
// ---------------------------------------------------------------------------
SoftMatterStats SoftMatterSolver::compute_stats() const {
    SoftMatterStats s{};
    const uint32_t N = host_.active_count;
    s.active_particles  = N;
    s.reserve_particles = host_.max_particles - N;
    s.cfl_dt            = compute_cfl_dt();
    s.emitted_mass_kg   = emitted_mass_kg_;
    s.sunk_mass_kg      = sunk_mass_kg_;
    s.emitted_count     = emitted_count_;
    s.sunk_count        = sunk_count_;

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 p  = host_.pos_h[i];
        const Float4 vm = host_.vel_mass[i];
        const Float4 fd = host_.force_density[i];
        const float m   = vm.w;
        s.total_mass_kg += m;

        const float v2 = vm.x * vm.x + vm.y * vm.y + vm.z * vm.z;
        const float v  = std::sqrt(v2);
        if (v > s.max_speed) s.max_speed = v;

        if (m > 0.0f) {
            const float a = std::sqrt(fd.x * fd.x + fd.y * fd.y + fd.z * fd.z) / m;
            if (a > s.max_accel) s.max_accel = a;
        }

        s.kinetic_energy_J += 0.5f * m * v2;
        s.potential_energy_J += -m * (params_.gravity_dt.x * p.x +
                                      params_.gravity_dt.y * p.y +
                                      params_.gravity_dt.z * p.z);

        if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
            const uint32_t mid = host_.mat_body_flags[i].x;
            const float cp = palette_.mats[mid].specific_heat;
            const float T  = host_.state_channels[CHAN_TEMPERATURE * host_.max_particles + i];
            s.thermal_energy_J += m * cp * T;
        }

        if (host_.feature_flags & FEAT_FIBROUS_SOLIDS) {
            const uint32_t K = host_.max_bonds_per_particle;
            const size_t base = static_cast<size_t>(i) * K;
            for (uint32_t b = 0; b < K; ++b) {
                if (host_.bond_partner[base + b] != INVALID_INDEX) {
                    if (host_.bond_type_flags[base + b] & BFLAG_INTACT) {
                        s.intact_bonds++;
                    } else {
                        s.broken_bonds++;
                    }
                }
            }
        }
    }
    // Symmetric storage counts each bond twice
    s.intact_bonds /= 2;
    s.broken_bonds /= 2;
    return s;
}

// ---------------------------------------------------------------------------
// Exact GPU VRAM Accounting (Including All Double-Buffered Ping-Pong Arrays)
// ---------------------------------------------------------------------------
size_t SoftMatterSolver::bytes_per_particle_gpu(uint32_t feature_flags,
                                                uint32_t max_bonds_per_particle,
                                                uint32_t num_state_channels) {
    uint32_t flags = feature_flags;
    if (flags & FEAT_PHASE_CHANGE)     flags |= FEAT_STATE_DIFFUSION;
    if (flags & FEAT_PERMANENT_DEFORM) flags |= FEAT_FIBROUS_SOLIDS;

    // Core double-buffered particle SoA:
    // 6x Float4/Uint4 ping-pong (6 * 2 * 16 = 192 B)
    // + particle_id ping-pong (2 * 4 = 8 B)
    // + grid_cell, grid_local_idx, old_to_new (3 * 4 = 12 B)
    size_t bpp = 212;

    if (flags & FEAT_NON_NEWTONIAN)   bpp += 2 * sizeof(float);   // 8 B
    if (flags & FEAT_SURFACE_TENSION) bpp += 2 * sizeof(Float4);  // 32 B
    if (flags & FEAT_STATE_DIFFUSION) {
        const uint32_t C = std::min(std::max(num_state_channels, 2u), MAX_STATE_CHANNELS);
        bpp += 2 * static_cast<size_t>(C) * sizeof(float);        // 8*C B (16 B for C=2)
    }
    if (flags & FEAT_PHASE_CHANGE)    bpp += 2 * sizeof(Float4);  // 32 B
    if (flags & FEAT_ACTIVE_BEHAVIOUR)bpp += 4 * sizeof(Float4);  // 64 B (active_react + optical_brdf)
    if (flags & FEAT_ELLIPSOIDAL)     bpp += 4 * sizeof(Float4);  // 64 B (orientation_quat + semi_axes ping-pong)
    if (flags & FEAT_SURFEL_COUPLING) bpp += 2 * sizeof(Uint4);   // 32 B (surfel_binding ping-pong)
    if (flags & FEAT_MULTI_RES)       bpp += 5 * sizeof(uint32_t);// 20 B (res_level ping-pong + merge/split scratch)
    if (flags & FEAT_FIBROUS_SOLIDS) {
        // 6 arrays (partner, restlen, stiffness, limit, damping, type_flags) * 4 B * 2 (ping-pong) = 48 B/slot
        bpp += static_cast<size_t>(max_bonds_per_particle) * 48;
        if (flags & FEAT_PERMANENT_DEFORM) {
            // 2 arrays (damage, plastic) * 4 B * 2 (ping-pong) = 16 B/slot
            bpp += static_cast<size_t>(max_bonds_per_particle) * 16;
        }
    }
    return bpp;
}

size_t SoftMatterSolver::estimate_device_bytes(uint32_t max_particles,
                                               uint32_t total_cells,
                                               uint32_t feature_flags,
                                               uint32_t max_bonds_per_particle,
                                               uint32_t num_state_channels) {
    const size_t bpp = bytes_per_particle_gpu(feature_flags, max_bonds_per_particle, num_state_channels);
    const size_t particle_bytes = static_cast<size_t>(max_particles) * bpp;
    // cell_count + cell_offset (size G+1) + ~4 B/cell Thrust exclusive_scan temporary workspace
    const size_t grid_bytes = (static_cast<size_t>(total_cells) + 1) * (2 * sizeof(uint32_t) + sizeof(uint32_t));
    const size_t const_bytes = MAX_MATERIALS * sizeof(MaterialClass) + MAX_SINKS * sizeof(SinkDesc) + 64;
    return particle_bytes + grid_bytes + const_bytes;
}

// ---------------------------------------------------------------------------
// Zero-Dependency ASCII VTK XML PolyData (.vtp) Exporter (Particles + Bonds)
// ---------------------------------------------------------------------------
bool SoftMatterSolver::export_vtp(const std::string& path) const {
    std::ofstream out(path);
    if (!out.is_open()) return false;

    const uint32_t N = host_.active_count;
    const bool has_bonds  = (host_.feature_flags & FEAT_FIBROUS_SOLIDS) != 0;
    const bool has_deform = (host_.feature_flags & FEAT_PERMANENT_DEFORM) != 0;

    // Collect undirected intact bonds (i < j) for <Lines> rendering in ParaView
    struct BondLine {
        uint32_t i, j;
        uint32_t btype;
        float    strain;
        float    damage;
    };
    std::vector<BondLine> lines;
    if (has_bonds) {
        const uint32_t K = host_.max_bonds_per_particle;
        lines.reserve(static_cast<size_t>(N) * 4);
        for (uint32_t i = 0; i < N; ++i) {
            const Float4 pi = host_.pos_h[i];
            const size_t base = static_cast<size_t>(i) * K;
            for (uint32_t b = 0; b < K; ++b) {
                const uint32_t j = host_.bond_partner[base + b];
                if (j == INVALID_INDEX || j >= N || j <= i) continue;
                const uint32_t tf = host_.bond_type_flags[base + b];
                if (!(tf & BFLAG_INTACT)) continue;
                const float L0 = host_.bond_restlen[base + b];
                const Float4 pj = host_.pos_h[j];
                const float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float strain = (L0 > 1e-12f) ? ((dist - L0) / L0) : 0.0f;
                const float dmg = has_deform ? host_.bond_damage[base + b] : 0.0f;
                lines.push_back(BondLine{i, j, get_bond_type(tf), strain, dmg});
            }
        }
    }

    const uint32_t M = static_cast<uint32_t>(lines.size());
    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    out << "  <PolyData>\n";
    out << "    <Piece NumberOfPoints=\"" << N << "\" NumberOfVerts=\"" << N
        << "\" NumberOfLines=\"" << M << "\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    out << std::setprecision(7);
    for (uint32_t i = 0; i < N; ++i) {
        out << host_.pos_h[i].x << " " << host_.pos_h[i].y << " " << host_.pos_h[i].z << "\n";
    }
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Verts>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << i << " ";
    out << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << (i + 1) << " ";
    out << "\n        </DataArray>\n";
    out << "      </Verts>\n";

    if (M > 0) {
        out << "      <Lines>\n";
        out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
        for (const auto& ln : lines) out << ln.i << " " << ln.j << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
        for (uint32_t k = 0; k < M; ++k) out << 2 * (k + 1) << " ";
        out << "\n        </DataArray>\n";
        out << "      </Lines>\n";
    }

    out << "      <PointData>\n";
    out << "        <DataArray type=\"Float32\" Name=\"Velocity\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) {
        out << host_.vel_mass[i].x << " " << host_.vel_mass[i].y << " " << host_.vel_mass[i].z << "\n";
    }
    out << "        </DataArray>\n";

    out << "        <DataArray type=\"Float32\" Name=\"Speed\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) {
        const Float4 v = host_.vel_mass[i];
        out << std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z) << " ";
    }
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"Float32\" Name=\"Density\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.force_density[i].w << " ";
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"Float32\" Name=\"Pressure\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.pressure_visc[i].x << " ";
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"Float32\" Name=\"Viscosity\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.pressure_visc[i].y << " ";
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"UInt32\" Name=\"MaterialID\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.mat_body_flags[i].x << " ";
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"UInt32\" Name=\"BodyID\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.mat_body_flags[i].y << " ";
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"UInt32\" Name=\"ParticleFlags\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.mat_body_flags[i].w << " ";
    out << "\n        </DataArray>\n";

    out << "        <DataArray type=\"UInt32\" Name=\"ParticleID\" format=\"ascii\">\n";
    for (uint32_t i = 0; i < N; ++i) out << host_.particle_id[i] << " ";
    out << "\n        </DataArray>\n";

    if (host_.feature_flags & FEAT_NON_NEWTONIAN) {
        out << "        <DataArray type=\"Float32\" Name=\"ShearRate\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.shear_rate[i] << " ";
        out << "\n        </DataArray>\n";
    }
    if (host_.feature_flags & FEAT_SURFACE_TENSION) {
        out << "        <DataArray type=\"Float32\" Name=\"SurfaceNormal\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) {
            out << host_.surface_normal[i].x << " " << host_.surface_normal[i].y << " " << host_.surface_normal[i].z << "\n";
        }
        out << "        </DataArray>\n";
    }
    if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
        out << "        <DataArray type=\"Float32\" Name=\"Temperature_K\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) {
            out << host_.state_channels[CHAN_TEMPERATURE * host_.max_particles + i] << " ";
        }
        out << "\n        </DataArray>\n";
        if (host_.num_state_channels > CHAN_MOISTURE) {
            out << "        <DataArray type=\"Float32\" Name=\"Moisture\" format=\"ascii\">\n";
            for (uint32_t i = 0; i < N; ++i) {
                out << host_.state_channels[CHAN_MOISTURE * host_.max_particles + i] << " ";
            }
            out << "\n        </DataArray>\n";
        }
    }
    if (host_.feature_flags & FEAT_PHASE_CHANGE) {
        out << "        <DataArray type=\"Float32\" Name=\"PhaseState\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.phase_latent[i].x << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"MeltProgress\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.phase_latent[i].z << " ";
        out << "\n        </DataArray>\n";
    }
    if (host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR) {
        out << "        <DataArray type=\"Float32\" Name=\"Activation\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.active_react[i].x << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"ReactionProgress\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.active_react[i].y << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"FuelRemaining\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.active_react[i].z << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"AlbedoRGB\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) {
            const Float4 c = host_.optical_brdf[i];
            const int r = static_cast<int>(sm_clamp(c.x * 255.0f, 0.0f, 255.0f));
            const int g = static_cast<int>(sm_clamp(c.y * 255.0f, 0.0f, 255.0f));
            const int b = static_cast<int>(sm_clamp(c.z * 255.0f, 0.0f, 255.0f));
            out << r << " " << g << " " << b << "\n";
        }
        out << "        </DataArray>\n";
    }
    if (host_.feature_flags & FEAT_ELLIPSOIDAL) {
        out << "        <DataArray type=\"Float32\" Name=\"OrientationQuat\" NumberOfComponents=\"4\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) {
            const Float4 q = host_.orientation_quat[i];
            out << q.x << " " << q.y << " " << q.z << " " << q.w << "\n";
        }
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"SemiAxes\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) {
            const Float4 a = host_.semi_axes[i];
            out << a.x << " " << a.y << " " << a.z << "\n";
        }
        out << "        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"FlatnessRatio\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.semi_axes[i].w << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"EllipsoidNormal\" NumberOfComponents=\"3\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) {
            float e1[3], e2[3], e3[3];
            quat_to_mat3(host_.orientation_quat[i], e1, e2, e3);
            out << e3[0] << " " << e3[1] << " " << e3[2] << "\n";
        }
        out << "        </DataArray>\n";
    }
    if (host_.feature_flags & FEAT_SURFEL_COUPLING) {
        out << "        <DataArray type=\"UInt32\" Name=\"SurfelContact\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.surfel_binding[i].z << " ";
        out << "\n        </DataArray>\n";
    }
    if (host_.feature_flags & FEAT_MULTI_RES) {
        out << "        <DataArray type=\"Float32\" Name=\"SmoothingRadius_h\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.pos_h[i].w << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"Float32\" Name=\"ParticleMass\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << host_.vel_mass[i].w << " ";
        out << "\n        </DataArray>\n";
        out << "        <DataArray type=\"UInt32\" Name=\"ResLevel\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << res_get_level(host_.resolution_level[i]) << " ";
        out << "\n        </DataArray>\n";
    }
    out << "      </PointData>\n";

    if (M > 0) {
        out << "      <CellData>\n";
        out << "        <DataArray type=\"UInt8\" Name=\"IsBond\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << "0 ";
        for (uint32_t k = 0; k < M; ++k) out << "1 ";
        out << "\n        </DataArray>\n";

        out << "        <DataArray type=\"UInt32\" Name=\"BondType\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << "0 ";
        for (const auto& ln : lines) out << ln.btype << " ";
        out << "\n        </DataArray>\n";

        out << "        <DataArray type=\"Float32\" Name=\"BondStrain\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << "0 ";
        for (const auto& ln : lines) out << ln.strain << " ";
        out << "\n        </DataArray>\n";

        out << "        <DataArray type=\"Float32\" Name=\"BondDamage\" format=\"ascii\">\n";
        for (uint32_t i = 0; i < N; ++i) out << "0 ";
        for (const auto& ln : lines) out << ln.damage << " ";
        out << "\n        </DataArray>\n";
        out << "      </CellData>\n";
    }

    out << "    </Piece>\n";
    out << "  </PolyData>\n";
    out << "</VTKFile>\n";
    return out.good();
}

// ---------------------------------------------------------------------------
// Order-Independent CPU-vs-GPU Parity Comparison (Matched by particle_id)
// ---------------------------------------------------------------------------
ParityReport compare_parity(const SoftMatterHostBuffers& ref,
                            const SoftMatterHostBuffers& test,
                            float rel_tol,
                            float abs_tol) {
    ParityReport rep{};
    if (ref.active_count != test.active_count) {
        rep.passed = false;
        return rep;
    }

    std::unordered_map<uint32_t, uint32_t> test_map;
    test_map.reserve(test.active_count);
    for (uint32_t i = 0; i < test.active_count; ++i) {
        test_map[test.particle_id[i]] = i;
    }

    auto update_vec3 = [&](const Float4& a, const Float4& b, float& max_abs, float& max_rel) {
        const float dx = a.x - b.x;
        const float dy = a.y - b.y;
        const float dz = a.z - b.z;
        const float err = std::sqrt(dx * dx + dy * dy + dz * dz);
        const float mag = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
        if (err > max_abs) max_abs = err;
        const float rel = err / sm_max(mag, 1e-4f);
        if (rel > max_rel) max_rel = rel;
        if (err > abs_tol && rel > rel_tol) rep.passed = false;
    };

    for (uint32_t i = 0; i < ref.active_count; ++i) {
        const uint32_t pid = ref.particle_id[i];
        auto it = test_map.find(pid);
        if (it == test_map.end()) {
            rep.passed = false;
            continue;
        }
        const uint32_t j = it->second;
        rep.matched_particles++;

        update_vec3(ref.pos_h[i], test.pos_h[j], rep.max_pos_abs_err, rep.max_pos_rel_err);
        update_vec3(ref.vel_mass[i], test.vel_mass[j], rep.max_vel_abs_err, rep.max_vel_rel_err);

        if ((ref.feature_flags & FEAT_MULTI_RES) && (test.feature_flags & FEAT_MULTI_RES)) {
            const float h_err = std::fabs(ref.pos_h[i].w - test.pos_h[j].w);
            const float m_err = std::fabs(ref.vel_mass[i].w - test.vel_mass[j].w);
            if (h_err > abs_tol && (h_err / sm_max(ref.pos_h[i].w, 1e-4f)) > rel_tol) rep.passed = false;
            if (m_err > abs_tol * 1e-3f && (m_err / sm_max(ref.vel_mass[i].w, 1e-9f)) > rel_tol) rep.passed = false;
        }
        if ((ref.feature_flags & FEAT_ELLIPSOIDAL) && (test.feature_flags & FEAT_ELLIPSOIDAL)) {
            const float a_err = std::fabs(ref.semi_axes[i].x - test.semi_axes[j].x)
                              + std::fabs(ref.semi_axes[i].y - test.semi_axes[j].y)
                              + std::fabs(ref.semi_axes[i].z - test.semi_axes[j].z);
            if (a_err > abs_tol * 3.0f && (a_err / sm_max(ref.semi_axes[i].x, 1e-4f)) > rel_tol * 3.0f) {
                rep.passed = false;
            }
        }

        const float rho_err = std::fabs(ref.force_density[i].w - test.force_density[j].w);
        const float rho_rel = rho_err / sm_max(std::fabs(ref.force_density[i].w), 1e-3f);
        if (rho_rel > rep.max_rho_rel_err) rep.max_rho_rel_err = rho_rel;
        if (rho_err > abs_tol && rho_rel > rel_tol) rep.passed = false;

        const float p_err = std::fabs(ref.pressure_visc[i].x - test.pressure_visc[j].x);
        const float p_rel = p_err / sm_max(std::fabs(ref.pressure_visc[i].x), 1.0f);
        if (p_rel > rep.max_press_rel_err) rep.max_press_rel_err = p_rel;
        if (p_err > abs_tol * 100.0f && p_rel > rel_tol) rep.passed = false;

        if ((ref.feature_flags & FEAT_STATE_DIFFUSION) && (test.feature_flags & FEAT_STATE_DIFFUSION)) {
            const uint32_t C = std::min(ref.num_state_channels, test.num_state_channels);
            for (uint32_t c = 0; c < C; ++c) {
                const float ra = ref.state_channels[static_cast<size_t>(c) * ref.max_particles + i];
                const float tb = test.state_channels[static_cast<size_t>(c) * test.max_particles + j];
                const float serr = std::fabs(ra - tb);
                if (serr > rep.max_state_abs_err) rep.max_state_abs_err = serr;
                if (serr > abs_tol && (serr / sm_max(std::fabs(ra), 1e-3f)) > rel_tol) {
                    rep.passed = false;
                }
            }
        }

        if ((ref.feature_flags & FEAT_FIBROUS_SOLIDS) && (test.feature_flags & FEAT_FIBROUS_SOLIDS)) {
            const uint32_t K = ref.max_bonds_per_particle;
            for (uint32_t b = 0; b < K; ++b) {
                const uint32_t rp = ref.bond_partner[static_cast<size_t>(i) * K + b];
                const uint32_t tp = test.bond_partner[static_cast<size_t>(j) * K + b];
                const uint32_t r_pid = (rp != INVALID_INDEX && rp < ref.active_count) ? ref.particle_id[rp] : INVALID_INDEX;
                const uint32_t t_pid = (tp != INVALID_INDEX && tp < test.active_count) ? test.particle_id[tp] : INVALID_INDEX;
                if (r_pid != t_pid) {
                    rep.bond_mismatches++;
                    rep.passed = false;
                }
            }
        }
    }

    return rep;
}

// ---------------------------------------------------------------------------
// Phase 3A: CPU Ellipsoidal WPCA + Cardano 3x3 Eigen + Vorticity Advection
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_ellipsoidal_anisotropy(float dt) {
    const uint32_t N = host_.active_count;
    if (N == 0) return;

    const Int4 gres = params_.grid_res;
    const float inv_cell = params_.cell_size_h.y;
    const uint32_t ktype = static_cast<uint32_t>(params_.cell_size_h.w);
    const bool auto_pca  = (params_.p3_counts.w & P3FLAG_AUTO_PCA_ANISO) != 0;

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 pi   = host_.pos_h[i];
        const Float4 vi   = host_.vel_mass[i];
        const float  hi   = pi.w;
        const Uint4  mbfi = host_.mat_body_flags[i];
        const bool is_thin = (mbfi.w & PFLAG_THIN_STRUCTURE) != 0;
        const float r_pca  = 1.25f * hi;
        const float r_pca2 = r_pca * r_pca;

        const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params_.domain_min.x) * inv_cell)), 0, gres.x - 1);
        const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params_.domain_min.y) * inv_cell)), 0, gres.y - 1);
        const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params_.domain_min.z) * inv_cell)), 0, gres.z - 1);

        // Pass 1: component-filtered weighted mean + vorticity curl(v)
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
                    const uint32_t start = host_.cell_offset[cell];
                    const uint32_t end   = start + host_.cell_count[cell];
                    for (uint32_t j = start; j < end; ++j) {
                        if (j == i) continue;
                        const Uint4 mbfj = host_.mat_body_flags[j];
                        // Connected-component / body filter (Yu & Turk 2013 Sec. 4.3)
                        if (mbfj.y != mbfi.y) continue;
                        const Float4 pj = host_.pos_h[j];
                        const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
                        const float r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= r_pca2 || r2 < 1e-16f) continue;
                        const float r = std::sqrt(r2);
                        const float q = r / r_pca;
                        const float w = 1.0f - q * q * q;
                        w_sum += w;
                        mx += w * pj.x; my += w * pj.y; mz += w * pj.z;
                        if (r < hi) {
                            nbr_cnt++;
                            if (is_thin) {
                                const Float4 vj = host_.vel_mass[j];
                                const float volj = vj.w / sm_max(host_.force_density[j].w, 1e-3f);
                                const float gfac = sph_grad_factor_sym(r, hi, pj.w, ktype);
                                const float gx = gfac * rx, gy = gfac * ry, gz = gfac * rz;
                                const float dvx = vj.x - vi.x, dvy = vj.y - vi.y, dvz = vj.z - vi.z;
                                // omega = 0.5 * sum vol_j * (dv x grad W)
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

        const float com_off = std::sqrt((mx - pi.x) * (mx - pi.x) + (my - pi.y) * (my - pi.y) + (mz - pi.z) * (mz - pi.z));
        const bool is_surface = is_thin || (nbr_cnt < 18u) || (com_off > 0.12f * hi) ||
                                ((mbfi.w & (PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0u);
        if (is_surface) host_.mat_body_flags[i].w |=  PFLAG_SURFACE_PARTICLE;
        else            host_.mat_body_flags[i].w &= ~PFLAG_SURFACE_PARTICLE;

        if (is_thin) {
            // Authored thin anatomical structure: preserve semi-axes, rotate quaternion by local vorticity
            host_.orientation_quat[i] = quat_integrate_omega(host_.orientation_quat[i], omx, omy, omz, dt);
            continue;
        }
        if (!auto_pca) continue;

        const float r0 = 0.5f * hi;
        if (!is_surface || w_sum <= 1e-6f || nbr_cnt < 4u) {
            host_.orientation_quat[i] = Float4{0.0f, 0.0f, 0.0f, 1.0f};
            host_.semi_axes[i]        = Float4{r0, r0, r0, 1.0f};
            continue;
        }

        // Pass 2: weighted covariance C_i around smoothed mean
        float c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            const int32_t nz = cz + dz; if (nz < 0 || nz >= gres.z) continue;
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t ny = cy + dy; if (ny < 0 || ny >= gres.y) continue;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t nx = cx + dx; if (nx < 0 || nx >= gres.x) continue;
                    const uint32_t cell  = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                    const uint32_t start = host_.cell_offset[cell];
                    const uint32_t end   = start + host_.cell_count[cell];
                    for (uint32_t j = start; j < end; ++j) {
                        if (host_.mat_body_flags[j].y != mbfi.y) continue;
                        const Float4 pj = host_.pos_h[j];
                        const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
                        const float r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= r_pca2) continue;
                        const float q = std::sqrt(r2) / r_pca;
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
        const float s1_raw = std::sqrt(sm_max(lam[0], 1e-10f));
        const float s2_raw = sm_max(std::sqrt(sm_max(lam[1], 0.0f)), 0.25f * s1_raw); // kr = 4 (Yu & Turk 2013)
        const float s3_raw = sm_max(std::sqrt(sm_max(lam[2], 0.0f)), 0.25f * s1_raw);
        const float vol_scale = r0 / sm_max(std::cbrt(s1_raw * s2_raw * s3_raw), 1e-8f);
        const float a1 = s1_raw * vol_scale;
        const float a2 = s2_raw * vol_scale;
        const float a3 = s3_raw * vol_scale;

        host_.orientation_quat[i] = mat3_to_quat(e1, e2, e3);
        host_.semi_axes[i]        = Float4{a1, a2, a3, a3 / sm_max(a1, 1e-8f)};
    }
}

// ---------------------------------------------------------------------------
// Phase 3B: CPU Surfel Kinematics & Spatial Grid Binning (FEAT_SURFEL_COUPLING)
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_bin_surfels() {
    const uint32_t S = static_cast<uint32_t>(host_.surfels.size());
    params_.p3_counts.x = S;
    const uint32_t G = host_.total_cells;
    std::fill(host_.surfel_cell_count.begin(), host_.surfel_cell_count.end(), 0u);
    std::fill(host_.surfel_cell_offset.begin(), host_.surfel_cell_offset.end(), 0u);
    if (S == 0) return;

    const float dt = params_.gravity_dt.w;
    const float inv_cell = params_.cell_size_h.y;
    std::vector<uint32_t> scell(S, 0u), slocal(S, 0u);
    for (uint32_t s = 0; s < S; ++s) {
        auto& sd = host_.surfels[s];
        if (sd.meta.z & SFLAG_KINEMATIC) {
            sd.pos_radius.x += sd.vel_conf.x * dt;
            sd.pos_radius.y += sd.vel_conf.y * dt;
            sd.pos_radius.z += sd.vel_conf.z * dt;
        }
        const uint32_t c = static_cast<uint32_t>(
            pos_to_cell(sd.pos_radius.x, sd.pos_radius.y, sd.pos_radius.z,
                        params_.domain_min, inv_cell, params_.grid_res));
        scell[s]  = c;
        slocal[s] = host_.surfel_cell_count[c]++;
    }
    uint32_t sum = 0;
    for (uint32_t c = 0; c <= G; ++c) {
        host_.surfel_cell_offset[c] = sum;
        sum += host_.surfel_cell_count[c];
    }
    std::vector<SurfelDesc> sorted(S);
    for (uint32_t s = 0; s < S; ++s) {
        sorted[host_.surfel_cell_offset[scell[s]] + slocal[s]] = host_.surfels[s];
    }
    host_.surfels.swap(sorted);
}

// ---------------------------------------------------------------------------
// Phase 3C: CPU Multi-Resolution Dynamic Foveation Split & Merge (FEAT_MULTI_RES)
// Exact mass, center-of-mass, linear momentum & state conservation; Xu (2025) cooldown!
// ---------------------------------------------------------------------------
void SoftMatterSolver::cpu_multi_res_adapt(float dt) {
    // Advect moving foveation ROIs
    const uint32_t num_rois = params_.p3_counts.y;
    for (uint32_t r = 0; r < num_rois; ++r) {
        if (foveation_rois_[r].r_out_h_range.w >= 0.5f) {
            foveation_rois_[r].center_r_in.x += foveation_rois_[r].vel_mode.x * dt;
            foveation_rois_[r].center_r_in.y += foveation_rois_[r].vel_mode.y * dt;
            foveation_rois_[r].center_r_in.z += foveation_rois_[r].vel_mode.z * dt;
        }
    }

    const uint32_t N = host_.active_count;
    if (N == 0) return;

    const float h_min = params_.p3_multi_res.x;
    const float h_max = params_.p3_multi_res.y;
    const float split_ratio = params_.p3_multi_res.z;
    const float merge_ratio = params_.p3_multi_res.w;
    const uint32_t cooldown_init = params_.p3_counts.z;
    const Int4 gres = params_.grid_res;
    const float inv_cell = params_.cell_size_h.y;
    const uint32_t flags = host_.feature_flags;
    const uint32_t step_idx = static_cast<uint32_t>(params_.limits_time.w);

    // Step 1: Decrement cooldowns, compute target mass & eligibility
    std::vector<float> target_mass(N, 0.0f);
    std::vector<uint8_t> merge_elig(N, 0u);
    std::vector<uint8_t> split_elig(N, 0u);

    for (uint32_t i = 0; i < N; ++i) {
        const Uint4 mbf = host_.mat_body_flags[i];
        uint32_t meta = host_.resolution_level[i];
        uint32_t cd = res_get_cooldown(meta);
        uint32_t bl = res_get_blend(meta);
        if (cd > 0u) cd--;
        if (bl > 0u) bl--;

        const uint32_t mid = (mbf.x < palette_.count) ? mbf.x : 0u;
        const float rho0 = sm_max(palette_.mats[mid].rest_density, 1e-3f);
        float ht = h_min, mt = host_.vel_mass[i].w;
        uint32_t lvl = 0u;
        evaluate_foveation_target(host_.pos_h[i].x, host_.pos_h[i].y, host_.pos_h[i].z,
                                  rho0, foveation_rois_, num_rois, h_min, h_max, ht, mt, lvl);
        host_.resolution_level[i] = pack_res_meta(lvl, cd, bl);
        target_mass[i] = mt;

        // Soft-tissue guardrail (Zhang et al. 2019): only unbonded fluid particles split/merge!
        const bool is_adaptable = ((mbf.w & PFLAG_ACTIVE) != 0u) &&
                                  ((mbf.w & PFLAG_FLUID_PHASE) != 0u) &&
                                  ((mbf.w & PFLAG_FIXED) == 0u);
        if (is_adaptable && cd == 0u) {
            const float mi = host_.vel_mass[i].w;
            if (mi < merge_ratio * mt)      merge_elig[i] = 1u;
            else if (mi > split_ratio * mt) split_elig[i] = 1u;
        }
    }

    // Step 2: Deterministic mutual nearest-neighbor 2 -> 1 merge (order-independent!)
    std::vector<uint32_t> partner(N, INVALID_INDEX);
    for (uint32_t i = 0; i < N; ++i) {
        if (!merge_elig[i]) continue;
        const Float4 pi = host_.pos_h[i];
        const Uint4 mbfi = host_.mat_body_flags[i];
        const float mi = host_.vel_mass[i].w;
        const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params_.domain_min.x) * inv_cell)), 0, gres.x - 1);
        const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params_.domain_min.y) * inv_cell)), 0, gres.y - 1);
        const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params_.domain_min.z) * inv_cell)), 0, gres.z - 1);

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
                    const uint32_t start = host_.cell_offset[cell];
                    const uint32_t end   = start + host_.cell_count[cell];
                    for (uint32_t j = start; j < end; ++j) {
                        if (j == i || !merge_elig[j]) continue;
                        const Uint4 mbfj = host_.mat_body_flags[j];
                        if (mbfj.x != mbfi.x || mbfj.y != mbfi.y) continue;
                        const float mj = host_.vel_mass[j].w;
                        if (mi + mj > 1.35f * target_mass[i] || mi + mj > 1.35f * target_mass[j]) continue;
                        const Float4 pj = host_.pos_h[j];
                        const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
                        const float d2 = rx * rx + ry * ry + rz * rz;
                        const float rmax = 0.85f * sm_min(pi.w, pj.w);
                        if (d2 >= rmax * rmax) continue;
                        const uint32_t pidj = host_.particle_id[j];
                        if (d2 < best_d2 - 1e-12f || (std::fabs(d2 - best_d2) <= 1e-12f && pidj < best_pid)) {
                            best_d2  = d2;
                            best_j   = j;
                            best_pid = pidj;
                        }
                    }
                }
            }
        }
        partner[i] = best_j;
    }

    // Pass 2a: Surviving particle (smaller particle_id) absorbs partner j (read-only on j -> race-free!)
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t j = partner[i];
        if (j == INVALID_INDEX || partner[j] != i) continue;
        if (host_.particle_id[i] < host_.particle_id[j]) {
            const float mi = host_.vel_mass[i].w;
            const float mj = host_.vel_mass[j].w;
            const float m_ab = mi + mj;
            const float wi = mi / m_ab, wj = mj / m_ab;
            const uint32_t mid = (host_.mat_body_flags[i].x < palette_.count) ? host_.mat_body_flags[i].x : 0u;
            const float rho0 = sm_max(palette_.mats[mid].rest_density, 1e-3f);
            const float h_ab = sm_clamp(2.0f * std::cbrt(m_ab / rho0), h_min, h_max);

            host_.pos_h[i] = Float4{
                wi * host_.pos_h[i].x + wj * host_.pos_h[j].x,
                wi * host_.pos_h[i].y + wj * host_.pos_h[j].y,
                wi * host_.pos_h[i].z + wj * host_.pos_h[j].z,
                h_ab
            };
            host_.vel_mass[i] = Float4{
                wi * host_.vel_mass[i].x + wj * host_.vel_mass[j].x,
                wi * host_.vel_mass[i].y + wj * host_.vel_mass[j].y,
                wi * host_.vel_mass[i].z + wj * host_.vel_mass[j].z,
                m_ab
            };
            host_.vel_eval[i] = Float4{
                wi * host_.vel_eval[i].x + wj * host_.vel_eval[j].x,
                wi * host_.vel_eval[i].y + wj * host_.vel_eval[j].y,
                wi * host_.vel_eval[i].z + wj * host_.vel_eval[j].z,
                0.0f
            };
            if (flags & FEAT_STATE_DIFFUSION) {
                for (uint32_t c = 0; c < host_.num_state_channels; ++c) {
                    const size_t base = static_cast<size_t>(c) * host_.max_particles;
                    host_.state_channels[base + i] = wi * host_.state_channels[base + i] + wj * host_.state_channels[base + j];
                }
            }
            if (flags & FEAT_ELLIPSOIDAL) {
                const float r0 = 0.5f * h_ab;
                host_.orientation_quat[i] = Float4{0, 0, 0, 1};
                host_.semi_axes[i]        = Float4{r0, r0, r0, 1.0f};
            }
            const uint32_t lvl = res_get_level(host_.resolution_level[i]);
            host_.resolution_level[i] = pack_res_meta(lvl, cooldown_init, 4u);
            total_merges_++;
        }
    }
    // Pass 2b: Retire absorbed partner (larger particle_id) AFTER all survivors have read it!
    for (uint32_t i = 0; i < N; ++i) {
        const uint32_t j = partner[i];
        if (j == INVALID_INDEX || partner[j] != i) continue;
        if (host_.particle_id[i] > host_.particle_id[j]) {
            host_.mat_body_flags[i].w &= ~PFLAG_ACTIVE;
            host_.vel_mass[i]          = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    // Step 3: Deterministic conservative 1 -> 2 split (exact mass, CoM, momentum & state)
    uint32_t new_count = N;
    for (uint32_t i = 0; i < N; ++i) {
        if (!split_elig[i] || new_count >= host_.max_particles) continue;
        const float mi = host_.vel_mass[i].w;
        const float m_half = 0.5f * mi;
        const uint32_t mid = (host_.mat_body_flags[i].x < palette_.count) ? host_.mat_body_flags[i].x : 0u;
        const float rho0 = sm_max(palette_.mats[mid].rest_density, 1e-3f);
        const float h_new = sm_clamp(2.0f * std::cbrt(m_half / rho0), h_min, h_max);
        const float delta = 0.16f * h_new;

        const uint32_t pid = host_.particle_id[i];
        const uint32_t axis = pid % 3u;
        const float ox = (axis == 0u) ? delta : 0.0f;
        const float oy = (axis == 1u) ? delta : 0.0f;
        const float oz = (axis == 2u) ? delta : 0.0f;

        const Float4 pi = host_.pos_h[i];
        const uint32_t dst = new_count++;

        host_.pos_h[i]   = Float4{pi.x - ox, pi.y - oy, pi.z - oz, h_new};
        host_.pos_h[dst] = Float4{pi.x + ox, pi.y + oy, pi.z + oz, h_new};

        const Float4 vi = host_.vel_mass[i];
        host_.vel_mass[i]   = Float4{vi.x, vi.y, vi.z, m_half};
        host_.vel_mass[dst] = Float4{vi.x, vi.y, vi.z, m_half};
        host_.vel_eval[dst] = host_.vel_eval[i];
        host_.force_density[dst] = host_.force_density[i];
        host_.pressure_visc[dst] = host_.pressure_visc[i];
        host_.mat_body_flags[dst] = host_.mat_body_flags[i];
        // Deterministic thread-order-independent child particle_id for exact CPU-vs-CUDA parity!
        host_.particle_id[dst] = 0x80000000u | (((pid * 2654435761u) ^ ((step_idx + 1u) * 2246822519u)) & 0x7FFFFFFFu);

        if (flags & FEAT_STATE_DIFFUSION) {
            for (uint32_t c = 0; c < host_.num_state_channels; ++c) {
                const size_t base = static_cast<size_t>(c) * host_.max_particles;
                host_.state_channels[base + dst] = host_.state_channels[base + i];
            }
        }
        if (flags & FEAT_PHASE_CHANGE)    host_.phase_latent[dst] = host_.phase_latent[i];
        if (flags & FEAT_ACTIVE_BEHAVIOUR) {
            host_.active_react[dst] = host_.active_react[i];
            host_.optical_brdf[dst] = host_.optical_brdf[i];
        }
        if (flags & FEAT_ELLIPSOIDAL) {
            const float r0 = 0.5f * h_new;
            host_.orientation_quat[i]   = Float4{0, 0, 0, 1};
            host_.semi_axes[i]          = Float4{r0, r0, r0, 1.0f};
            host_.orientation_quat[dst] = Float4{0, 0, 0, 1};
            host_.semi_axes[dst]        = Float4{r0, r0, r0, 1.0f};
        }
        if (flags & FEAT_SURFEL_COUPLING) {
            host_.surfel_binding[dst] = Uint4{INVALID_INDEX, 0u, 0u, 0u};
        }
        if (flags & FEAT_FIBROUS_SOLIDS) {
            const uint32_t K = host_.max_bonds_per_particle;
            const size_t base = static_cast<size_t>(dst) * K;
            for (uint32_t b = 0; b < K; ++b) {
                host_.bond_partner[base + b]    = INVALID_INDEX;
                host_.bond_type_flags[base + b] = 0u;
            }
        }

        const uint32_t lvl = res_get_level(host_.resolution_level[i]);
        const uint32_t new_meta = pack_res_meta(lvl, cooldown_init, 4u);
        host_.resolution_level[i]   = new_meta;
        host_.resolution_level[dst] = new_meta;
        total_splits_++;
    }
    host_.active_count = new_count;
    params_.counts.x   = new_count;
}

// ---------------------------------------------------------------------------
// Phase 3B: Forward SPMP -> SLAM Surfel Extraction & VTP Export
// ---------------------------------------------------------------------------
std::vector<SurfelDesc> SoftMatterSolver::extract_surface_surfels() const {
    std::vector<SurfelDesc> out;
    const uint32_t N = host_.active_count;
    if (N == 0) return out;

    const bool has_ellip = (host_.feature_flags & FEAT_ELLIPSOIDAL) != 0;
    const bool has_st    = (host_.feature_flags & FEAT_SURFACE_TENSION) != 0;
    const bool has_act   = (host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR) != 0;

    out.reserve(N / 4 + 16);
    for (uint32_t i = 0; i < N; ++i) {
        const Uint4 mbf = host_.mat_body_flags[i];
        if (!(mbf.w & PFLAG_ACTIVE)) continue;
        bool is_surf = (mbf.w & (PFLAG_SURFACE_PARTICLE | PFLAG_THIN_STRUCTURE |
                                 PFLAG_FRACTURED_SURFACE | PFLAG_CUT_SURFACE)) != 0u;
        if (!is_surf && has_st && host_.surface_normal[i].w > 0.15f) is_surf = true;
        if (!is_surf && !has_ellip && !has_st) is_surf = true; // fallback when no surface tagger active
        if (!is_surf) continue;

        const Float4 p = host_.pos_h[i];
        const Float4 v = host_.vel_mass[i];
        const uint32_t mid = (mbf.x < palette_.count) ? mbf.x : 0u;
        const MaterialClass& mat = palette_.mats[mid];

        float r_maj = 0.5f * p.w;
        float r_min = 0.5f * p.w;
        float nx = 0.0f, ny = 1.0f, nz = 0.0f;

        if (has_ellip) {
            r_maj = host_.semi_axes[i].x;
            r_min = host_.semi_axes[i].y;
            float e1[3], e2[3], e3[3];
            quat_to_mat3(host_.orientation_quat[i], e1, e2, e3);
            nx = e3[0]; ny = e3[1]; nz = e3[2];
        }
        if (has_st && host_.surface_normal[i].w > 1e-4f) {
            const float inv = 1.0f / host_.surface_normal[i].w;
            const float snx = host_.surface_normal[i].x * inv;
            const float sny = host_.surface_normal[i].y * inv;
            const float snz = host_.surface_normal[i].z * inv;
            if (has_ellip) {
                // Orient ellipsoid e3 outward along surface normal
                if (nx * snx + ny * sny + nz * snz < 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
            } else {
                nx = snx; ny = sny; nz = snz;
            }
        }

        Float4 brdf = has_act ? host_.optical_brdf[i]
                              : Float4{mat.albedo_r, mat.albedo_g, mat.albedo_b, mat.roughness};

        SurfelDesc sd{};
        sd.pos_radius   = Float4{p.x, p.y, p.z, r_maj};
        sd.normal_minor = Float4{nx, ny, nz, r_min};
        sd.vel_conf     = Float4{v.x, v.y, v.z, 1.0f};
        sd.albedo_rough = brdf;
        sd.meta         = Uint4{mbf.y, mid, SFLAG_ACTIVE | SFLAG_PREDICTED, host_.particle_id[i]};
        out.push_back(sd);
    }
    return out;
}

bool SoftMatterSolver::export_surfels_vtp(const std::string& path, const std::vector<SurfelDesc>& surfels) const {
    std::ofstream out(path);
    if (!out.is_open()) return false;
    const size_t S = surfels.size();
    out << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
        << "  <PolyData>\n"
        << "    <Piece NumberOfPoints=\"" << S << "\" NumberOfVerts=\"" << S
        << "\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
        << "      <Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n"
        << std::setprecision(7);
    for (const auto& s : surfels) out << s.pos_radius.x << " " << s.pos_radius.y << " " << s.pos_radius.z << "\n";
    out << "      </DataArray></Points>\n      <Verts>\n"
        << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    for (size_t i = 0; i < S; ++i) out << i << " ";
    out << "\n        </DataArray>\n        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    for (size_t i = 0; i < S; ++i) out << (i + 1) << " ";
    out << "\n        </DataArray>\n      </Verts>\n      <PointData>\n"
        << "        <DataArray type=\"Float32\" Name=\"Normals\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (const auto& s : surfels) out << s.normal_minor.x << " " << s.normal_minor.y << " " << s.normal_minor.z << "\n";
    out << "        </DataArray>\n        <DataArray type=\"Float32\" Name=\"RadiusMajor\" format=\"ascii\">\n";
    for (const auto& s : surfels) out << s.pos_radius.w << " ";
    out << "\n        </DataArray>\n        <DataArray type=\"Float32\" Name=\"RadiusMinor\" format=\"ascii\">\n";
    for (const auto& s : surfels) out << s.normal_minor.w << " ";
    out << "\n        </DataArray>\n        <DataArray type=\"UInt32\" Name=\"ObjectID\" format=\"ascii\">\n";
    for (const auto& s : surfels) out << s.meta.x << " ";
    out << "\n        </DataArray>\n        <DataArray type=\"UInt32\" Name=\"SurfelFlags\" format=\"ascii\">\n";
    for (const auto& s : surfels) out << s.meta.z << " ";
    out << "\n        </DataArray>\n        <DataArray type=\"UInt8\" Name=\"AlbedoRGB\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (const auto& s : surfels) {
        out << static_cast<int>(sm_clamp(s.albedo_rough.x * 255.0f, 0.0f, 255.0f)) << " "
            << static_cast<int>(sm_clamp(s.albedo_rough.y * 255.0f, 0.0f, 255.0f)) << " "
            << static_cast<int>(sm_clamp(s.albedo_rough.z * 255.0f, 0.0f, 255.0f)) << "\n";
    }
    out << "        </DataArray>\n      </PointData>\n    </Piece>\n  </PolyData>\n</VTKFile>\n";
    return out.good();
}

// ---------------------------------------------------------------------------
// Phase 3D: SPMP Energy-Flow, Tactile Sensor & Multi-Res Telemetry
// ---------------------------------------------------------------------------
SpmpTelemetry SoftMatterSolver::compute_spmp_telemetry() const {
    SpmpTelemetry t{};
    t.stats = compute_stats();
    t.total_splits = total_splits_;
    t.total_merges = total_merges_;

    const uint32_t N = host_.active_count;
    const bool has_bonds = (host_.feature_flags & FEAT_FIBROUS_SOLIDS) != 0;
    const bool has_diff  = (host_.feature_flags & FEAT_STATE_DIFFUSION) != 0;
    const bool has_ellip = (host_.feature_flags & FEAT_ELLIPSOIDAL) != 0;
    const bool has_surf  = (host_.feature_flags & FEAT_SURFEL_COUPLING) != 0;
    const bool has_mr    = (host_.feature_flags & FEAT_MULTI_RES) != 0;

    float h_lo = 1e9f, h_hi = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        const Float4 p = host_.pos_h[i];
        const Uint4 mbf = host_.mat_body_flags[i];
        if (p.w < h_lo) h_lo = p.w;
        if (p.w > h_hi) h_hi = p.w;
        if (mbf.w & PFLAG_SURFACE_PARTICLE) t.surface_particle_count++;
        if (has_ellip && host_.semi_axes[i].w <= 0.35f) t.thin_ellipsoid_count++;
        if (has_surf && host_.surfel_binding[i].z != 0u) t.surfel_contact_count++;
        if (has_mr) {
            const uint32_t lvl = std::min(res_get_level(host_.resolution_level[i]), 3u);
            t.level_counts[lvl]++;
        }
        if (mbf.w & PFLAG_SENSOR) {
            TactileSensorReading r{};
            r.particle_id       = host_.particle_id[i];
            r.material_id       = mbf.x;
            r.body_id           = mbf.y;
            r.coupled_surfel_id = has_surf ? host_.surfel_binding[i].x : INVALID_INDEX;
            r.position          = p;
            r.force_pressure    = Float4{host_.force_density[i].x, host_.force_density[i].y,
                                         host_.force_density[i].z, host_.pressure_visc[i].x};
            const Float4 v = host_.vel_mass[i];
            r.speed_m_s         = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
            r.temperature_K     = has_diff ? host_.state_channels[CHAN_TEMPERATURE * host_.max_particles + i]
                                           : params_.ambient_params.x;
            r.moisture          = (has_diff && host_.num_state_channels > CHAN_MOISTURE)
                                ? host_.state_channels[CHAN_MOISTURE * host_.max_particles + i]
                                : params_.ambient_params.y;
            t.sensors.push_back(r);
        }
    }
    t.min_h_m = (N > 0) ? h_lo : 0.0f;
    t.max_h_m = (N > 0) ? h_hi : 0.0f;

    // Sum elastic strain energy across undirected intact bonds (i < j)
    if (has_bonds) {
        const uint32_t K = host_.max_bonds_per_particle;
        double e_bond = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            const Float4 pi = host_.pos_h[i];
            const size_t base = static_cast<size_t>(i) * K;
            for (uint32_t b = 0; b < K; ++b) {
                const uint32_t j = host_.bond_partner[base + b];
                if (j == INVALID_INDEX || j >= N || j <= i) continue;
                const uint32_t tf = host_.bond_type_flags[base + b];
                if (!(tf & BFLAG_INTACT)) continue;
                const float L0 = host_.bond_restlen[base + b];
                const float ks = host_.bond_stiffness[base + b];
                const Float4 pj = host_.pos_h[j];
                const float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float ext = dist - L0;
                const uint32_t bt = get_bond_type(tf);
                if (bt == BOND_FIBRE_J_CURVE || bt == BOND_DUCTILE_FIBRE) {
                    if (ext > 0.0f) e_bond += 0.5 * ks * ext * ext;
                } else {
                    e_bond += 0.5 * ks * ext * ext;
                }
            }
        }
        t.bond_elastic_energy_J = e_bond;
    }
    t.total_mech_energy_J = static_cast<double>(t.stats.kinetic_energy_J) +
                            static_cast<double>(t.stats.potential_energy_J) +
                            t.bond_elastic_energy_J;
    return t;
}

// ---------------------------------------------------------------------------
// Phase 3D: Golden Binary Snapshot Export & Verification (OpenCL / Vulkan Handoff)
// ---------------------------------------------------------------------------
namespace {
struct GoldenHeader {
    uint32_t magic;         // 'SMG3' = 0x33474D53
    uint32_t version;       // 1
    uint32_t active_count;
    uint32_t feature_flags;
    uint32_t max_bonds_per_particle;
    uint32_t num_state_channels;
};
} // namespace

bool SoftMatterSolver::export_golden_snapshot(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    const uint32_t N = host_.active_count;
    GoldenHeader hdr{0x33474D53u, 1u, N, host_.feature_flags, host_.max_bonds_per_particle, host_.num_state_channels};
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(&params_), sizeof(params_));
    if (N > 0) {
        out.write(reinterpret_cast<const char*>(host_.pos_h.data()),          N * sizeof(Float4));
        out.write(reinterpret_cast<const char*>(host_.vel_mass.data()),       N * sizeof(Float4));
        out.write(reinterpret_cast<const char*>(host_.force_density.data()),  N * sizeof(Float4));
        out.write(reinterpret_cast<const char*>(host_.pressure_visc.data()),  N * sizeof(Float4));
        out.write(reinterpret_cast<const char*>(host_.mat_body_flags.data()), N * sizeof(Uint4));
        out.write(reinterpret_cast<const char*>(host_.particle_id.data()),    N * sizeof(uint32_t));
        if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
            for (uint32_t c = 0; c < host_.num_state_channels; ++c) {
                const size_t base = static_cast<size_t>(c) * host_.max_particles;
                out.write(reinterpret_cast<const char*>(host_.state_channels.data() + base), N * sizeof(float));
            }
        }
        if (host_.feature_flags & FEAT_ELLIPSOIDAL) {
            out.write(reinterpret_cast<const char*>(host_.orientation_quat.data()), N * sizeof(Float4));
            out.write(reinterpret_cast<const char*>(host_.semi_axes.data()),        N * sizeof(Float4));
        }
        if (host_.feature_flags & FEAT_MULTI_RES) {
            out.write(reinterpret_cast<const char*>(host_.resolution_level.data()), N * sizeof(uint32_t));
        }
    }
    return out.good();
}

ParityReport SoftMatterSolver::verify_golden_snapshot(const std::string& path,
                                                      const SoftMatterHostBuffers& test,
                                                      float rel_tol,
                                                      float abs_tol) {
    ParityReport rep{};
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) { rep.passed = false; return rep; }

    GoldenHeader hdr{};
    SimParams sp{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    in.read(reinterpret_cast<char*>(&sp), sizeof(sp));
    if (!in.good() || hdr.magic != 0x33474D53u || hdr.version != 1u) {
        rep.passed = false;
        return rep;
    }

    SoftMatterHostBuffers ref{};
    ref.allocate(std::max(hdr.active_count, 1u), 1u, hdr.feature_flags,
                 hdr.max_bonds_per_particle, hdr.num_state_channels);
    ref.active_count = hdr.active_count;
    const uint32_t N = hdr.active_count;
    if (N > 0) {
        in.read(reinterpret_cast<char*>(ref.pos_h.data()),          N * sizeof(Float4));
        in.read(reinterpret_cast<char*>(ref.vel_mass.data()),       N * sizeof(Float4));
        in.read(reinterpret_cast<char*>(ref.force_density.data()),  N * sizeof(Float4));
        in.read(reinterpret_cast<char*>(ref.pressure_visc.data()),  N * sizeof(Float4));
        in.read(reinterpret_cast<char*>(ref.mat_body_flags.data()), N * sizeof(Uint4));
        in.read(reinterpret_cast<char*>(ref.particle_id.data()),    N * sizeof(uint32_t));
        if (hdr.feature_flags & FEAT_STATE_DIFFUSION) {
            for (uint32_t c = 0; c < hdr.num_state_channels; ++c) {
                const size_t base = static_cast<size_t>(c) * ref.max_particles;
                in.read(reinterpret_cast<char*>(ref.state_channels.data() + base), N * sizeof(float));
            }
        }
        if (hdr.feature_flags & FEAT_ELLIPSOIDAL) {
            in.read(reinterpret_cast<char*>(ref.orientation_quat.data()), N * sizeof(Float4));
            in.read(reinterpret_cast<char*>(ref.semi_axes.data()),        N * sizeof(Float4));
        }
        if (hdr.feature_flags & FEAT_MULTI_RES) {
            in.read(reinterpret_cast<char*>(ref.resolution_level.data()), N * sizeof(uint32_t));
        }
    }
    if (!in.good()) { rep.passed = false; return rep; }
    // Disable bond partner comparison since golden snapshot checks particle fields across backends
    ref.feature_flags &= ~FEAT_FIBROUS_SOLIDS;
    return compare_parity(ref, test, rel_tol, abs_tol);
}

// ---------------------------------------------------------------------------
// Phase 3D: State Cloning & Batched SPMP Hypothesis Rollouts
// ---------------------------------------------------------------------------
bool SoftMatterSolver::clone_state_to(SoftMatterSolver& dst, Backend dst_backend,
                                      const MaterialPalette* override_palette) const {
    SolverConfig c = cfg_;
    c.backend = dst_backend;
    const MaterialPalette& pal = override_palette ? *override_palette : palette_;
    if (!dst.init(c, pal)) return false;

    const uint32_t N = host_.active_count;
    dst.host_.active_count = N;
    dst.params_            = params_;
    dst.params_.counts.x   = N;
    dst.next_particle_id_  = next_particle_id_;
    dst.blade_             = blade_;
    std::memcpy(dst.emitters_, emitters_, sizeof(emitters_));
    std::memcpy(dst.sinks_, sinks_, sizeof(sinks_));
    std::memcpy(dst.foveation_rois_, foveation_rois_, sizeof(foveation_rois_));
    std::memcpy(dst.emitter_accum_, emitter_accum_, sizeof(emitter_accum_));
    std::memcpy(dst.emitter_sample_seq_, emitter_sample_seq_, sizeof(emitter_sample_seq_));

    auto copy_n = [&](const auto& src_v, auto& dst_v, size_t count) {
        if (!src_v.empty() && !dst_v.empty() && count > 0) {
            std::copy(src_v.begin(), src_v.begin() + count, dst_v.begin());
        }
    };
    copy_n(host_.pos_h,          dst.host_.pos_h,          N);
    copy_n(host_.vel_mass,       dst.host_.vel_mass,       N);
    copy_n(host_.vel_eval,       dst.host_.vel_eval,       N);
    copy_n(host_.force_density,  dst.host_.force_density,  N);
    copy_n(host_.pressure_visc,  dst.host_.pressure_visc,  N);
    copy_n(host_.mat_body_flags, dst.host_.mat_body_flags, N);
    copy_n(host_.particle_id,    dst.host_.particle_id,    N);

    if (host_.feature_flags & FEAT_FIBROUS_SOLIDS) {
        const size_t bn = static_cast<size_t>(N) * host_.max_bonds_per_particle;
        copy_n(host_.bond_partner,    dst.host_.bond_partner,    bn);
        copy_n(host_.bond_restlen,    dst.host_.bond_restlen,    bn);
        copy_n(host_.bond_stiffness,  dst.host_.bond_stiffness,  bn);
        copy_n(host_.bond_limit,      dst.host_.bond_limit,      bn);
        copy_n(host_.bond_damping,    dst.host_.bond_damping,    bn);
        copy_n(host_.bond_type_flags, dst.host_.bond_type_flags, bn);
        if (host_.feature_flags & FEAT_PERMANENT_DEFORM) {
            copy_n(host_.bond_damage,         dst.host_.bond_damage,         bn);
            copy_n(host_.bond_plastic_strain, dst.host_.bond_plastic_strain, bn);
        }
    }
    if (host_.feature_flags & FEAT_STATE_DIFFUSION) {
        for (uint32_t ch = 0; ch < host_.num_state_channels; ++ch) {
            const size_t off = static_cast<size_t>(ch) * host_.max_particles;
            std::copy(host_.state_channels.begin() + off,
                      host_.state_channels.begin() + off + N,
                      dst.host_.state_channels.begin() + off);
        }
    }
    if (host_.feature_flags & FEAT_PHASE_CHANGE) copy_n(host_.phase_latent, dst.host_.phase_latent, N);
    if (host_.feature_flags & FEAT_ACTIVE_BEHAVIOUR) {
        copy_n(host_.active_react, dst.host_.active_react, N);
        copy_n(host_.optical_brdf, dst.host_.optical_brdf, N);
    }
    if (host_.feature_flags & FEAT_ELLIPSOIDAL) {
        copy_n(host_.orientation_quat, dst.host_.orientation_quat, N);
        copy_n(host_.semi_axes,        dst.host_.semi_axes,        N);
    }
    if (host_.feature_flags & FEAT_SURFEL_COUPLING) {
        copy_n(host_.surfel_binding, dst.host_.surfel_binding, N);
        dst.host_.surfels = host_.surfels;
        dst.params_.p3_counts.x = static_cast<uint32_t>(dst.host_.surfels.size());
    }
    if (host_.feature_flags & FEAT_MULTI_RES) {
        copy_n(host_.resolution_level, dst.host_.resolution_level, N);
    }
    return dst.upload_to_device();
}

std::vector<RolloutResult> run_batched_rollouts(
    const SoftMatterSolver& base_state,
    const std::vector<RolloutHypothesis>& hypotheses,
    const std::vector<SurfelDesc>& observed_surfels,
    int num_steps,
    float dt,
    Backend backend) {
    std::vector<RolloutResult> results;
    results.reserve(hypotheses.size());

    // Precompute observed surfel centroid
    double obs_cx = 0, obs_cy = 0, obs_cz = 0;
    for (const auto& s : observed_surfels) {
        obs_cx += s.pos_radius.x; obs_cy += s.pos_radius.y; obs_cz += s.pos_radius.z;
    }
    if (!observed_surfels.empty()) {
        obs_cx /= observed_surfels.size();
        obs_cy /= observed_surfels.size();
        obs_cz /= observed_surfels.size();
    }

    for (const auto& hyp : hypotheses) {
        SoftMatterSolver sim;
        const MaterialPalette* pal_ptr = (hyp.palette.count > 0) ? &hyp.palette : nullptr;
        base_state.clone_state_to(sim, backend, pal_ptr);
        for (int s = 0; s < num_steps; ++s) sim.step(dt);
        sim.download_to_host();

        RolloutResult rr{};
        rr.label             = hyp.label;
        rr.telemetry         = sim.compute_spmp_telemetry();
        rr.predicted_surfels = sim.extract_surface_surfels();

        // Compute symmetric Chamfer distance between predicted & observed surfels
        if (!observed_surfels.empty() && !rr.predicted_surfels.empty()) {
            double sum_o2p = 0.0, sum_p2o = 0.0;
            for (const auto& o : observed_surfels) {
                float best = 1e18f;
                for (const auto& p : rr.predicted_surfels) {
                    const float dx = o.pos_radius.x - p.pos_radius.x;
                    const float dy = o.pos_radius.y - p.pos_radius.y;
                    const float dz = o.pos_radius.z - p.pos_radius.z;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best) best = d2;
                }
                sum_o2p += std::sqrt(best);
            }
            for (const auto& p : rr.predicted_surfels) {
                float best = 1e18f;
                for (const auto& o : observed_surfels) {
                    const float dx = o.pos_radius.x - p.pos_radius.x;
                    const float dy = o.pos_radius.y - p.pos_radius.y;
                    const float dz = o.pos_radius.z - p.pos_radius.z;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best) best = d2;
                }
                sum_p2o += std::sqrt(best);
            }
            rr.surfel_chamfer_m = static_cast<float>(
                0.5 * (sum_o2p / observed_surfels.size() + sum_p2o / rr.predicted_surfels.size()));

            double pred_cx = 0, pred_cy = 0, pred_cz = 0;
            for (const auto& p : rr.predicted_surfels) {
                pred_cx += p.pos_radius.x; pred_cy += p.pos_radius.y; pred_cz += p.pos_radius.z;
            }
            pred_cx /= rr.predicted_surfels.size();
            pred_cy /= rr.predicted_surfels.size();
            pred_cz /= rr.predicted_surfels.size();
            const double dcx = pred_cx - obs_cx, dcy = pred_cy - obs_cy, dcz = pred_cz - obs_cz;
            rr.com_error_m = static_cast<float>(std::sqrt(dcx * dcx + dcy * dcy + dcz * dcz));
        }
        results.push_back(std::move(rr));
    }
    return results;
}

} // namespace sm
