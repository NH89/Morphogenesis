#pragma once

#include "sm_types.h"
#include <vector>

namespace sm {

// ---------------------------------------------------------------------------
// Host-side strictly typed SoA particle & bond buffers.
// Opt-in arrays are ONLY allocated when their corresponding FeatureFlag is set!
// ---------------------------------------------------------------------------
struct SoftMatterHostBuffers {
    uint32_t max_particles          = 0;
    uint32_t active_count           = 0;
    uint32_t max_bonds_per_particle = DEFAULT_BONDS_PER_PART;
    uint32_t total_cells            = 0;
    uint32_t feature_flags          = FEAT_FLUID_SPH;
    uint32_t num_state_channels     = 0;

    // --- Core Particle SoA (always allocated) ---
    std::vector<Float4>   pos_h;           // (x, y, z, h)
    std::vector<Float4>   vel_mass;        // (vx, vy, vz, mass)
    std::vector<Float4>   vel_eval;        // (vx_half, vy_half, vz_half, 0)
    std::vector<Float4>   force_density;   // (fx, fy, fz, rho)
    std::vector<Float4>   pressure_visc;   // (P, mu_eff, div_v, c_s)
    std::vector<Uint4>    mat_body_flags;  // (material_id, body_id, surface_id, particle_flags)
    std::vector<uint32_t> particle_id;     // persistent unique particle ID

    // --- Spatial Grid & Permutation ---
    std::vector<uint32_t> grid_cell;
    std::vector<uint32_t> grid_local_idx;
    std::vector<uint32_t> cell_count;
    std::vector<uint32_t> cell_offset;
    std::vector<uint32_t> old_to_new;

    // --- Opt-in: Non-Newtonian (FEAT_NON_NEWTONIAN) ---
    std::vector<float>    shear_rate;

    // --- Opt-in: Surface Tension (FEAT_SURFACE_TENSION) ---
    std::vector<Float4>   surface_normal;  // (nx, ny, nz, |n|)

    // --- Opt-in: Fibrous Solids (FEAT_FIBROUS_SOLIDS) ---
    // Flat length = max_particles * max_bonds_per_particle (stored symmetrically!)
    std::vector<uint32_t> bond_partner;
    std::vector<float>    bond_restlen;
    std::vector<float>    bond_stiffness;
    std::vector<float>    bond_limit;
    std::vector<float>    bond_damping;
    std::vector<uint32_t> bond_type_flags;

    // --- Opt-in: Permanent Deformation (FEAT_PERMANENT_DEFORM) ---
    std::vector<float>    bond_damage;         // progressive damage D in [0, 1]
    std::vector<float>    bond_plastic_strain; // cumulative plastic rest-length change

    // --- Opt-in: Hidden-State Diffusion (FEAT_STATE_DIFFUSION) ---
    // Flat length = num_state_channels * max_particles (channel c at c * max_particles + i)
    std::vector<float>    state_channels;

    // --- Opt-in: Phase Change (FEAT_PHASE_CHANGE) ---
    std::vector<Float4>   phase_latent;    // (phase_id_f, latent_frac, melt_progress, cure_progress)

    // --- Opt-in: Active Particle Behaviours (FEAT_ACTIVE_BEHAVIOUR) ---
    std::vector<Float4>   active_react;    // (activation, reaction_progress, fuel_remaining, heat_release_rate)
    std::vector<Float4>   optical_brdf;    // (albedo_r, albedo_g, albedo_b, roughness)

    // --- Phase 3 buffers (FEAT_ELLIPSOIDAL / FEAT_SURFEL_COUPLING / FEAT_MULTI_RES) ---
    std::vector<Float4>     orientation_quat; // (qx, qy, qz, qw) principal ellipsoid frame
    std::vector<Float4>     semi_axes;        // (a1, a2, a3, a3/a1 flatness ratio)
    std::vector<Uint4>      surfel_binding;   // (surfel_idx, object_id, in_contact_flag, 0)
    std::vector<uint32_t>   resolution_level; // packed (level:8 | cooldown:16 | blend:8)

    // --- Phase 3 SLAM Surfel scene array & spatial grid (FEAT_SURFEL_COUPLING) ---
    std::vector<SurfelDesc> surfels;
    std::vector<uint32_t>   surfel_cell_count;
    std::vector<uint32_t>   surfel_cell_offset;

    // --- Reserved Phase 8 hooks (FEAT_MULTI_GPU) ---
    std::vector<uint64_t> global_particle_id;

    // Allocate ONLY the buffers enabled by feature_flags
    void allocate(uint32_t max_p, uint32_t grid_cells, uint32_t feat_flags,
                  uint32_t bonds_per_p = DEFAULT_BONDS_PER_PART, uint32_t state_chans = 0) {
        max_particles          = max_p;
        active_count           = 0;
        total_cells            = grid_cells;
        feature_flags          = feat_flags;
        max_bonds_per_particle = (feat_flags & FEAT_FIBROUS_SOLIDS) ? bonds_per_p : 0u;
        num_state_channels     = (feat_flags & FEAT_STATE_DIFFUSION) ? (state_chans > 0 ? state_chans : 2u) : 0u;

        // Core buffers
        pos_h.assign(max_p, Float4{0, 0, 0, 0});
        vel_mass.assign(max_p, Float4{0, 0, 0, 0});
        vel_eval.assign(max_p, Float4{0, 0, 0, 0});
        force_density.assign(max_p, Float4{0, 0, 0, 0});
        pressure_visc.assign(max_p, Float4{0, 0, 0, 0});
        mat_body_flags.assign(max_p, Uint4{0, 0, 0, PFLAG_NONE});
        particle_id.assign(max_p, INVALID_INDEX);

        grid_cell.assign(max_p, 0u);
        grid_local_idx.assign(max_p, 0u);
        cell_count.assign(grid_cells + 1u, 0u);
        cell_offset.assign(grid_cells + 1u, 0u);
        old_to_new.assign(max_p, INVALID_INDEX);

        // Opt-in allocations (strictly empty when disabled!)
        shear_rate.clear();
        if (feat_flags & FEAT_NON_NEWTONIAN) shear_rate.assign(max_p, 0.0f);

        surface_normal.clear();
        if (feat_flags & FEAT_SURFACE_TENSION) surface_normal.assign(max_p, Float4{0, 0, 0, 0});

        const size_t bond_total = static_cast<size_t>(max_p) * max_bonds_per_particle;
        bond_partner.clear();
        bond_restlen.clear();
        bond_stiffness.clear();
        bond_limit.clear();
        bond_damping.clear();
        bond_type_flags.clear();
        if (feat_flags & FEAT_FIBROUS_SOLIDS) {
            bond_partner.assign(bond_total, INVALID_INDEX);
            bond_restlen.assign(bond_total, 0.0f);
            bond_stiffness.assign(bond_total, 0.0f);
            bond_limit.assign(bond_total, 0.0f);
            bond_damping.assign(bond_total, 0.0f);
            bond_type_flags.assign(bond_total, 0u);
        }

        bond_damage.clear();
        bond_plastic_strain.clear();
        if ((feat_flags & FEAT_FIBROUS_SOLIDS) && (feat_flags & FEAT_PERMANENT_DEFORM)) {
            bond_damage.assign(bond_total, 0.0f);
            bond_plastic_strain.assign(bond_total, 0.0f);
        }

        state_channels.clear();
        if (feat_flags & FEAT_STATE_DIFFUSION) {
            state_channels.assign(static_cast<size_t>(num_state_channels) * max_p, 0.0f);
        }

        phase_latent.clear();
        if (feat_flags & FEAT_PHASE_CHANGE) {
            phase_latent.assign(max_p, Float4{0.0f, 0.0f, 0.0f, 0.0f});
        }

        active_react.clear();
        optical_brdf.clear();
        if (feat_flags & FEAT_ACTIVE_BEHAVIOUR) {
            active_react.assign(max_p, Float4{0.0f, 0.0f, 1.0f, 0.0f});
            optical_brdf.assign(max_p, Float4{0.5f, 0.5f, 0.5f, 0.5f});
        }

        // Reserved P3 / P8 hooks (zero-sized unless flag enabled)
        orientation_quat.clear();
        semi_axes.clear();
        if (feat_flags & FEAT_ELLIPSOIDAL) {
            orientation_quat.assign(max_p, Float4{0, 0, 0, 1});
            semi_axes.assign(max_p, Float4{1, 1, 1, 0});
        }
        surfel_binding.clear();
        surfels.clear();
        surfel_cell_count.clear();
        surfel_cell_offset.clear();
        if (feat_flags & FEAT_SURFEL_COUPLING) {
            surfel_binding.assign(max_p, Uint4{INVALID_INDEX, 0, 0, 0});
            surfel_cell_count.assign(grid_cells + 1u, 0u);
            surfel_cell_offset.assign(grid_cells + 1u, 0u);
        }
        resolution_level.clear();
        if (feat_flags & FEAT_MULTI_RES) {
            resolution_level.assign(max_p, 0u);
        }
        global_particle_id.clear();
        if (feat_flags & FEAT_MULTI_GPU) {
            global_particle_id.assign(max_p, 0ull);
        }
    }

    size_t allocated_bytes() const {
        size_t b = 0;
        b += pos_h.size() * sizeof(Float4);
        b += vel_mass.size() * sizeof(Float4);
        b += vel_eval.size() * sizeof(Float4);
        b += force_density.size() * sizeof(Float4);
        b += pressure_visc.size() * sizeof(Float4);
        b += mat_body_flags.size() * sizeof(Uint4);
        b += particle_id.size() * sizeof(uint32_t);
        b += (grid_cell.size() + grid_local_idx.size() + cell_count.size() +
              cell_offset.size() + old_to_new.size()) * sizeof(uint32_t);
        b += shear_rate.size() * sizeof(float);
        b += surface_normal.size() * sizeof(Float4);
        b += (bond_partner.size() + bond_type_flags.size()) * sizeof(uint32_t);
        b += (bond_restlen.size() + bond_stiffness.size() + bond_limit.size() +
              bond_damping.size() + bond_damage.size() + bond_plastic_strain.size()) * sizeof(float);
        b += state_channels.size() * sizeof(float);
        b += phase_latent.size() * sizeof(Float4);
        b += (active_react.size() + optical_brdf.size()) * sizeof(Float4);
        b += (orientation_quat.size() + semi_axes.size()) * sizeof(Float4);
        b += surfel_binding.size() * sizeof(Uint4);
        b += surfels.size() * sizeof(SurfelDesc);
        b += (surfel_cell_count.size() + surfel_cell_offset.size()) * sizeof(uint32_t);
        b += resolution_level.size() * sizeof(uint32_t);
        b += global_particle_id.size() * sizeof(uint64_t);
        return b;
    }
};

// ---------------------------------------------------------------------------
// Diagnostics & Parity Reporting
// ---------------------------------------------------------------------------
struct SoftMatterStats {
    uint32_t active_particles = 0;
    uint32_t reserve_particles = 0;
    uint32_t intact_bonds = 0;
    uint32_t broken_bonds = 0;
    float    cfl_dt = 0.0f;
    float    max_speed = 0.0f;
    float    max_accel = 0.0f;
    float    kinetic_energy_J = 0.0f;
    float    potential_energy_J = 0.0f;
    float    thermal_energy_J = 0.0f;
    float    total_mass_kg = 0.0f;
    double   emitted_mass_kg = 0.0;
    double   sunk_mass_kg = 0.0;
    uint64_t emitted_count = 0;
    uint64_t sunk_count = 0;
};

// ---------------------------------------------------------------------------
// Phase 3: SPMP Tactile Sensor & Energy-Flow Observation Telemetry
// ---------------------------------------------------------------------------
struct TactileSensorReading {
    uint32_t particle_id       = INVALID_INDEX;
    uint32_t material_id       = 0;
    uint32_t body_id           = 0;
    uint32_t coupled_surfel_id = INVALID_INDEX;
    Float4   position          = {0, 0, 0, 0};
    Float4   force_pressure    = {0, 0, 0, 0}; // (fx, fy, fz [N], pressure [Pa])
    float    speed_m_s         = 0.0f;
    float    temperature_K     = 0.0f;
    float    moisture          = 0.0f;
};

struct SpmpTelemetry {
    SoftMatterStats stats{};
    double   bond_elastic_energy_J  = 0.0;
    double   total_mech_energy_J    = 0.0;
    uint32_t surface_particle_count = 0;
    uint32_t thin_ellipsoid_count   = 0;
    uint32_t surfel_contact_count   = 0;
    uint64_t total_splits           = 0;
    uint64_t total_merges           = 0;
    float    min_h_m                = 0.0f;
    float    max_h_m                = 0.0f;
    uint32_t level_counts[4]        = {0, 0, 0, 0};
    std::vector<TactileSensorReading> sensors;
};

struct ParityReport {
    bool     passed = true;
    uint32_t matched_particles = 0;
    float    max_pos_abs_err = 0.0f;
    float    max_pos_rel_err = 0.0f;
    float    max_vel_abs_err = 0.0f;
    float    max_vel_rel_err = 0.0f;
    float    max_rho_rel_err = 0.0f;
    float    max_press_rel_err = 0.0f;
    float    max_state_abs_err = 0.0f;
    uint32_t bond_mismatches = 0;
};

} // namespace sm
