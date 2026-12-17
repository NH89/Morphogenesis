#pragma once

#include <cstdint>
#include <cstddef>

#if defined(__CUDACC__)
  #define SM_HD __host__ __device__
#else
  #define SM_HD
#endif

namespace sm {

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
static constexpr uint32_t MAX_MATERIALS          = 64;
static constexpr uint32_t MAX_EMITTERS           = 16;
static constexpr uint32_t MAX_SINKS              = 16;
static constexpr uint32_t MAX_FOVEATION_ROIS     = 8;
static constexpr uint32_t MAX_STATE_CHANNELS     = 8;
static constexpr uint32_t INVALID_INDEX          = 0xFFFFFFFFu;
static constexpr uint32_t DEFAULT_BONDS_PER_PART = 12;

// ---------------------------------------------------------------------------
// Aligned 16-byte vector PODs (std140 / std430 / CUDA / OpenCL / Vulkan safe)
// ---------------------------------------------------------------------------
struct alignas(16) Float4 {
    float x, y, z, w;
};

struct alignas(16) Uint4 {
    uint32_t x, y, z, w;
};

struct alignas(16) Int4 {
    int32_t x, y, z, w;
};

static_assert(sizeof(Float4) == 16 && alignof(Float4) == 16, "Float4 must be 16-byte aligned");
static_assert(sizeof(Uint4)  == 16 && alignof(Uint4)  == 16, "Uint4 must be 16-byte aligned");
static_assert(sizeof(Int4)   == 16 && alignof(Int4)   == 16, "Int4 must be 16-byte aligned");

// ---------------------------------------------------------------------------
// Per-scene opt-in FeatureFlags bitmask (zero overhead when bit is 0)
// Matches hub/INTERFACES/soft_matter_core_contract.md v0.1
// ---------------------------------------------------------------------------
enum FeatureFlag : uint32_t {
    FEAT_NONE             = 0u,
    FEAT_FLUID_SPH        = 1u << 0,   // Wendland C2/C4 SPH pressure, viscosity, gravity, boundaries
    FEAT_NON_NEWTONIAN    = 1u << 1,   // Shear-rate dependent viscosity mu(gamma_dot)
    FEAT_SURFACE_TENSION  = 1u << 2,   // Akinci pairwise cohesion + boundary wetting/adhesion
    FEAT_CONTACT_FRICTION = 1u << 3,   // Adhesion/non-adhesion matrix + Coulomb stiction/sliding friction
    FEAT_FIBROUS_SOLIDS   = 1u << 4,   // Anisotropic nonlinear J-curve & hyper-elastic bonds
    FEAT_PERMANENT_DEFORM = 1u << 5,   // Visco-plasticity, brittle cracking, ductile tearing, cutting
    FEAT_SOURCES_SINKS    = 1u << 6,   // Particle emitters (taps/nozzles) & sinks/drains
    FEAT_STATE_DIFFUSION  = 1u << 7,   // Multi-channel hidden-state diffusion (heat, moisture, solvent, morphogens)
    FEAT_PHASE_CHANGE     = 1u << 8,   // Melting, freezing/setting/curing, boiling, condensation
    FEAT_ACTIVE_BEHAVIOUR = 1u << 9,   // Active muscle/actuator contraction & chemical reactions (burning, cooking)
    // Reserved Phase 3 & Phase 8 hooks (literature pending):
    FEAT_ELLIPSOIDAL      = 1u << 10,  // Oriented ellipsoidal particles for thin structures
    FEAT_SURFEL_COUPLING  = 1u << 11,  // Bidirectional SLAM surfel <-> particle coupling
    FEAT_MULTI_RES        = 1u << 12,  // Multi-resolution smoothed particles (split/merge + foveation)
    FEAT_MULTI_GPU        = 1u << 13,  // Multi-GPU spatial partitioning & dynamic load balancing
};

// ---------------------------------------------------------------------------
// Particle status flags (stored in mat_body_flags[i].w)
// ---------------------------------------------------------------------------
enum ParticleFlag : uint32_t {
    PFLAG_NONE              = 0u,
    PFLAG_ACTIVE            = 1u << 0,
    PFLAG_FIXED             = 1u << 1,  // Kinematic / clamped boundary particle
    PFLAG_FRACTURED_SURFACE = 1u << 2,  // Exposed by brittle crack -> non-adhering
    PFLAG_CUT_SURFACE       = 1u << 3,  // Exposed by cutting blade -> non-adhering
    PFLAG_HALO              = 1u << 4,  // Reserved Phase 8 multi-GPU ghost particle
    PFLAG_SENSOR            = 1u << 5,  // Tactile / somatosensory readout particle
    PFLAG_FLUID_PHASE       = 1u << 6,  // Currently behaving as liquid
    PFLAG_GAS_PHASE         = 1u << 7,  // Currently behaving as gas / vapour
    PFLAG_BURNING           = 1u << 8,  // Active exothermic combustion
    PFLAG_COOKED            = 1u << 9,  // Thermally denatured / set
    PFLAG_THIN_STRUCTURE    = 1u << 10, // Authored ellipsoidal thin sheet/membrane (advects orientation by vorticity)
    PFLAG_SURFACE_PARTICLE  = 1u << 11, // Tagged near-surface particle (Yu & Turk 2013) -> emits predicted surfel
};

// Phase 3 multi-resolution per-particle metadata packing (fits inside resolution_level[i])
SM_HD inline uint32_t pack_res_meta(uint32_t level, uint32_t cooldown = 0u, uint32_t blend = 0u) {
    return (level & 0xFFu) | ((cooldown & 0xFFFFu) << 8) | ((blend & 0xFFu) << 24);
}
SM_HD inline uint32_t res_get_level(uint32_t m)    { return m & 0xFFu; }
SM_HD inline uint32_t res_get_cooldown(uint32_t m) { return (m >> 8) & 0xFFFFu; }
SM_HD inline uint32_t res_get_blend(uint32_t m)    { return (m >> 24) & 0xFFu; }

// Phase 3 Surfel status flags (SurfelDesc::meta.z)
enum SurfelFlag : uint32_t {
    SFLAG_NONE      = 0u,
    SFLAG_ACTIVE    = 1u << 0,
    SFLAG_STATIC    = 1u << 1,  // Static SLAM scene surfel boundary
    SFLAG_KINEMATIC = 1u << 2,  // Moving rigid object surfel (uses vel_conf.xyz)
    SFLAG_OBSERVED  = 1u << 3,  // From camera/SLAM depth observation
    SFLAG_PREDICTED = 1u << 4,  // Forward-predicted from SPMP surface particle
};

// Phase 3 configuration sub-flags (SimParams::p3_counts.w)
enum Phase3SubFlag : uint32_t {
    P3FLAG_NONE             = 0u,
    P3FLAG_AUTO_PCA_ANISO   = 1u << 0,  // Compute Yu-Turk WPCA ellipsoids on free-surface particles
    P3FLAG_ENABLE_ADAPT     = 1u << 1,  // Enable dynamic multi-res split/merge adaptation
};

// ---------------------------------------------------------------------------
// Bond constitutive type (low 8 bits of bond_type_flags) & flags (upper bits)
// ---------------------------------------------------------------------------
enum BondType : uint32_t {
    BOND_ISOTROPIC_ELASTIC = 0u,  // Tension + compression linear/Hookean (bone, PLA, cartilage, rigid)
    BOND_FIBRE_J_CURVE     = 1u,  // Tension-only nonlinear toe + stiff linear (collagen, tendon, PA66, Kevlar)
    BOND_HYPERELASTIC_GEL  = 2u,  // Large-strain elastomer/SEBS matrix (up to 1000% tensile/shear strain)
    BOND_ACTIVE_MUSCLE     = 3u,  // Hill-type active contractile fibre (slack when passive)
    BOND_VISCOPLASTIC      = 4u,  // Elasto-viscoplastic bond (yield -> permanent rest-length flow)
    BOND_BRITTLE           = 5u,  // Stiff elastic bond -> abrupt fracture + PFLAG_FRACTURED_SURFACE
    BOND_DUCTILE_FIBRE     = 6u,  // Progressive damage D in [0,1] -> ductile/fibrous tearing
};

enum BondFlag : uint32_t {
    BFLAG_TYPE_MASK = 0x000000FFu,
    BFLAG_INTACT    = 1u << 8,
    BFLAG_YIELDED   = 1u << 9,
    BFLAG_BROKEN    = 1u << 10,
    BFLAG_CUT       = 1u << 11,
};

SM_HD inline uint32_t make_bond_type_flags(uint32_t type, uint32_t flags = BFLAG_INTACT) {
    return (type & BFLAG_TYPE_MASK) | (flags & ~BFLAG_TYPE_MASK);
}

SM_HD inline uint32_t get_bond_type(uint32_t tf) {
    return tf & BFLAG_TYPE_MASK;
}

// ---------------------------------------------------------------------------
// Kernel choice
// ---------------------------------------------------------------------------
enum SphKernelType : uint32_t {
    KERNEL_WENDLAND_C2 = 0u,
    KERNEL_WENDLAND_C4 = 1u,
};

// ---------------------------------------------------------------------------
// Hidden state channel indices (FEAT_STATE_DIFFUSION)
// ---------------------------------------------------------------------------
enum StateChannel : uint32_t {
    CHAN_TEMPERATURE = 0u,  // K
    CHAN_MOISTURE    = 1u,  // dimensionless water content [0, 1]
    CHAN_SOLVENT     = 2u,  // dimensionless concentration [0, 1]
};

// ---------------------------------------------------------------------------
// MaterialClass (std140/std430 aligned POD, 160 bytes = 10 x 16 bytes)
// All values in strict SI units!
// ---------------------------------------------------------------------------
struct alignas(16) MaterialClass {
    // Block 0: Core fluid / EOS
    float rest_density;        // kg / m^3 (e.g. 1000 for water)
    float viscosity;           // Pa*s     (e.g. 0.001 for water)
    float eos_stiffness;       // Pa       (Tait B = rho0 * c_s^2 / gamma)
    float eos_gamma;           // dimensionless (7.0 for weakly-compressible water, 1.0 linear)

    // Block 1: Surface tension & non-Newtonian (Cross / Herschel-Bulkley)
    float surface_tension;     // N / m    (Akinci cohesion strength)
    float wall_adhesion;       // N / m    (boundary wetting strength)
    float visc_min;            // Pa*s     (high-shear limit for shear-thinning)
    float visc_max;            // Pa*s     (zero-shear viscosity)

    // Block 2: Shear-thinning & Coulomb friction
    float shear_thin_k;        // s        (Cross time constant or yield-stress proxy)
    float shear_thin_n;        // dimensionless (power-law exponent, <1 shear-thinning, 1 Newtonian)
    float friction_static;     // dimensionless mu_s (0.001-0.04 synovial, 0.5-1.0 skin)
    float friction_dynamic;    // dimensionless mu_d

    // Block 3: Adhesion mask (64-bit bitmask of MaterialClass IDs allowed to bond/adhere) + contact
    uint32_t adhesion_mask_lo; // classes 0..31
    uint32_t adhesion_mask_hi; // classes 32..63
    float contact_stiffness;   // N / m    (penalty repulsion between non-adhering bodies)
    float contact_damping;     // N*s / m

    // Block 4: Solid mechanics & permanent deformation
    float youngs_modulus;      // Pa       (reference elastic modulus)
    float yield_strain;        // dimensionless (plastic yield strain epsilon_y)
    float fracture_strain;     // dimensionless (rupture strain epsilon_max)
    float plastic_flow_rate;   // 1 / s    (viscoplastic relaxation rate)

    // Block 5: Nonlinear fibres & hyper-elasticity
    float toe_strain;          // dimensionless (J-curve toe-to-linear transition strain)
    float toe_stiffness_ratio; // dimensionless (k_toe / k_linear, e.g. 0.05)
    float hyperelastic_c1;     // dimensionless (strain-stiffening / Neo-Hookean parameter)
    float max_active_stress;   // Pa       (Hill-type muscle MVC, e.g. 200e3 Pa)

    // Block 6: Thermal & hidden-state diffusion
    float specific_heat;       // J / (kg*K)
    float thermal_conductivity;// W / (m*K)
    float moisture_diffusivity;// m^2 / s
    float ambient_exchange;    // 1 / s    (convective coupling to ambient temperature/humidity)

    // Block 7: Phase change (melting, freezing/setting, boiling, condensation)
    float melt_temp;           // K        (solid <-> liquid transition, e.g. 273.15 ice, 333.15 PCL)
    float boil_temp;           // K        (liquid <-> gas transition, e.g. 373.15 water)
    float latent_fusion;       // J / kg   (enthalpy of fusion)
    float latent_vaporization; // J / kg   (enthalpy of vaporization)

    // Block 8: Active chemical / thermochemical reactions (burning, cooking)
    float ignition_temp;       // K        (burning onset temperature)
    float combustion_heat;     // J / kg   (exothermic heat release)
    float cook_temp;           // K        (denaturation / cooking onset temperature)
    float reaction_rate;       // 1 / s    (characteristic reaction speed)

    // Block 9: Optical BRDF baseline (SPMP vision bridge)
    float albedo_r;            // [0, 1]
    float albedo_g;            // [0, 1]
    float albedo_b;            // [0, 1]
    float roughness;           // [0, 1]
};

static_assert(sizeof(MaterialClass) == 160 && alignof(MaterialClass) == 16,
              "MaterialClass must be 160 bytes and 16-byte aligned");

// Default sensible material factory helpers
inline MaterialClass make_default_water() {
    MaterialClass m{};
    m.rest_density        = 1000.0f;
    m.viscosity           = 0.001f;
    m.eos_stiffness       = 2.0e4f;   // c_s ~ 11.8 m/s for gamma=7 (tunable per scene)
    m.eos_gamma           = 7.0f;
    m.surface_tension     = 0.0728f;
    m.wall_adhesion       = 0.0f;
    m.visc_min            = 0.001f;
    m.visc_max            = 0.001f;
    m.shear_thin_k        = 0.0f;
    m.shear_thin_n        = 1.0f;
    m.friction_static     = 0.0f;
    m.friction_dynamic    = 0.0f;
    m.adhesion_mask_lo    = 0u;
    m.adhesion_mask_hi    = 0u;
    m.contact_stiffness   = 1.0e4f;
    m.contact_damping     = 10.0f;
    m.youngs_modulus      = 0.0f;
    m.yield_strain        = 0.0f;
    m.fracture_strain     = 0.0f;
    m.plastic_flow_rate   = 0.0f;
    m.toe_strain          = 0.02f;
    m.toe_stiffness_ratio = 0.1f;
    m.hyperelastic_c1     = 1.0f;
    m.max_active_stress   = 0.0f;
    m.specific_heat       = 4184.0f;
    m.thermal_conductivity= 0.60f;
    m.moisture_diffusivity= 1.0e-5f;
    m.ambient_exchange    = 0.0f;
    m.melt_temp           = 273.15f;
    m.boil_temp           = 373.15f;
    m.latent_fusion       = 3.34e5f;
    m.latent_vaporization = 2.26e6f;
    m.ignition_temp       = 1.0e9f;
    m.combustion_heat     = 0.0f;
    m.cook_temp           = 1.0e9f;
    m.reaction_rate       = 0.0f;
    m.albedo_r            = 0.15f;
    m.albedo_g            = 0.45f;
    m.albedo_b            = 0.85f;
    m.roughness           = 0.05f;
    return m;
}

inline MaterialClass make_default_solid(float density, float youngs_mod, float mu_s = 0.3f, float mu_d = 0.25f) {
    MaterialClass m = make_default_water();
    m.rest_density        = density;
    m.viscosity           = 0.05f;
    m.eos_stiffness       = 5.0e4f;
    m.eos_gamma           = 1.0f;
    m.surface_tension     = 0.0f;
    m.friction_static     = mu_s;
    m.friction_dynamic    = mu_d;
    m.youngs_modulus      = youngs_mod;
    m.yield_strain        = 0.05f;
    m.fracture_strain     = 0.20f;
    m.plastic_flow_rate   = 0.0f;
    m.specific_heat       = 1500.0f;
    m.thermal_conductivity= 0.25f;
    m.albedo_r            = 0.75f;
    m.albedo_g            = 0.70f;
    m.albedo_b            = 0.65f;
    m.roughness           = 0.6f;
    return m;
}

// ---------------------------------------------------------------------------
// Sources & Sinks descriptors (FEAT_SOURCES_SINKS), 16-byte aligned
// ---------------------------------------------------------------------------
struct alignas(16) EmitterDesc {
    Float4 pos_radius;        // (x, y, z, disk_radius_m)
    Float4 vel_rate;          // (vx, vy, vz, particles_per_second)
    Float4 dir_temp;          // (nx, ny, nz, initial_temperature_K)
    Uint4  mat_body_active;   // (material_id, body_id, enabled (0/1), surface_id)
    Float4 mass_h_moist_acc;  // (particle_mass, particle_h, initial_moisture, accumulator_pad)
};

struct alignas(16) SinkDesc {
    Float4 box_min;           // (xmin, ymin, zmin, 0)
    Float4 box_max;           // (xmax, ymax, zmax, 0)
    Uint4  flags_pad;         // (enabled (0/1), mat_filter (INVALID_INDEX=all), 0, 0)
};

// ---------------------------------------------------------------------------
// Kinematic cutting blade descriptor (FEAT_PERMANENT_DEFORM)
// ---------------------------------------------------------------------------
struct alignas(16) CuttingBladeDesc {
    Float4 p0;                // segment start (x, y, z, active_flag_f)
    Float4 p1;                // segment end   (x, y, z, cut_radius)
    Float4 prev_p0;           // previous step p0 (for swept-quad intersection)
    Float4 prev_p1;           // previous step p1
    Float4 reaction_force;    // accumulated force (fx, fy, fz, bonds_cut_count_f)
};

// ---------------------------------------------------------------------------
// Phase 3: Portable 2D Elliptical Gaussian Surfel (SLAM <-> SPMP Bridge)
// Matches S3LAM (2025) & WebGPU Surfel GI (2026); 80 bytes, std140/std430 safe.
// ---------------------------------------------------------------------------
struct alignas(16) SurfelDesc {
    Float4 pos_radius;        // (px, py, pz, r_major [m])
    Float4 normal_minor;      // (nx, ny, nz, r_minor [m])  unit normal + minor radius
    Float4 vel_conf;          // (vx, vy, vz, confidence [0..1])
    Float4 albedo_rough;      // (albedo_r, albedo_g, albedo_b, roughness)
    Uint4  meta;              // (object_id, material_id, SurfelFlag, bound_particle_id)
};

static_assert(sizeof(SurfelDesc) == 80 && alignof(SurfelDesc) == 16,
              "SurfelDesc must be 80 bytes and 16-byte aligned");

// ---------------------------------------------------------------------------
// Phase 3: Dynamic Multi-Resolution Foveation ROI (Winchenbach 2020 / Xu 2025)
// Linear-in-volume smooth sizing from inner_radius (h_min) to outer_radius (h_max).
// ---------------------------------------------------------------------------
struct alignas(16) FoveationDesc {
    Float4 center_r_in;       // (cx, cy, cz, inner_radius [m])
    Float4 r_out_h_range;     // (outer_radius [m], h_min [m], h_max [m], enabled_f)
    Float4 vel_mode;          // (vx, vy, vz [m/s], mode_f [0=sphere])
};

static_assert(sizeof(FoveationDesc) == 48 && alignof(FoveationDesc) == 16,
              "FoveationDesc must be 48 bytes and 16-byte aligned");

// ---------------------------------------------------------------------------
// Simulation Uniform Parameters (UBO / std140-std430 compatible POD)
// ---------------------------------------------------------------------------
struct alignas(16) SimParams {
    // Domain & Spatial Grid
    Float4 domain_min;        // (xmin, ymin, zmin, 0) [m]
    Float4 domain_max;        // (xmax, ymax, zmax, 0) [m]
    Float4 gravity_dt;        // (gx, gy, gz, dt) [m/s^2, s]
    Float4 cell_size_h;       // (cell_size, inv_cell_size, default_h, kernel_type_f)
    Int4   grid_res;          // (nx, ny, nz, total_cells)

    // Counts & FeatureFlags
    Uint4  counts;            // (active_count, max_particles, max_bonds_per_particle, num_state_channels)
    Uint4  features;          // (feature_flags, num_materials, num_emitters, num_sinks)

    // Boundaries & safety diagnostics
    Float4 boundary_params;   // (wall_stiffness [N/m], wall_damping [N*s/m], wall_friction_mu, restitution)
    Float4 ambient_params;    // (ambient_temp_K, ambient_moisture, cfl_factor, xsph_eps)
    Float4 limits_time;       // (max_accel_diag [0=off], max_vel_diag [0=off], sim_time_s, step_index_f)

    // Phase 3: Surfels, Ellipsoids & Multi-Resolution Foveation
    Uint4  p3_counts;         // (num_surfels, num_foveation_rois, adapt_cooldown_steps, p3_subflags)
    Float4 p3_multi_res;      // (h_min [m], h_max [m], split_mass_ratio, merge_mass_ratio)
};

static_assert(sizeof(SimParams) == 192 && alignof(SimParams) == 16,
              "SimParams must be 192 bytes and 16-byte aligned");

// ---------------------------------------------------------------------------
// Material Palette UBO container
// ---------------------------------------------------------------------------
struct alignas(16) MaterialPalette {
    MaterialClass mats[MAX_MATERIALS];
    uint32_t count = 0;
    uint32_t pad[3] = {0, 0, 0};
};

} // namespace sm
