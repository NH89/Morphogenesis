#pragma once

#include "sm_buffers.h"
#include <memory>
#include <string>

namespace sm {

enum class Backend {
    CPU_REF,
    CUDA,
};

struct SolverConfig {
    Backend  backend                = Backend::CPU_REF;
    uint32_t max_particles          = 65536;
    uint32_t max_bonds_per_particle = DEFAULT_BONDS_PER_PART;
    uint32_t feature_flags          = FEAT_FLUID_SPH;
    uint32_t num_state_channels     = 2;
    Float4   domain_min             = {0.0f, 0.0f, 0.0f, 0.0f};
    Float4   domain_max             = {0.2f, 0.2f, 0.2f, 0.0f};
    Float4   gravity                = {0.0f, -9.80665f, 0.0f, 0.0f};
    float    smoothing_radius       = 0.01f;   // h [m] (h_min when FEAT_MULTI_RES enabled)
    float    smoothing_radius_max   = 0.0f;    // h_max [m] for FEAT_MULTI_RES (0 => 2*h)
    uint32_t kernel_type            = KERNEL_WENDLAND_C2;
    float    wall_stiffness         = 2.0e3f;  // N/m
    float    wall_damping           = 0.5f;    // N*s/m
    float    wall_friction_mu       = 0.0f;
    float    restitution            = 0.2f;
    float    ambient_temp_K         = 293.15f;
    float    ambient_moisture       = 0.3f;
    float    cfl_factor             = 0.25f;
    float    xsph_eps               = 0.05f;
    float    max_accel_diag         = 0.0f;    // 0 = unclamped (no silent physics distortion)
    float    max_vel_diag           = 0.0f;

    // Phase 3 opt-in tuning (ignored when corresponding FeatureFlag is 0)
    bool     auto_pca_anisotropy    = true;    // Yu-Turk WPCA ellipsoids on free-surface particles
    bool     enable_multi_res_adapt = true;    // Dynamic split/merge adaptation under FEAT_MULTI_RES
    uint32_t adapt_cooldown_steps   = 12;      // Xu (2025) wake/anti-flicker cooldown
    float    split_mass_ratio       = 1.75f;   // Split fluid particle if m_i > ratio * m_target
    float    merge_mass_ratio       = 0.60f;   // Merge fluid pair if both m < ratio * m_target
    uint32_t max_surfels            = 65536;   // Device surfel capacity for FEAT_SURFEL_COUPLING
};

// Opaque CUDA implementation state (defined in sm_cuda.cu)
struct CudaSolverState;

class SoftMatterSolver {
public:
    SoftMatterSolver();
    ~SoftMatterSolver();

    SoftMatterSolver(const SoftMatterSolver&) = delete;
    SoftMatterSolver& operator=(const SoftMatterSolver&) = delete;

    // Initialize solver, spatial grid, and opt-in buffers
    bool init(const SolverConfig& cfg, const MaterialPalette& palette);

    // Scene construction helpers (call on host before upload_to_device())
    uint32_t add_particle(float x, float y, float z,
                          float vx, float vy, float vz,
                          float mass, float h,
                          uint32_t material_id,
                          uint32_t body_id = 0,
                          uint32_t surface_id = 0,
                          uint32_t flags = PFLAG_ACTIVE);

    // Add a symmetric pair of bond slots (i -> j AND j -> i) so computeForce is 100% gather-only!
    bool add_symmetric_bond(uint32_t idx_i, uint32_t idx_j,
                            float rest_len, float stiffness,
                            float limit_strain, float damping,
                            uint32_t bond_type, uint32_t bond_flags = BFLAG_INTACT);

    // Set hidden state value on particle i for channel c (requires FEAT_STATE_DIFFUSION)
    void set_state_channel(uint32_t idx, uint32_t channel, float value);
    float get_state_channel(uint32_t idx, uint32_t channel) const;

    // Set opt-in emitters / sinks / cutting blade / active muscle signal
    uint32_t add_emitter(const EmitterDesc& e);
    uint32_t add_sink(const SinkDesc& s);
    void set_cutting_blade(const CuttingBladeDesc& blade);
    CuttingBladeDesc get_cutting_blade() const { return blade_; }
    void set_body_activation(uint32_t body_id, float activation);
    void set_particle_activation(uint32_t idx, float activation);
    void set_particle_fixed_pos(uint32_t idx, float x, float y, float z, float vx = 0.0f, float vy = 0.0f, float vz = 0.0f);

    // Phase 3: Ellipsoidal particles, SLAM surfel coupling & multi-resolution foveation
    void set_particle_ellipsoid(uint32_t idx, const Float4& quat, const Float4& semi_axes, bool mark_thin = true);
    uint32_t add_surfel(const SurfelDesc& s);
    void set_surfels(const std::vector<SurfelDesc>& surfels);
    std::vector<SurfelDesc> extract_surface_surfels() const;
    uint32_t add_foveation_roi(const FoveationDesc& roi);
    void set_foveation_roi(uint32_t roi_id, const FoveationDesc& roi);
    void clear_foveation_rois();

    // Explicit host <-> device transfer (no-op for CPU_REF)
    bool upload_to_device();
    bool download_to_host();

    // Advance physics by one step of size dt [s]
    void step(float dt);

    // Advance by one CFL-safe adaptive step (clamped to [dt_min, dt_max]), returning actual dt
    float step_adaptive(float dt_min = 1e-6f, float dt_max = 1e-3f);

    // Compute CFL timestep bound from current host state
    float compute_cfl_dt() const;

    // Compute aggregate physical statistics & Phase 3 SPMP telemetry from current host state
    SoftMatterStats compute_stats() const;
    SpmpTelemetry   compute_spmp_telemetry() const;

    // Exact GPU VRAM budget calculation (including double-buffered ping-pong arrays & grid)
    static size_t bytes_per_particle_gpu(uint32_t feature_flags,
                                         uint32_t max_bonds_per_particle = DEFAULT_BONDS_PER_PART,
                                         uint32_t num_state_channels = 2);
    static size_t estimate_device_bytes(uint32_t max_particles,
                                        uint32_t total_cells,
                                        uint32_t feature_flags,
                                        uint32_t max_bonds_per_particle = DEFAULT_BONDS_PER_PART,
                                        uint32_t num_state_channels = 2);

    // Write ASCII VTK XML PolyData (.vtp) with zero VTK library dependency
    bool export_vtp(const std::string& path) const;
    bool export_surfels_vtp(const std::string& path, const std::vector<SurfelDesc>& surfels) const;

    // Golden snapshot export/verify for OpenCL / Vulkan Compute --parity handoff
    bool export_golden_snapshot(const std::string& path) const;
    static ParityReport verify_golden_snapshot(const std::string& path,
                                               const SoftMatterHostBuffers& test,
                                               float rel_tol = 1e-4f,
                                               float abs_tol = 1e-5f);

    // Clone current host state into another solver (for SPMP batched hypothesis rollouts)
    bool clone_state_to(SoftMatterSolver& dst, Backend dst_backend, const MaterialPalette* override_palette = nullptr) const;

    // Accessors
    Backend backend() const { return cfg_.backend; }
    const SimParams& params() const { return params_; }
    const MaterialPalette& palette() const { return palette_; }
    SoftMatterHostBuffers& host() { return host_; }
    const SoftMatterHostBuffers& host() const { return host_; }
    uint32_t active_count() const { return host_.active_count; }

private:
    // CPU reference sub-passes
    void cpu_sources_and_sinks(float dt);
    void cpu_spatial_sort();
    void cpu_bin_surfels();
    void cpu_density_pressure_normals();
    void cpu_ellipsoidal_anisotropy(float dt);
    void cpu_state_diffusion(float dt);
    void cpu_phase_and_reactions(float dt);
    void cpu_compute_forces(float dt);
    void cpu_apply_cutting();
    void cpu_integrate(float dt);
    void cpu_multi_res_adapt(float dt);

    // CUDA dispatch wrappers (implemented in sm_cuda.cu)
    bool cuda_init();
    void cuda_destroy();
    bool cuda_upload();
    bool cuda_download();
    void cuda_step(float dt);

    SolverConfig                  cfg_{};
    SimParams                     params_{};
    MaterialPalette               palette_{};
    SoftMatterHostBuffers         host_{};

    EmitterDesc                   emitters_[MAX_EMITTERS]{};
    SinkDesc                      sinks_[MAX_SINKS]{};
    FoveationDesc                 foveation_rois_[MAX_FOVEATION_ROIS]{};
    float                         emitter_accum_[MAX_EMITTERS]{};
    uint32_t                      emitter_sample_seq_[MAX_EMITTERS]{};
    CuttingBladeDesc              blade_{};

    // Cumulative open-boundary & multi-res counters
    double                        emitted_mass_kg_ = 0.0;
    double                        sunk_mass_kg_    = 0.0;
    uint64_t                      emitted_count_   = 0;
    uint64_t                      sunk_count_      = 0;
    uint64_t                      total_splits_    = 0;
    uint64_t                      total_merges_    = 0;
    uint32_t                      next_particle_id_= 0;

    CudaSolverState*              cuda_ = nullptr;
};

// ---------------------------------------------------------------------------
// Phase 3: Batched SPMP Multi-Hypothesis Forward Rollout Runner
// Clones a base state across B parameter hypotheses (e.g. friction, stiffness,
// viscosity), steps each forward, and scores predicted surfels/positions against
// target observations.
// ---------------------------------------------------------------------------
struct RolloutHypothesis {
    std::string     label;
    MaterialPalette palette{};
    Float4          gravity_override = {0, 0, 0, 0}; // w > 0.5 activates override
};

struct RolloutResult {
    std::string             label;
    float                   surfel_chamfer_m = 0.0f;
    float                   com_error_m      = 0.0f;
    SpmpTelemetry           telemetry{};
    std::vector<SurfelDesc> predicted_surfels;
};

std::vector<RolloutResult> run_batched_rollouts(
    const SoftMatterSolver& base_state,
    const std::vector<RolloutHypothesis>& hypotheses,
    const std::vector<SurfelDesc>& observed_surfels,
    int num_steps,
    float dt,
    Backend backend = Backend::CUDA);

// Compare two SoftMatterHostBuffers by matching persistent particle_id[]
// (handles arbitrary intra-cell ordering differences between CPU and GPU!).
ParityReport compare_parity(const SoftMatterHostBuffers& ref,
                            const SoftMatterHostBuffers& test,
                            float rel_tol = 1e-4f,
                            float abs_tol = 1e-5f);

} // namespace sm
