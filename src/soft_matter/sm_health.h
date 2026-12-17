#pragma once

#include "sm_solver.h"
#include <cstdint>
#include <string>
#include <vector>

namespace sm {

// ---------------------------------------------------------------------------
// Reference 3D bond triad (p0, p1, p2, p3) captured at t = 0 to track
// local solid volume Jacobian J = V / V0 and orientation inversion (tangling).
// Stored by persistent particle_id so it survives spatial counting sorts!
// ---------------------------------------------------------------------------
struct RefBondTriad {
    uint32_t pid0;
    uint32_t pid1;
    uint32_t pid2;
    uint32_t pid3;
    float    ref_signed_vol; // (e1 x e2) . e3 at t = 0
};

// ---------------------------------------------------------------------------
// Configurable thresholds for the 3 physical health detectors
// ---------------------------------------------------------------------------
struct HealthThresholds {
    // (1) Numerical instability
    float max_speed_m_s          = 25.0f;    // runaway speed threshold [m/s]
    float max_accel_m_s2         = 5.0e5f;   // runaway acceleration threshold [m/s^2]
    float max_cfl_ratio          = 2.5f;     // dt / cfl_dt safety ceiling (<= 0 disables)
    float domain_escape_margin   = 2.0f;     // multiple of h outside domain_min/max

    // (2) Volume collapse of weakly compressible solids & liquids
    float min_nn_ratio           = 0.35f;    // min nearest-neighbor distance / dx_ref
    float min_median_nn_ratio    = 0.65f;    // median nearest-neighbor distance / dx_ref
    float max_density_ratio      = 1.35f;    // max(rho / rho_0) for weakly compressible phases
    float min_triad_vol_ratio    = 0.20f;    // min solid triad Jacobian V / V0
    bool  check_density_collapse = true;
    bool  check_nn_collapse      = true;
    bool  check_triad_collapse   = true;

    // (3) Bond tangling & inversion
    float min_bond_len_ratio     = 0.25f;    // min intact bond L / L0
    float max_bond_len_ratio     = 2.50f;    // max intact bond L / L0 (ignored for HYPERELASTIC_GEL)
    float bond_crossing_ratio    = 0.12f;    // non-adjacent intact bonds closer than ratio * dx_ref
    bool  check_bond_inversion   = true;
    bool  check_bond_crossing    = true;

    // Performance caps for multi-million-particle large-scale runs (0 = full exact scan)
    uint32_t max_nn_samples      = 0;        // >0: strided O(N) spatial-hash NN check over up to M particles
    uint32_t max_crossing_bonds  = 0;        // >0: check bond crossings on up to M strided bonds
};

// ---------------------------------------------------------------------------
// Detailed health report across all 3 failure categories
// ---------------------------------------------------------------------------
struct HealthReport {
    // Overall pass/fail flags
    bool healthy() const {
        return !has_instability && !has_volume_collapse && !has_bond_tangling;
    }
    bool has_instability     = false;
    bool has_volume_collapse = false;
    bool has_bond_tangling   = false;

    // (1) Numerical instability details
    uint32_t nan_inf_count        = 0;
    uint32_t escaped_domain_count = 0;
    float    max_speed            = 0.0f;
    float    max_accel            = 0.0f;
    float    cfl_ratio            = 0.0f;

    // (2) Volume collapse details
    float    dx_ref               = 0.0f;
    float    min_nn_ratio         = 1.0f;
    float    median_nn_ratio      = 1.0f;
    uint32_t collapsed_nn_count   = 0;
    float    max_density_ratio    = 1.0f;
    uint32_t overcompressed_count = 0;
    float    min_triad_vol_ratio  = 1.0f;
    uint32_t collapsed_triads     = 0;

    // (3) Bond tangling & inversion details
    uint32_t total_ref_triads     = 0;
    uint32_t intact_ref_triads    = 0;
    uint32_t inverted_triads      = 0;
    float    min_bond_len_ratio   = 1.0f;
    float    max_bond_len_ratio   = 1.0f;
    uint32_t collapsed_bonds      = 0;
    uint32_t overstretched_bonds  = 0;
    uint32_t crossed_bond_pairs   = 0;

    std::string summary() const;
};

// ---------------------------------------------------------------------------
// Stateful HealthMonitor: call capture_reference(solver) after scene init,
// then check(solver, dt, thresholds) at any step or frame!
// ---------------------------------------------------------------------------
class HealthMonitor {
public:
    void capture_reference(const SoftMatterSolver& solver,
                           float explicit_dx_ref = 0.0f,
                           uint32_t max_ref_triads = 0);

    HealthReport check(const SoftMatterSolver& solver,
                       float dt = 0.0f,
                       const HealthThresholds& thresh = HealthThresholds{}) const;

    float dx_ref() const { return dx_ref_; }
    size_t num_ref_triads() const { return ref_triads_.size(); }

private:
    float                     dx_ref_ = 0.0f;
    std::vector<RefBondTriad> ref_triads_;
};

} // namespace sm
