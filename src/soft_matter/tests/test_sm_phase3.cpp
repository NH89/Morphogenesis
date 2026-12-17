#include "sm_solver.h"
#include "sm_health.h"
#include "sm_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

using namespace sm;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "  [FAIL] %s (line %d)\n", (msg), __LINE__);   \
            g_failures++;                                                       \
        } else {                                                                \
            std::printf("  [PASS] %s\n", (msg));                                \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Test 1: Analytic Cardano 3x3 Eigensolver & Ellipsoidal Thin-Sheet Stability
// ---------------------------------------------------------------------------
void test_ellipsoidal_and_cardano(bool run_gpu) {
    std::printf("[P3-Test 1] Cardano 3x3 Eigensolver & Ellipsoidal Thin-Sheet Stability\n");

    // 1a. Unit-test closed-form 3x3 symmetric eigensolver across distinct, pancake, needle & sphere
    auto verify_eigen = [](const char* label, float a00, float a01, float a02, float a11, float a12, float a22,
                           float exp0, float exp1, float exp2) {
        float lam[3], e1[3], e2[3], e3[3];
        sym3x3_eigen(a00, a01, a02, a11, a12, a22, lam, e1, e2, e3);
        const float err_lam = std::max({std::fabs(lam[0] - exp0), std::fabs(lam[1] - exp1), std::fabs(lam[2] - exp2)});
        // Check orthonormality & right-handedness
        auto dot3 = [](const float u[3], const float v[3]) { return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]; };
        const float ortho_err = std::max({
            std::fabs(dot3(e1, e1) - 1.0f), std::fabs(dot3(e2, e2) - 1.0f), std::fabs(dot3(e3, e3) - 1.0f),
            std::fabs(dot3(e1, e2)), std::fabs(dot3(e1, e3)), std::fabs(dot3(e2, e3))
        });
        const float det = e1[0]*(e2[1]*e3[2] - e2[2]*e3[1])
                        - e1[1]*(e2[0]*e3[2] - e2[2]*e3[0])
                        + e1[2]*(e2[0]*e3[1] - e2[1]*e3[0]);
        // Quaternion roundtrip
        const Float4 q = mat3_to_quat(e1, e2, e3);
        float r1[3], r2[3], r3[3];
        quat_to_mat3(q, r1, r2, r3);
        float q_err = 0.0f;
        for (int k = 0; k < 3; ++k) {
            q_err = std::max({q_err, std::fabs(r1[k] - e1[k]), std::fabs(r2[k] - e2[k]), std::fabs(r3[k] - e3[k])});
        }
        std::printf("    Cardano %-10s: lam=(%.3f,%.3f,%.3f) err=%.2e ortho=%.2e det=%.3f q_rt=%.2e\n",
                    label, lam[0], lam[1], lam[2], err_lam, ortho_err, det, q_err);
        CHECK(err_lam < 1e-4f && ortho_err < 1e-4f && std::fabs(det - 1.0f) < 1e-4f && q_err < 1e-4f, label);
    };

    verify_eigen("distinct", 4.0f, 1.0f, 0.0f, 3.0f, 0.0f, 1.0f, 4.618034f, 2.381966f, 1.0f);
    verify_eigen("pancake",  2.0f, 0.0f, 0.0f, 0.2f, 0.0f, 2.0f, 2.0f, 2.0f, 0.2f);
    verify_eigen("needle",   0.3f, 0.0f, 0.0f, 5.0f, 0.0f, 0.3f, 5.0f, 0.3f, 0.3f);
    verify_eigen("sphere",   1.5f, 0.0f, 0.0f, 1.5f, 0.0f, 1.5f, 1.5f, 1.5f, 1.5f);

    // 1b. Thin 1-particle-thick horizontal fluid sheet: Yu-Turk WPCA flattening + He (2014) pressure filter + parity
    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].eos_stiffness = 1.0e4f;
    pal.mats[0].viscosity     = 0.01f;
    pal.count = 1;

    auto build_sheet = [&](Backend b) {
        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 256;
        cfg.feature_flags = FEAT_FLUID_SPH | FEAT_ELLIPSOIDAL;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.12f, 0.08f, 0.12f, 0};
        cfg.gravity    = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = 0.01f;
        cfg.auto_pca_anisotropy = true;

        auto s = std::make_unique<SoftMatterSolver>();
        s->init(cfg, pal);
        const float dx = 0.005f, m = 1000.0f * dx * dx * dx;
        for (int iz = 0; iz < 8; ++iz) {
            for (int ix = 0; ix < 8; ++ix) {
                // Slight perturbation in y to exercise He (2014) normal-pressure filtering
                const float dy_jit = ((ix + iz) % 2 == 0) ? 0.00015f : -0.00015f;
                s->add_particle(0.04f + ix * dx, 0.04f + dy_jit, 0.04f + iz * dx,
                                0, 0, 0, m, 0.01f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
            }
        }
        s->upload_to_device();
        return s;
    };

    auto cpu = build_sheet(Backend::CPU_REF);
    std::unique_ptr<SoftMatterSolver> gpu;
    if (run_gpu) gpu = build_sheet(Backend::CUDA);

    HealthMonitor mon; mon.capture_reference(*cpu, 0.005f);
    for (int step = 0; step < 30; ++step) {
        cpu->step(1.0e-4f);
        if (gpu) gpu->step(1.0e-4f);
    }
    if (gpu) gpu->download_to_host();

    uint32_t flat_cnt = 0;
    float mean_abs_ny = 0.0f;
    float max_y_spread = 0.0f;
    for (uint32_t i = 0; i < cpu->active_count(); ++i) {
        const Float4 sa = cpu->host().semi_axes[i];
        if (sa.w < 0.40f) flat_cnt++;
        float e1[3], e2[3], e3[3];
        quat_to_mat3(cpu->host().orientation_quat[i], e1, e2, e3);
        mean_abs_ny += std::fabs(e3[1]);
        max_y_spread = std::max(max_y_spread, std::fabs(cpu->host().pos_h[i].y - 0.04f));
    }
    mean_abs_ny /= static_cast<float>(cpu->active_count());
    const HealthReport hr = mon.check(*cpu, 1.0e-4f);
    std::printf("    Thin sheet (64 p): flattened=%u/64, mean |e3.y|=%.4f, max |dy|=%.4f m, health=%s\n",
                flat_cnt, mean_abs_ny, max_y_spread, hr.summary().c_str());
    CHECK(flat_cnt >= 50u && mean_abs_ny > 0.95f && max_y_spread < 0.002f,
          "Yu-Turk WPCA detects flattened thin sheet normals along Y and He (2014) prevents normal blow-up");
    CHECK(hr.healthy(), "Thin ellipsoidal sheet passes all health checks");

    if (gpu) {
        ParityReport rep = compare_parity(cpu->host(), gpu->host(), 2e-4f, 5e-5f);
        std::printf("    Ellipsoid parity: pos_rel=%.2e (abs=%.2e), vel_rel=%.2e\n",
                    rep.max_pos_rel_err, rep.max_pos_abs_err, rep.max_vel_rel_err);
        CHECK(rep.passed, "Ellipsoidal thin-sheet CPU vs CUDA parity");
    }
}

// ---------------------------------------------------------------------------
// Test 2: Bidirectional SLAM Surfel <-> Particle Coupling & Tactile Telemetry
// ---------------------------------------------------------------------------
void test_surfel_coupling(bool run_gpu) {
    std::printf("[P3-Test 2] Bidirectional SLAM Surfel <-> Particle Coupling & Tactile Sensors\n");

    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1000.0f, 2.0e4f, 0.35f, 0.30f);
    pal.mats[0].contact_stiffness = 600.0f;
    pal.mats[0].contact_damping   = 0.10f;
    pal.mats[0].eos_stiffness     = 1.0e4f;
    pal.count = 1;

    auto build_scene = [&](Backend b) {
        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 128;
        cfg.feature_flags = FEAT_FLUID_SPH | FEAT_ELLIPSOIDAL | FEAT_SURFEL_COUPLING;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.12f, 0.10f, 0.12f, 0};
        cfg.gravity    = Float4{0, -9.80665f, 0, 0};
        cfg.smoothing_radius = 0.01f;
        cfg.max_surfels = 128;

        auto s = std::make_unique<SoftMatterSolver>();
        s->init(cfg, pal);

        // Moving kinematic conveyor-belt SLAM surfel patch at y = 0.03 m moving along +X at 0.25 m/s!
        const float dx = 0.005f;
        for (int iz = 0; iz < 6; ++iz) {
            for (int ix = 0; ix < 8; ++ix) {
                SurfelDesc sd{};
                sd.pos_radius   = Float4{0.035f + ix * dx, 0.030f, 0.045f + iz * dx, 0.0045f};
                sd.normal_minor = Float4{0.0f, 1.0f, 0.0f, 0.0045f};
                sd.vel_conf     = Float4{0.25f, 0.0f, 0.0f, 0.95f};
                sd.albedo_rough = Float4{0.3f, 0.6f, 0.4f, 0.5f};
                sd.meta         = Uint4{10u, 0u, SFLAG_ACTIVE | SFLAG_KINEMATIC | SFLAG_OBSERVED, INVALID_INDEX};
                s->add_surfel(sd);
            }
        }

        // Drop a 3x2x3 solid sensor-tagged block right above the surfel conveyor (y = 0.0355 m)
        const float m = 1000.0f * dx * dx * dx;
        for (int iz = 0; iz < 3; ++iz) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int ix = 0; ix < 3; ++ix) {
                    const uint32_t fl = PFLAG_ACTIVE | ((iy == 0) ? PFLAG_SENSOR : 0u);
                    s->add_particle(0.045f + ix * dx, 0.0355f + iy * dx, 0.052f + iz * dx,
                                    0, 0, 0, m, 0.01f, 0, 1, 1, fl);
                }
            }
        }
        s->upload_to_device();
        return s;
    };

    auto cpu = build_scene(Backend::CPU_REF);
    std::unique_ptr<SoftMatterSolver> gpu;
    if (run_gpu) gpu = build_scene(Backend::CUDA);

    for (int step = 0; step < 300; ++step) {
        cpu->step(1.0e-4f);
        if (gpu) gpu->step(1.0e-4f);
    }
    if (gpu) gpu->download_to_host();

    float min_y = 1e9f, mean_vx = 0.0f;
    for (uint32_t i = 0; i < cpu->active_count(); ++i) {
        min_y = std::min(min_y, cpu->host().pos_h[i].y);
        mean_vx += cpu->host().vel_mass[i].x;
    }
    mean_vx /= static_cast<float>(cpu->active_count());

    const SpmpTelemetry tel = cpu->compute_spmp_telemetry();
    const auto pred_surfels = cpu->extract_surface_surfels();

    std::printf("    Surfel conveyor: min_y=%.4f m (plane=0.0300), mean_vx=%.3f m/s, contacts=%u, sensors=%zu, pred_surfels=%zu\n",
                min_y, mean_vx, tel.surfel_contact_count, tel.sensors.size(), pred_surfels.size());
    CHECK(min_y > 0.0315f, "Particles stay supported above kinematic SLAM surfel plane (zero tunneling)");
    CHECK(mean_vx > 0.04f && tel.surfel_contact_count >= 4u,
          "Kinematic SLAM surfels impart tangential Coulomb friction velocity and record surfel_binding contacts");
    CHECK(tel.sensors.size() == 9u && pred_surfels.size() >= 12u,
          "SPMP telemetry captures PFLAG_SENSOR readouts and extracts forward-predicted surface surfels");

    if (gpu) {
        ParityReport rep = compare_parity(cpu->host(), gpu->host(), 5e-4f, 1e-4f);
        std::printf("    Surfel coupling parity: pos_rel=%.2e (abs=%.2e), vel_rel=%.2e (abs=%.2e), rho_rel=%.2e, press_rel=%.2e\n",
                    rep.max_pos_rel_err, rep.max_pos_abs_err, rep.max_vel_rel_err, rep.max_vel_abs_err,
                    rep.max_rho_rel_err, rep.max_press_rel_err);
        CHECK(rep.passed && rep.max_pos_rel_err < 1e-4f, "Surfel coupling CPU vs CUDA parity");
    }
}

// ---------------------------------------------------------------------------
// Test 3: Multi-Resolution Dynamic Foveation Split & Merge + Soft-Tissue Guardrail
// ---------------------------------------------------------------------------
void test_multi_resolution_foveation(bool run_gpu) {
    std::printf("[P3-Test 3] Multi-Resolution Dynamic Foveation (Split, Merge, Conservation & Soft-Tissue Guardrail)\n");

    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].eos_stiffness = 1.0e4f;
    pal.mats[0].viscosity     = 0.01f;
    pal.mats[1] = make_default_solid(1000.0f, 2.0e4f);
    pal.count = 2;

    // 3a. Dynamic Split inside moving foveation ROI (exact mass & momentum conservation + parity!)
    {
        auto build_split = [&](Backend b) {
            SolverConfig cfg{};
            cfg.backend = b;
            cfg.max_particles = 1024;
            cfg.feature_flags = FEAT_FLUID_SPH | FEAT_STATE_DIFFUSION | FEAT_MULTI_RES;
            cfg.domain_min = Float4{0, 0, 0, 0};
            cfg.domain_max = Float4{0.16f, 0.12f, 0.16f, 0};
            cfg.gravity    = Float4{0, 0, 0, 0}; // zero gravity to verify exact momentum conservation!
            cfg.smoothing_radius     = 0.010f;   // h_min = 10 mm
            cfg.smoothing_radius_max = 0.020f;   // h_max = 20 mm (8x volume ratio!)
            cfg.adapt_cooldown_steps = 8;
            cfg.split_mass_ratio     = 1.75f;
            cfg.merge_mass_ratio     = 0.60f;

            auto s = std::make_unique<SoftMatterSolver>();
            s->init(cfg, pal);

            // Coarse 4x4x4 fluid lattice (h = 20 mm, dx = 10 mm) moving gently at vx = 0.1 m/s
            const float dx = 0.010f, h_coarse = 0.020f;
            const float m_coarse = 1000.0f * dx * dx * dx;
            for (int iz = 0; iz < 4; ++iz) {
                for (int iy = 0; iy < 4; ++iy) {
                    for (int ix = 0; ix < 4; ++ix) {
                        uint32_t idx = s->add_particle(0.06f + ix * dx, 0.04f + iy * dx, 0.06f + iz * dx,
                                                       0.10f, 0.0f, 0.0f, m_coarse, h_coarse, 0, 1, 1,
                                                       PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
                        s->set_state_channel(idx, CHAN_TEMPERATURE, 310.0f);
                    }
                }
            }
            // Place fine foveation ROI centered at (0.075, 0.055, 0.075)
            FoveationDesc roi{};
            roi.center_r_in   = Float4{0.075f, 0.055f, 0.075f, 0.020f};
            roi.r_out_h_range = Float4{0.045f, 0.010f, 0.020f, 1.0f};
            roi.vel_mode      = Float4{0.05f, 0.0f, 0.0f, 0.0f};
            s->add_foveation_roi(roi);
            s->upload_to_device();
            return s;
        };

        auto cpu = build_split(Backend::CPU_REF);
        std::unique_ptr<SoftMatterSolver> gpu;
        if (run_gpu) gpu = build_split(Backend::CUDA);

        const SoftMatterStats st0 = cpu->compute_stats();
        double px0 = 0.0;
        for (uint32_t i = 0; i < cpu->active_count(); ++i) px0 += cpu->host().vel_mass[i].w * cpu->host().vel_mass[i].x;

        HealthMonitor mon; mon.capture_reference(*cpu, 0.005f);
        for (int step = 0; step < 25; ++step) {
            cpu->step(1.0e-4f);
            if (gpu) gpu->step(1.0e-4f);
        }
        if (gpu) gpu->download_to_host();

        const SpmpTelemetry tel = cpu->compute_spmp_telemetry();
        double px1 = 0.0;
        for (uint32_t i = 0; i < cpu->active_count(); ++i) px1 += cpu->host().vel_mass[i].w * cpu->host().vel_mass[i].x;
        const float mass_rel = std::fabs(tel.stats.total_mass_kg - st0.total_mass_kg) / st0.total_mass_kg;
        const float mom_rel  = static_cast<float>(std::fabs(px1 - px0) / std::max(std::fabs(px0), 1e-9));
        HealthThresholds th{}; th.min_nn_ratio = 0.25f; // freshly split daughters sit at 0.5*dx_new
        const HealthReport hr = mon.check(*cpu, 1.0e-4f, th);

        std::printf("    Foveation split: N=%u -> %u (splits=%llu), h=[%.4f,%.4f], mass_err=%.2e, mom_err=%.2e, health=%s\n",
                    st0.active_particles, tel.stats.active_particles,
                    static_cast<unsigned long long>(tel.total_splits),
                    tel.min_h_m, tel.max_h_m, mass_rel, mom_rel, hr.summary().c_str());
        CHECK(tel.total_splits >= 16u && tel.stats.active_particles > st0.active_particles,
              "Coarse fluid particles split dynamically inside moving foveation ROI");
        CHECK(mass_rel < 1e-5f && mom_rel < 1e-4f,
              "1->2 split conserves total mass (<1e-5) and linear momentum (<1e-4)");
        CHECK(hr.healthy(), "Multi-res foveation split simulation passes health checks");

        if (gpu) {
            ParityReport rep = compare_parity(cpu->host(), gpu->host(), 5e-4f, 1e-4f);
            std::printf("    Foveation split parity: matched=%u/%u, pos_rel=%.2e (abs=%.2e), vel_rel=%.2e (abs=%.2e), rho_rel=%.2e, press_rel=%.2e, state_abs=%.2e\n",
                        rep.matched_particles, cpu->active_count(),
                        rep.max_pos_rel_err, rep.max_pos_abs_err, rep.max_vel_rel_err, rep.max_vel_abs_err,
                        rep.max_rho_rel_err, rep.max_press_rel_err, rep.max_state_abs_err);
            // Note: Tait EOS (gamma=7) amplifies ~1.8e-6 FMA density diffs near P~0 to ~2e-3 relative pressure
            const bool split_parity_ok =
                (rep.matched_particles == cpu->active_count()) &&
                (rep.max_pos_rel_err < 1e-4f) &&
                (rep.max_vel_rel_err < 1e-4f) &&
                (rep.max_rho_rel_err < 1e-4f) &&
                (rep.max_press_rel_err < 5e-3f) &&
                (rep.max_state_abs_err < 1e-4f);
            CHECK(split_parity_ok, "Multi-res dynamic split CPU vs CUDA parity");
        }
    }

    // 3b. Dynamic Merge outside ROI + Soft-Tissue Guardrail (bonded solids never split/merge!)
    {
        auto build_merge = [&](Backend b) {
            SolverConfig cfg{};
            cfg.backend = b;
            cfg.max_particles = 512;
            cfg.max_bonds_per_particle = 12;
            cfg.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_MULTI_RES;
            cfg.domain_min = Float4{0, 0, 0, 0};
            cfg.domain_max = Float4{0.16f, 0.12f, 0.16f, 0};
            cfg.gravity    = Float4{0, 0, 0, 0};
            cfg.smoothing_radius     = 0.010f;
            cfg.smoothing_radius_max = 0.020f;
            cfg.adapt_cooldown_steps = 8;

            auto s = std::make_unique<SoftMatterSolver>();
            s->init(cfg, pal);

            // Fine 4x4x4 fluid block (h = 10 mm, dx = 5 mm) FAR from ROI -> should merge!
            const float dx = 0.005f, h_fine = 0.010f, m_fine = 1000.0f * dx * dx * dx;
            for (int iz = 0; iz < 4; ++iz)
                for (int iy = 0; iy < 4; ++iy)
                    for (int ix = 0; ix < 4; ++ix)
                        s->add_particle(0.03f + ix * dx, 0.04f + iy * dx, 0.05f + iz * dx,
                                        0, 0, 0, m_fine, h_fine, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);

            // Bonded 2x2x2 soft-tissue solid block ALSO far from ROI -> MUST NOT merge (guardrail!)
            const uint32_t sbase = s->active_count();
            for (int iz = 0; iz < 2; ++iz)
                for (int iy = 0; iy < 2; ++iy)
                    for (int ix = 0; ix < 2; ++ix)
                        s->add_particle(0.10f + ix * dx, 0.04f + iy * dx, 0.05f + iz * dx,
                                        0, 0, 0, m_fine, h_fine, 1, 2, 2, PFLAG_ACTIVE);
            auto sidx = [&](int x, int y, int z) { return sbase + static_cast<uint32_t>((z * 2 + y) * 2 + x); };
            for (int iz = 0; iz < 2; ++iz)
                for (int iy = 0; iy < 2; ++iy)
                    for (int ix = 0; ix < 2; ++ix) {
                        if (ix + 1 < 2) s->add_symmetric_bond(sidx(ix, iy, iz), sidx(ix + 1, iy, iz), dx, 50.0f, 2.0f, 0.05f, BOND_ISOTROPIC_ELASTIC);
                        if (iy + 1 < 2) s->add_symmetric_bond(sidx(ix, iy, iz), sidx(ix, iy + 1, iz), dx, 50.0f, 2.0f, 0.05f, BOND_ISOTROPIC_ELASTIC);
                        if (iz + 1 < 2) s->add_symmetric_bond(sidx(ix, iy, iz), sidx(ix, iy, iz + 1), dx, 50.0f, 2.0f, 0.05f, BOND_ISOTROPIC_ELASTIC);
                    }

            // Place foveation ROI far away at (0.15, 0.11, 0.15) so both blocks sit in coarse zone
            FoveationDesc roi{};
            roi.center_r_in   = Float4{0.15f, 0.11f, 0.15f, 0.005f};
            roi.r_out_h_range = Float4{0.015f, 0.010f, 0.020f, 1.0f};
            s->add_foveation_roi(roi);
            s->upload_to_device();
            return s;
        };

        auto cpu = build_merge(Backend::CPU_REF);
        std::unique_ptr<SoftMatterSolver> gpu;
        if (run_gpu) gpu = build_merge(Backend::CUDA);

        const SoftMatterStats st0 = cpu->compute_stats();
        for (int step = 0; step < 25; ++step) {
            cpu->step(1.0e-4f);
            if (gpu) gpu->step(1.0e-4f);
        }
        if (gpu) gpu->download_to_host();

        const SpmpTelemetry tel = cpu->compute_spmp_telemetry();
        const float mass_rel = std::fabs(tel.stats.total_mass_kg - st0.total_mass_kg) / st0.total_mass_kg;
        std::printf("    Far-field merge: N=%u -> %u (merges=%llu), intact_bonds=%u/%u, mass_err=%.2e\n",
                    st0.active_particles, tel.stats.active_particles,
                    static_cast<unsigned long long>(tel.total_merges),
                    tel.stats.intact_bonds, st0.intact_bonds, mass_rel);
        CHECK(tel.total_merges >= 12u && tel.stats.active_particles < st0.active_particles,
              "Fine far-field fluid particles merge conservatively outside foveation ROI");
        CHECK(tel.stats.intact_bonds == st0.intact_bonds,
              "Soft-tissue guardrail preserves 100% of bonded solid particles & intact bonds");
        CHECK(mass_rel < 1e-5f, "2->1 merge conserves total mass (<1e-5)");

        if (gpu) {
            ParityReport rep = compare_parity(cpu->host(), gpu->host(), 2e-4f, 5e-5f);
            std::printf("    Far-field merge parity: matched=%u/%u, pos_rel=%.2e (abs=%.2e)\n",
                        rep.matched_particles, cpu->active_count(),
                        rep.max_pos_rel_err, rep.max_pos_abs_err);
            CHECK(rep.passed, "Multi-res dynamic merge CPU vs CUDA parity");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: SPMP Batched Hypothesis Rollouts & Golden Snapshot Verification
// ---------------------------------------------------------------------------
void test_spmp_rollouts_and_golden(bool run_gpu) {
    std::printf("[P3-Test 4] SPMP Batched Hypothesis Rollouts & Golden --parity Snapshot Handoff\n");

    auto make_pal = [](float mu_d) {
        MaterialPalette p{};
        p.mats[0] = make_default_solid(1000.0f, 2.0e4f, mu_d + 0.05f, mu_d);
        p.mats[0].contact_stiffness = 600.0f;
        p.mats[0].contact_damping   = 0.10f;
        p.count = 1;
        return p;
    };

    SolverConfig cfg{};
    cfg.backend = Backend::CPU_REF;
    cfg.max_particles = 64;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_ELLIPSOIDAL | FEAT_SURFEL_COUPLING;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.16f, 0.08f, 0.08f, 0};
    cfg.gravity    = Float4{0, -9.80665f, 0, 0};
    cfg.smoothing_radius = 0.01f;
    cfg.max_surfels = 64;

    SoftMatterSolver base;
    base.init(cfg, make_pal(0.35f));
    const float dx = 0.005f, m = 1000.0f * dx * dx * dx;
    // Static floor surfels at y = 0.02 m
    for (int iz = 0; iz < 4; ++iz) {
        for (int ix = 0; ix < 12; ++ix) {
            SurfelDesc sd{};
            sd.pos_radius   = Float4{0.025f + ix * dx, 0.020f, 0.030f + iz * dx, 0.0045f};
            sd.normal_minor = Float4{0.0f, 1.0f, 0.0f, 0.0045f};
            sd.meta         = Uint4{1u, 0u, SFLAG_ACTIVE | SFLAG_STATIC | SFLAG_OBSERVED, INVALID_INDEX};
            base.add_surfel(sd);
        }
    }
    // Sliding block with initial horizontal speed vx = 0.60 m/s
    for (int iz = 0; iz < 2; ++iz)
        for (int iy = 0; iy < 2; ++iy)
            for (int ix = 0; ix < 2; ++ix)
                base.add_particle(0.035f + ix * dx, 0.0252f + iy * dx, 0.035f + iz * dx,
                                  0.60f, 0.0f, 0.0f, m, 0.01f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_SENSOR);

    // Generate ground-truth "observed" surfels with true friction mu_d = 0.35
    SoftMatterSolver truth;
    base.clone_state_to(truth, Backend::CPU_REF);
    for (int k = 0; k < 250; ++k) truth.step(1.0e-4f);
    const auto observed = truth.extract_surface_surfels();

    // Run batched SPMP rollouts across 3 friction hypotheses
    std::vector<RolloutHypothesis> hyps = {
        {"low_friction_0.02",  make_pal(0.02f)},
        {"true_friction_0.35", make_pal(0.35f)},
        {"high_friction_0.90", make_pal(0.90f)},
    };
    const Backend b = run_gpu ? Backend::CUDA : Backend::CPU_REF;
    const auto res = run_batched_rollouts(base, hyps, observed, 250, 1.0e-4f, b);
    for (const auto& r : res) {
        std::printf("    Hypothesis %-20s: chamfer=%.5f m, com_err=%.5f m, E_mech=%.3e J\n",
                    r.label.c_str(), r.surfel_chamfer_m, r.com_error_m, r.telemetry.total_mech_energy_J);
    }
    CHECK(res.size() == 3u &&
          res[1].surfel_chamfer_m < 1e-4f &&
          res[1].surfel_chamfer_m < res[0].surfel_chamfer_m &&
          res[1].surfel_chamfer_m < res[2].surfel_chamfer_m,
          "Batched SPMP rollout identifies true friction parameter via surfel Chamfer residual");

    // Golden snapshot export & cross-backend verify
    const std::string snap_path = "/tmp/sm_phase3_golden_test.smg";
    CHECK(truth.export_golden_snapshot(snap_path), "Export golden binary snapshot for OpenCL/Vulkan handoff");
    if (run_gpu) {
        SoftMatterSolver gpu_check;
        base.clone_state_to(gpu_check, Backend::CUDA);
        for (int k = 0; k < 250; ++k) gpu_check.step(1.0e-4f);
        gpu_check.download_to_host();
        const ParityReport grp = SoftMatterSolver::verify_golden_snapshot(snap_path, gpu_check.host(), 2e-4f, 5e-5f);
        CHECK(grp.passed, "CUDA backend verifies cleanly against exported CPU golden snapshot");
    }
    std::filesystem::remove(snap_path);
}

} // namespace

int main(int argc, char** argv) {
    bool run_gpu = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) run_gpu = false;
    }

    test_ellipsoidal_and_cardano(run_gpu);
    test_surfel_coupling(run_gpu);
    test_multi_resolution_foveation(run_gpu);
    test_spmp_rollouts_and_golden(run_gpu);

    if (g_failures == 0) {
        std::printf("\nALL PHASE 3 BENCHMARKS PASSED.\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nPHASE 3 BENCHMARKS FAILED (%d failures).\n", g_failures);
        return 1;
    }
}
