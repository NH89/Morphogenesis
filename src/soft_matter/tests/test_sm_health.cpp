#include "sm_health.h"
#include "sm_kernels.h"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace sm;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "  [FAIL] %s (line %d)\n", msg, __LINE__);     \
            g_failures++;                                                       \
        } else {                                                                \
            std::printf("  [PASS] %s\n", msg);                                  \
        }                                                                       \
    } while (0)

void build_3x3x3_solid_cube(SoftMatterSolver& s, float dx, float h, float m,
                            uint32_t bond_type = BOND_ISOTROPIC_ELASTIC) {
    auto idx3 = [](int x, int y, int z) { return static_cast<uint32_t>((z * 3 + y) * 3 + x); };
    for (int iz = 0; iz < 3; ++iz)
        for (int iy = 0; iy < 3; ++iy)
            for (int ix = 0; ix < 3; ++ix)
                s.add_particle(0.03f + ix * dx, 0.03f + iy * dx, 0.03f + iz * dx,
                               0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
    for (int iz = 0; iz < 3; ++iz)
        for (int iy = 0; iy < 3; ++iy)
            for (int ix = 0; ix < 3; ++ix) {
                uint32_t a = idx3(ix, iy, iz);
                if (ix + 1 < 3) s.add_symmetric_bond(a, idx3(ix + 1, iy, iz), dx, 300.0f, 1.0f, 0.2f, bond_type);
                if (iy + 1 < 3) s.add_symmetric_bond(a, idx3(ix, iy + 1, iz), dx, 300.0f, 1.0f, 0.2f, bond_type);
                if (iz + 1 < 3) s.add_symmetric_bond(a, idx3(ix, iy, iz + 1), dx, 300.0f, 1.0f, 0.2f, bond_type);
            }
}

void test_healthy_baseline() {
    std::printf("[Health-1] Healthy Baseline (Zero False Positives)\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1100.0f, 1e6f);
    pal.count = 1;

    const float dx = 0.006f, h = 0.013f, m = 1100.0f * dx * dx * dx;
    SolverConfig cfg{};
    cfg.backend = Backend::CPU_REF;
    cfg.max_particles = 128;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    SoftMatterSolver s;
    s.init(cfg, pal);
    build_3x3x3_solid_cube(s, dx, h, m);

    HealthMonitor mon;
    mon.capture_reference(s, dx);
    for (int step = 0; step < 20; ++step) s.step(1.0e-4f);

    HealthReport rep = mon.check(s, 1.0e-4f);
    std::printf("    %s (triads=%u)\n", rep.summary().c_str(), rep.intact_ref_triads);
    CHECK(rep.healthy(), "Healthy bonded solid cube reports zero issues");
    CHECK(rep.intact_ref_triads == 27, "All 27 lattice triads tracked");
}

void test_detect_numerical_instability() {
    std::printf("[Health-2] True-Positive Detection: (1) Numerical Instability\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1100.0f, 1e6f);
    pal.count = 1;
    const float dx = 0.006f, h = 0.013f, m = 1100.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = Backend::CPU_REF;
    cfg.max_particles = 128;
    cfg.feature_flags = FEAT_FIBROUS_SOLIDS;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    // 2a. Explicit NaN injection
    {
        SoftMatterSolver s; s.init(cfg, pal);
        build_3x3x3_solid_cube(s, dx, h, m);
        HealthMonitor mon; mon.capture_reference(s, dx);
        s.host().vel_mass[5].x = std::numeric_limits<float>::quiet_NaN();
        HealthReport rep = mon.check(s, 1e-4f);
        CHECK(rep.has_instability && rep.nan_inf_count > 0, "Detects NaN/Inf state corruption");
    }

    // 2b. Domain escape
    {
        SoftMatterSolver s; s.init(cfg, pal);
        build_3x3x3_solid_cube(s, dx, h, m);
        HealthMonitor mon; mon.capture_reference(s, dx);
        s.host().pos_h[0].x = 5.0f;
        HealthReport rep = mon.check(s, 1e-4f);
        CHECK(rep.has_instability && rep.escaped_domain_count == 1, "Detects particle escaping domain bounds");
    }

    // 2c. Genuine explicit-integrator blowup (stiff spring + oversized dt -> instability!)
    {
        SoftMatterSolver s; s.init(cfg, pal);
        s.add_particle(0.04f, 0.05f, 0.05f, 0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FIXED);
        s.add_particle(0.05f, 0.05f, 0.05f, 0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
        s.add_symmetric_bond(0, 1, 0.008f, 2.0e5f, 10.0f, 0.0f, BOND_ISOTROPIC_ELASTIC);
        HealthMonitor mon; mon.capture_reference(s, dx);
        // Oversized dt >> sqrt(m/k) causes genuine exponential numerical blowup!
        for (int step = 0; step < 30; ++step) s.step(2.0e-3f);
        HealthReport rep = mon.check(s, 2.0e-3f);
        std::printf("    Genuine blowup test: %s\n", rep.summary().c_str());
        CHECK(rep.has_instability, "Detects genuine explicit-integrator numerical blowup");
    }
}

void test_detect_volume_collapse() {
    std::printf("[Health-3] True-Positive Detection: (2) Volume Collapse (Liquids & Solids)\n");
    const float dx = 0.006f, h = 2.1f * dx;
    const float m  = 1000.0f * dx * dx * dx;

    // 3a. Liquid pairing / density collapse
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_water();
        pal.count = 1;
        SolverConfig cfg{};
        cfg.backend = Backend::CPU_REF;
        cfg.max_particles = 128;
        cfg.feature_flags = FEAT_FLUID_SPH;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = h;

        SoftMatterSolver s; s.init(cfg, pal);
        for (int iz = 0; iz < 4; ++iz)
            for (int iy = 0; iy < 4; ++iy)
                for (int ix = 0; ix < 4; ++ix)
                    s.add_particle(0.03f + ix * dx, 0.03f + iy * dx, 0.03f + iz * dx,
                                   0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
        HealthMonitor mon; mon.capture_reference(s, dx);

        // Squash the liquid cube by 40% in all axes (volume drops to 21.6%, density spikes ~4.6x!)
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            s.host().pos_h[i].x = 0.03f + 0.6f * (s.host().pos_h[i].x - 0.03f);
            s.host().pos_h[i].y = 0.03f + 0.6f * (s.host().pos_h[i].y - 0.03f);
            s.host().pos_h[i].z = 0.03f + 0.6f * (s.host().pos_h[i].z - 0.03f);
        }
        s.step(1.0e-6f); // recompute densities
        HealthReport rep = mon.check(s, 1e-6f);
        std::printf("    Squashed fluid test: %s\n", rep.summary().c_str());
        CHECK(rep.has_volume_collapse && rep.overcompressed_count > 0 && rep.median_nn_ratio < 0.65f,
              "Detects weakly-compressible fluid volume collapse & density spike");
    }

    // 3b. Solid triad volume collapse (flatten Z to 12% without inverting handedness)
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1100.0f, 1e6f);
        pal.count = 1;
        SolverConfig cfg{};
        cfg.backend = Backend::CPU_REF;
        cfg.max_particles = 128;
        cfg.feature_flags = FEAT_FIBROUS_SOLIDS;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = h;

        SoftMatterSolver s; s.init(cfg, pal);
        build_3x3x3_solid_cube(s, dx, h, m);
        HealthMonitor mon; mon.capture_reference(s, dx);
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            s.host().pos_h[i].z = 0.03f + 0.12f * (s.host().pos_h[i].z - 0.03f);
        }
        HealthReport rep = mon.check(s, 1e-4f);
        std::printf("    Flattened solid test: %s\n", rep.summary().c_str());
        CHECK(rep.has_volume_collapse && rep.collapsed_triads > 0 && rep.min_triad_vol_ratio < 0.2f,
              "Detects solid volume collapse via signed triad Jacobian J = V/V0");
    }
}

void test_detect_bond_tangling() {
    std::printf("[Health-4] True-Positive Detection: (3) Bond Tangling & Orientation Inversion\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1100.0f, 1e6f);
    pal.count = 1;
    const float dx = 0.006f, h = 0.013f, m = 1100.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = Backend::CPU_REF;
    cfg.max_particles = 128;
    cfg.feature_flags = FEAT_FIBROUS_SOLIDS;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    // 4a. Solid lattice fold / orientation inversion (mirror z=2 layer past z=0!)
    {
        SoftMatterSolver s; s.init(cfg, pal);
        build_3x3x3_solid_cube(s, dx, h, m);
        HealthMonitor mon; mon.capture_reference(s, dx);
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            if (s.host().pos_h[i].z > 0.03f + 1.5f * dx) {
                s.host().pos_h[i].z = 0.03f - 0.5f * dx; // fold top plane through bottom plane!
            }
        }
        HealthReport rep = mon.check(s, 1e-4f);
        std::printf("    Folded lattice test: %s\n", rep.summary().c_str());
        CHECK(rep.has_bond_tangling && rep.inverted_triads > 0,
              "Detects inverted bond triads when solid folds inside-out");
    }

    // 4b. Non-adjacent geometric bond crossing (two independent bonds intersect in 3D!)
    {
        SoftMatterSolver s; s.init(cfg, pal);
        // Bond 1: along X at y=0.05, z=0.05; Bond 2: along Y at x=0.05, z=0.05 -> direct 3D X-intersection!
        s.add_particle(0.045f, 0.050f, 0.050f, 0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
        s.add_particle(0.055f, 0.050f, 0.050f, 0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
        s.add_particle(0.050f, 0.045f, 0.050f, 0, 0, 0, m, h, 0, 2, 2, PFLAG_ACTIVE);
        s.add_particle(0.050f, 0.055f, 0.050f, 0, 0, 0, m, h, 0, 2, 2, PFLAG_ACTIVE);
        s.add_symmetric_bond(0, 1, 0.010f, 200.0f, 1.0f, 0.1f, BOND_ISOTROPIC_ELASTIC);
        s.add_symmetric_bond(2, 3, 0.010f, 200.0f, 1.0f, 0.1f, BOND_ISOTROPIC_ELASTIC);

        HealthMonitor mon; mon.capture_reference(s, 0.010f);
        HealthReport rep = mon.check(s, 1e-4f);
        std::printf("    Crossed bonds test: %s\n", rep.summary().c_str());
        CHECK(rep.has_bond_tangling && rep.crossed_bond_pairs == 1,
              "Detects non-adjacent 3D bond-to-bond geometric crossing");
    }
}

} // namespace

int main() {
    test_healthy_baseline();
    test_detect_numerical_instability();
    test_detect_volume_collapse();
    test_detect_bond_tangling();

    if (g_failures == 0) {
        std::printf("\nALL HEALTH DETECTOR SELF-TESTS PASSED.\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nHEALTH DETECTOR SELF-TESTS FAILED (%d failures).\n", g_failures);
        return 1;
    }
}
