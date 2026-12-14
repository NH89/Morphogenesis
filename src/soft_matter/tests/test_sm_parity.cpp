#include "sm_solver.h"
#include "sm_health.h"
#include "sm_kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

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

// 1. Verify Wendland C2 and C4 3D integrals == 1.0 and analytic gradient matches finite difference
void test_wendland_kernels() {
    std::printf("[Test 1] Wendland C2 & C4 Normalization and Gradient Accuracy\n");
    const float h = 0.02f;
    const int steps = 4000;
    const float dr = h / steps;
    double int_c2 = 0.0, int_c4 = 0.0;
    for (int i = 0; i < steps; ++i) {
        const float r = (i + 0.5f) * dr;
        const double shell = 4.0 * SM_PI * r * r * dr;
        int_c2 += wendland_c2_W(r, h) * shell;
        int_c4 += wendland_c4_W(r, h) * shell;
    }
    std::printf("    C2 integral = %.6f, C4 integral = %.6f\n", int_c2, int_c4);
    CHECK(std::fabs(int_c2 - 1.0) < 1e-4, "Wendland C2 3D integral == 1.0");
    CHECK(std::fabs(int_c4 - 1.0) < 1e-4, "Wendland C4 3D integral == 1.0");

    // Gradient finite-difference check (step ~1e-3*h optimal for fp32 central differences)
    const float r_test = 0.37f * h;
    const float eps = 1e-3f * h;
    const float fd_c2 = (wendland_c2_W(r_test + eps, h) - wendland_c2_W(r_test - eps, h)) / (2.0f * eps);
    const float an_c2 = wendland_c2_grad_factor(r_test, h) * r_test;
    const float fd_c4 = (wendland_c4_W(r_test + eps, h) - wendland_c4_W(r_test - eps, h)) / (2.0f * eps);
    const float an_c4 = wendland_c4_grad_factor(r_test, h) * r_test;
    std::printf("    C2 dW/dr: fd=%.4e an=%.4e | C4 dW/dr: fd=%.4e an=%.4e\n", fd_c2, an_c2, fd_c4, an_c4);

    CHECK(std::fabs(fd_c2 - an_c2) / std::fabs(an_c2) < 1e-3f, "Wendland C2 analytic gradient matches FD");
    CHECK(std::fabs(fd_c4 - an_c4) / std::fabs(an_c4) < 1e-3f, "Wendland C4 analytic gradient matches FD");
}

// 2. Verify FeatureFlags zero-overhead allocation guarantee
void test_feature_flags_allocation() {
    std::printf("[Test 2] FeatureFlags Zero-Allocation When Disabled\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.count = 1;

    SolverConfig cfg{};
    cfg.backend = Backend::CPU_REF;
    cfg.max_particles = 1024;
    cfg.feature_flags = FEAT_FLUID_SPH;

    SoftMatterSolver s;
    CHECK(s.init(cfg, pal), "Init fluid-only solver");
    const auto& h = s.host();
    CHECK(h.bond_partner.empty(),     "Bond buffers unallocated when FEAT_FIBROUS_SOLIDS off");
    CHECK(h.state_channels.empty(),   "State diffusion buffers unallocated when FEAT_STATE_DIFFUSION off");
    CHECK(h.phase_latent.empty(),     "Phase buffers unallocated when FEAT_PHASE_CHANGE off");
    CHECK(h.active_react.empty(),     "Active reaction buffers unallocated when FEAT_ACTIVE_BEHAVIOUR off");
    CHECK(h.orientation_quat.empty(), "Ellipsoid buffers unallocated when FEAT_ELLIPSOIDAL off");
    CHECK(h.surfel_binding.empty(),   "Surfel buffers unallocated when FEAT_SURFEL_COUPLING off");
    CHECK(h.resolution_level.empty(), "Multi-res buffers unallocated when FEAT_MULTI_RES off");
    CHECK(h.global_particle_id.empty(), "Multi-GPU buffers unallocated when FEAT_MULTI_GPU off");
}

// Build a mixed fluid + elastic solid block scene identically on any solver
void populate_mixed_scene(SoftMatterSolver& solver, float h) {
    const float dx = 0.5f * h;
    const float m_fluid = 1000.0f * dx * dx * dx;
    const float m_solid = 1200.0f * dx * dx * dx;

    // 6x6x6 fluid cube (216 particles)
    for (int iz = 0; iz < 6; ++iz)
        for (int iy = 0; iy < 6; ++iy)
            for (int ix = 0; ix < 6; ++ix) {
                solver.add_particle(0.02f + ix * dx, 0.02f + iy * dx, 0.02f + iz * dx,
                                    0.05f, 0.0f, -0.02f, m_fluid, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
            }

    // 4x4x4 elastic cube (64 particles) with symmetric nearest-neighbor bonds
    const uint32_t base = solver.active_count();
    auto idx3 = [&](int x, int y, int z) { return base + static_cast<uint32_t>((z * 4 + y) * 4 + x); };
    for (int iz = 0; iz < 4; ++iz)
        for (int iy = 0; iy < 4; ++iy)
            for (int ix = 0; ix < 4; ++ix) {
                const uint32_t flags = (ix == 0) ? (PFLAG_ACTIVE | PFLAG_FIXED) : PFLAG_ACTIVE;
                solver.add_particle(0.08f + ix * dx, 0.06f + iy * dx, 0.03f + iz * dx,
                                    0.0f, -0.1f, 0.0f, m_solid, h, 1, 1, 1, flags);
            }

    // Add symmetric structural + shear diagonal bonds
    for (int iz = 0; iz < 4; ++iz) {
        for (int iy = 0; iy < 4; ++iy) {
            for (int ix = 0; ix < 4; ++ix) {
                const uint32_t a = idx3(ix, iy, iz);
                if (ix + 1 < 4) solver.add_symmetric_bond(a, idx3(ix + 1, iy, iz), dx, 250.0f, 0.5f, 0.2f, BOND_ISOTROPIC_ELASTIC);
                if (iy + 1 < 4) solver.add_symmetric_bond(a, idx3(ix, iy + 1, iz), dx, 250.0f, 0.5f, 0.2f, BOND_ISOTROPIC_ELASTIC);
                if (iz + 1 < 4) solver.add_symmetric_bond(a, idx3(ix, iy, iz + 1), dx, 250.0f, 0.5f, 0.2f, BOND_ISOTROPIC_ELASTIC);
                if (ix + 1 < 4 && iy + 1 < 4)
                    solver.add_symmetric_bond(a, idx3(ix + 1, iy + 1, iz), dx * std::sqrt(2.0f), 150.0f, 0.5f, 0.1f, BOND_ISOTROPIC_ELASTIC);
            }
        }
    }
}

// 3. CPU-vs-CUDA --parity verification on 25-step mixed fluid + elastic rollout
void test_cpu_vs_cuda_parity() {
    std::printf("[Test 3] CPU Reference vs CUDA --parity (25 steps, fluid + symmetric elastic bonds)\n");

    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[1] = make_default_solid(1200.0f, 1.0e6f);
    pal.count   = 2;

    const float h = 0.01f;
    SolverConfig cfg_cpu{};
    cfg_cpu.backend = Backend::CPU_REF;
    cfg_cpu.max_particles = 1024;
    cfg_cpu.max_bonds_per_particle = 12;
    cfg_cpu.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS;
    cfg_cpu.domain_min = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg_cpu.domain_max = Float4{0.16f, 0.16f, 0.16f, 0.0f};
    cfg_cpu.smoothing_radius = h;

    SolverConfig cfg_gpu = cfg_cpu;
    cfg_gpu.backend = Backend::CUDA;

    SoftMatterSolver cpu_solver, gpu_solver;
    CHECK(cpu_solver.init(cfg_cpu, pal), "Init CPU_REF solver");
    CHECK(gpu_solver.init(cfg_gpu, pal), "Init CUDA solver");

    populate_mixed_scene(cpu_solver, h);
    populate_mixed_scene(gpu_solver, h);
    HealthMonitor mon;
    mon.capture_reference(cpu_solver, 0.5f * h);
    CHECK(gpu_solver.upload_to_device(), "Upload initial scene to CUDA GPU");

    const float dt = 1.0e-4f;
    for (int step = 0; step < 25; ++step) {
        cpu_solver.step(dt);
        gpu_solver.step(dt);
    }
    CHECK(gpu_solver.download_to_host(), "Download final state from CUDA GPU");

    const HealthReport h_cpu = mon.check(cpu_solver, dt);
    const HealthReport h_gpu = mon.check(gpu_solver, dt);
    std::printf("    Health CPU: %s | GPU: %s\n", h_cpu.summary().c_str(), h_gpu.summary().c_str());
    CHECK(h_cpu.healthy() && h_gpu.healthy(),
          "Mixed fluid+elastic rollout passes instability, volume-collapse & bond-tangling checks");

    const ParityReport rep = compare_parity(cpu_solver.host(), gpu_solver.host(), 1e-4f, 1e-5f);
    std::printf("    matched=%u/%u  max_pos_rel=%.2e (abs=%.2e)  max_vel_rel=%.2e (abs=%.2e)  max_rho_rel=%.2e  bond_mismatches=%u\n",
                rep.matched_particles, cpu_solver.active_count(),
                rep.max_pos_rel_err, rep.max_pos_abs_err,
                rep.max_vel_rel_err, rep.max_vel_abs_err,
                rep.max_rho_rel_err, rep.bond_mismatches);

    CHECK(rep.matched_particles == cpu_solver.active_count(), "All particle_ids preserved across 25 spatial sorts");
    CHECK(rep.bond_mismatches == 0, "Zero bond topology mismatches after 25 bond-preserving sorts");
    CHECK(rep.passed, "CPU vs CUDA parity within < 1e-4 relative tolerance");

    const SoftMatterStats stats = gpu_solver.compute_stats();
    std::printf("    CFL dt=%.2e s, intact_bonds=%u, KE=%.4e J, mass=%.4f kg\n",
                stats.cfl_dt, stats.intact_bonds, stats.kinetic_energy_J, stats.total_mass_kg);
    CHECK(stats.cfl_dt > 1e-6f && stats.cfl_dt < 1e-2f, "CFL timestep estimate in physical SI range");
    CHECK(stats.intact_bonds > 0, "Symmetric bonds remain intact");
}

// 4. Optional GPU Throughput Benchmark (RTX 3080, fluid-only)
void run_gpu_benchmark(uint32_t target_particles) {
    std::printf("[Benchmark] CUDA SoftMatterCore fluid throughput (%u particles, 50 steps)\n", target_particles);
    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.count   = 1;

    const int n_side = static_cast<int>(std::cbrt(static_cast<double>(target_particles)));
    const float h  = 0.01f;
    const float dx = 0.55f * h;
    const float L  = n_side * dx + 4.0f * h;

    SolverConfig cfg{};
    cfg.backend = Backend::CUDA;
    cfg.max_particles = static_cast<uint32_t>(n_side * n_side * n_side);
    cfg.feature_flags = FEAT_FLUID_SPH;
    cfg.domain_min = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg.domain_max = Float4{L, L, L, 0.0f};
    cfg.smoothing_radius = h;

    SoftMatterSolver gpu;
    if (!gpu.init(cfg, pal)) {
        g_failures++;
        return;
    }

    const float m = 1000.0f * dx * dx * dx;
    for (int iz = 0; iz < n_side; ++iz)
        for (int iy = 0; iy < n_side; ++iy)
            for (int ix = 0; ix < n_side; ++ix)
                gpu.add_particle(h + ix * dx, h + iy * dx, h + iz * dx, 0, 0, 0, m, h, 0);

    gpu.upload_to_device();
    // Warmup
    for (int i = 0; i < 5; ++i) gpu.step(1e-4f);
    gpu.download_to_host();

    const int steps = 50;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps; ++i) gpu.step(1e-4f);
    gpu.download_to_host();
    const auto t1 = std::chrono::steady_clock::now();

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::printf("    N=%u particles: %d steps in %.3f s (%.2f ms/step, %.1f steps/s)\n",
                gpu.active_count(), steps, secs, 1000.0 * secs / steps, steps / secs);
}

} // namespace

int main(int argc, char** argv) {
    bool run_gpu = true;
    uint32_t bench_n = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) run_gpu = false;
        if (std::strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench_n = static_cast<uint32_t>(std::atoi(argv[++i]));
        }
    }

    test_wendland_kernels();
    test_feature_flags_allocation();
    if (run_gpu) {
        test_cpu_vs_cuda_parity();
        if (bench_n > 0) run_gpu_benchmark(bench_n);
    } else {
        std::printf("[Info] Skipping CUDA parity (--cpu-only)\n");
    }

    if (g_failures == 0) {
        std::printf("\nALL PHASE 0 TESTS PASSED.\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nPHASE 0 TESTS FAILED (%d failures).\n", g_failures);
        return 1;
    }
}
