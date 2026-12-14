#include "sm_solver.h"
#include "sm_health.h"
#include "sm_kernels.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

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

// 1. Hydrostatic Column: Wendland C2 stability + pressure gradient + CPU/GPU parity
void test_hydrostatic_column(bool run_gpu) {
    std::printf("[P1-Test 1] Hydrostatic Fluid Column (Wendland C2 + Parity)\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].viscosity = 0.05f;
    pal.mats[0].eos_stiffness = 2.0e4f;
    pal.count = 1;

    const float dx = 0.005f;
    const float h  = 2.1f * dx;
    const float m  = 1000.0f * dx * dx * dx;

    auto setup = [&](Backend b) {
        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 2048;
        cfg.feature_flags = FEAT_FLUID_SPH;
        cfg.domain_min = Float4{0, 0, 0, 0};
        // Snug vertical tank around 8x8 horizontal cross-section so interior particles have full kernel support
        const float margin = 0.5f * h;
        const float tank_w = 2.0f * margin + 7.2f * dx;
        cfg.domain_max = Float4{tank_w, 0.14f, tank_w, 0};
        cfg.smoothing_radius = h;
        cfg.wall_stiffness = 3.0e3f;
        cfg.wall_damping = 1.0f;
        auto s = std::make_unique<SoftMatterSolver>();
        s->init(cfg, pal);
        for (int iy = 0; iy < 10; ++iy)
            for (int iz = 0; iz < 8; ++iz)
                for (int ix = 0; ix < 8; ++ix)
                    s->add_particle(margin + ix * (0.95f * dx), margin + iy * (0.95f * dx), margin + iz * (0.95f * dx),
                                    0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
        s->upload_to_device();
        return s;
    };

    auto cpu = setup(Backend::CPU_REF);
    std::unique_ptr<SoftMatterSolver> gpu;
    if (run_gpu) gpu = setup(Backend::CUDA);
    HealthMonitor mon;
    mon.capture_reference(*cpu, 0.95f * dx);

    const float dt = 1.0e-4f;
    double p_bottom_avg = 0.0, p_top_avg = 0.0;
    int avg_samples = 0;
    const float cx_mid = 0.5f * (cpu->params().domain_min.x + cpu->params().domain_max.x);
    const float cz_mid = 0.5f * (cpu->params().domain_min.z + cpu->params().domain_max.z);
    for (int step = 0; step < 300; ++step) {
        cpu->step(dt);
        if (gpu) gpu->step(dt);
        if (step == 9 && gpu) {
            gpu->download_to_host();
            ParityReport rep10 = compare_parity(cpu->host(), gpu->host(), 1e-4f, 1e-5f);
            std::printf("    Parity (10 steps): max_pos_rel=%.2e, max_rho_rel=%.2e\n",
                        rep10.max_pos_rel_err, rep10.max_rho_rel_err);
            CHECK(rep10.passed, "Hydrostatic column 10-step CPU vs CUDA parity < 1e-4");
        }
        if (step == 49 && gpu) {
            gpu->download_to_host();
            ParityReport rep50 = compare_parity(cpu->host(), gpu->host(), 5e-4f, 1e-5f);
            std::printf("    Parity (50 steps): max_pos_rel=%.2e, max_rho_rel=%.2e\n",
                        rep50.max_pos_rel_err, rep50.max_rho_rel_err);
            CHECK(rep50.max_pos_rel_err < 1e-4f && rep50.max_rho_rel_err < 5e-4f,
                  "Hydrostatic column 50-step position & density parity");
        }
        // Time-average hydrostatic pressure over steps 150..299 (averages out acoustic wave bounce)
        if (step >= 150) {
            double pb = 0.0, pt = 0.0;
            int nb = 0, nt = 0;
            const auto& hb = cpu->host();
            for (uint32_t i = 0; i < hb.active_count; ++i) {
                if (std::fabs(hb.pos_h[i].x - cx_mid) > 0.012f || std::fabs(hb.pos_h[i].z - cz_mid) > 0.012f) continue;
                if (hb.pos_h[i].y < 0.022f) { pb += hb.pressure_visc[i].x; nb++; }
                if (hb.pos_h[i].y > 0.036f) { pt += hb.pressure_visc[i].x; nt++; }
            }
            p_bottom_avg += pb / std::max(nb, 1);
            p_top_avg    += pt / std::max(nt, 1);
            avg_samples++;
        }
    }
    if (gpu) gpu->download_to_host();

    const HealthReport hrep = mon.check(*cpu, dt);
    std::printf("    Health CPU: %s\n", hrep.summary().c_str());
    CHECK(hrep.healthy(), "Hydrostatic column CPU passes instability & volume-collapse checks");

    const double p_bottom = p_bottom_avg / std::max(avg_samples, 1);
    const double p_top    = p_top_avg / std::max(avg_samples, 1);
    std::printf("    Time-averaged hydrostatic pressure: P_bottom=%.1f Pa, P_top=%.1f Pa\n", p_bottom, p_top);
    CHECK(p_bottom > 2.0 * p_top && p_bottom > 40.0, "Hydrostatic pressure increases monotonically with depth");

    if (gpu) {
        const HealthReport hrep_g = mon.check(*gpu, dt);
        std::printf("    Health GPU: %s\n", hrep_g.summary().c_str());
        CHECK(hrep_g.healthy(), "Hydrostatic column GPU passes instability & volume-collapse checks");
    }
}

// 2. Surface Tension & Wetting: droplet rounding + hydrophilic vs hydrophobic contact
void test_surface_tension_and_wetting(bool run_gpu) {
    std::printf("[P1-Test 2] Akinci Surface Tension & Floor Wetting\n");
    const float dx = 0.005f;
    const float h  = 2.4f * dx;
    const float m  = 1000.0f * dx * dx * dx;

    // 2a. Microgravity cuboid droplet rounds under surface tension (run ~0.04 s capillary timescale)
    auto run_droplet = [&](float gamma_st, Backend b) {
        MaterialPalette pal{};
        pal.mats[0] = make_default_water();
        pal.mats[0].surface_tension = gamma_st;
        pal.mats[0].viscosity = 0.03f;
        pal.count = 1;

        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 512;
        cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SURFACE_TENSION;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.12f, 0.12f, 0.12f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = h;

        SoftMatterSolver s;
        s.init(cfg, pal);
        // Elongated 8x4x4 cuboid
        for (int iz = 0; iz < 4; ++iz)
            for (int iy = 0; iy < 4; ++iy)
                for (int ix = 0; ix < 8; ++ix)
                    s.add_particle(0.03f + ix * dx, 0.04f + iy * dx, 0.04f + iz * dx,
                                   0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
        s.upload_to_device();
        for (int step = 0; step < 400; ++step) s.step(1.0e-4f);
        s.download_to_host();

        // Compute aspect ratio (std_x / std_y)
        double mx = 0, my = 0;
        const auto& hb = s.host();
        for (uint32_t i = 0; i < hb.active_count; ++i) { mx += hb.pos_h[i].x; my += hb.pos_h[i].y; }
        mx /= hb.active_count; my /= hb.active_count;
        double vx = 0, vy = 0;
        for (uint32_t i = 0; i < hb.active_count; ++i) {
            vx += (hb.pos_h[i].x - mx) * (hb.pos_h[i].x - mx);
            vy += (hb.pos_h[i].y - my) * (hb.pos_h[i].y - my);
        }
        return std::sqrt(vx / std::max(vy, 1e-12));
    };

    const double ar_no_st = run_droplet(0.0f, Backend::CPU_REF);
    const double ar_st    = run_droplet(2.5f, run_gpu ? Backend::CUDA : Backend::CPU_REF);
    std::printf("    Elongated cuboid aspect ratio: no_ST=%.3f, with_ST=%.3f\n", ar_no_st, ar_st);
    CHECK(ar_st < ar_no_st - 0.15, "Surface tension drives elongated cuboid toward spherical shape");

    // 2b. Wetting vs non-wetting floor height
    auto run_wetting = [&](float wall_adh) {
        MaterialPalette pal{};
        pal.mats[0] = make_default_water();
        pal.mats[0].surface_tension = 0.25f;
        pal.mats[0].wall_adhesion = wall_adh;
        pal.mats[0].viscosity = 0.08f;
        pal.count = 1;

        SolverConfig cfg{};
        cfg.backend = run_gpu ? Backend::CUDA : Backend::CPU_REF;
        cfg.max_particles = 512;
        cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SURFACE_TENSION;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.12f, 0.12f, 0.12f, 0};
        cfg.smoothing_radius = h;
        cfg.wall_stiffness = 5.0e2f;
        cfg.wall_damping = 0.5f;

        SoftMatterSolver s;
        s.init(cfg, pal);
        for (int iz = 0; iz < 4; ++iz)
            for (int iy = 0; iy < 4; ++iy)
                for (int ix = 0; ix < 4; ++ix)
                    s.add_particle(0.04f + ix * dx, 0.5f * h + 0.0005f + iy * dx, 0.04f + iz * dx,
                                   0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
        s.upload_to_device();
        for (int step = 0; step < 120; ++step) s.step(1.0e-4f);
        s.download_to_host();
        double mean_y = 0;
        for (uint32_t i = 0; i < s.active_count(); ++i) mean_y += s.host().pos_h[i].y;
        return mean_y / s.active_count();
    };
    const double y_hydrophobic = run_wetting(0.0f);
    const double y_hydrophilic = run_wetting(15.0f);
    std::printf("    Droplet COM height: hydrophobic=%.5f m, hydrophilic=%.5f m\n", y_hydrophobic, y_hydrophilic);
    CHECK(y_hydrophilic < y_hydrophobic, "Hydrophilic wall adhesion pulls droplet closer to surface");
}

// 3. Non-Newtonian Shear-Thinning (Synovial Fluid Cross Model + Parity)
void test_non_newtonian_shear_thinning(bool run_gpu) {
    std::printf("[P1-Test 3] Non-Newtonian Shear-Thinning (Synovial Cross Model + Parity)\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].viscosity = 0.5f;
    pal.mats[0].visc_max = 0.5f;
    pal.mats[0].visc_min = 0.005f;
    pal.mats[0].shear_thin_k = 0.2f;
    pal.mats[0].shear_thin_n = 0.35f;
    pal.count = 1;

    const float h = 0.01f;
    const float dx = 0.5f * h;
    const float m = 1000.0f * dx * dx * dx;

    auto setup = [&](Backend b) {
        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 512;
        cfg.feature_flags = FEAT_FLUID_SPH | FEAT_NON_NEWTONIAN;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.08f, 0.08f, 0.08f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = h;

        auto s = std::make_unique<SoftMatterSolver>();
        s->init(cfg, pal);
        // Linear Couette shear velocity profile vx = 50 * y (gamma_dot ~ 50 s^-1)
        for (int iz = 0; iz < 4; ++iz)
            for (int iy = 0; iy < 6; ++iy)
                for (int ix = 0; ix < 4; ++ix) {
                    const float y = 0.02f + iy * dx;
                    s->add_particle(0.02f + ix * dx, y, 0.02f + iz * dx,
                                    50.0f * (y - 0.02f), 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
                }
        s->upload_to_device();
        return s;
    };

    auto cpu = setup(Backend::CPU_REF);
    std::unique_ptr<SoftMatterSolver> gpu;
    if (run_gpu) gpu = setup(Backend::CUDA);

    for (int step = 0; step < 5; ++step) {
        cpu->step(1.0e-4f);
        if (gpu) gpu->step(1.0e-4f);
    }
    if (gpu) gpu->download_to_host();

    double mean_visc = 0.0, mean_gdot = 0.0;
    for (uint32_t i = 0; i < cpu->active_count(); ++i) {
        mean_visc += cpu->host().pressure_visc[i].y;
        mean_gdot += cpu->host().shear_rate[i];
    }
    mean_visc /= cpu->active_count();
    mean_gdot /= cpu->active_count();
    std::printf("    Couette shear: mean gamma_dot=%.1f 1/s, mean mu_eff=%.4f Pa*s (zero-shear=%.2f)\n",
                mean_gdot, mean_visc, pal.mats[0].visc_max);
    CHECK(mean_gdot > 15.0 && mean_visc < 0.25, "Shear-thinning viscosity drops substantially under shear");

    if (gpu) {
        ParityReport rep = compare_parity(cpu->host(), gpu->host(), 1e-4f, 1e-5f);
        CHECK(rep.passed, "Non-Newtonian Couette flow CPU vs CUDA parity < 1e-4");
    }
}

// 4. Coulomb Friction (Stiction vs Low-Friction Synovial Sliding) + Non-Adhering Two-Body Separation
void test_coulomb_friction_and_non_adhesion(bool run_gpu) {
    std::printf("[P1-Test 4] Coulomb Friction (Stiction vs Synovial mu=0.01) & Non-Adhesion\n");
    const float h  = 0.01f;
    const float dx = 0.5f * h;
    const float m  = 1500.0f * dx * dx * dx;
    const float theta = 20.0f * SM_PI / 180.0f; // tan(20 deg) = 0.364
    const float g = 9.80665f;

    auto run_incline = [&](float wall_mu, Backend b) {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1500.0f, 1e6f, wall_mu, wall_mu);
        pal.count = 1;

        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 128;
        cfg.feature_flags = FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.30f, 0.10f, 0.10f, 0};
        cfg.gravity = Float4{g * std::sin(theta), -g * std::cos(theta), 0, 0};
        cfg.smoothing_radius = h;
        cfg.wall_stiffness = 2.0e2f;
        cfg.wall_damping = 0.35f; // ~critical damping for m=1.875e-4, k=200 (2*sqrt(m*k)=0.387)
        cfg.wall_friction_mu = wall_mu;

        SoftMatterSolver s;
        s.init(cfg, pal);
        // Place at exact equilibrium wall penetration: pen_eq = m * g * cos(theta) / kw
        const float pen_eq = (m * g * std::cos(theta)) / cfg.wall_stiffness;
        s.add_particle(0.05f, 0.5f * h - pen_eq, 0.05f, 0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
        s.upload_to_device();
        const float dt = 1.0e-4f;
        const int steps = 500; // T = 0.05 s
        for (int step = 0; step < steps; ++step) s.step(dt);
        s.download_to_host();
        return s.host().pos_h[0].x - 0.05f;
    };

    const float dx_stick  = run_incline(0.50f, run_gpu ? Backend::CUDA : Backend::CPU_REF);
    const float dx_slide  = run_incline(0.01f, run_gpu ? Backend::CUDA : Backend::CPU_REF);
    const float T = 0.05f;
    const float expected_slide = 0.5f * g * (std::sin(theta) - 0.01f * std::cos(theta)) * T * T;
    std::printf("    Incline 20 deg (T=0.05s): stick_dx(mu=0.5)=%.6f m | slide_dx(mu=0.01)=%.6f m (analytic=%.6f m)\n",
                dx_stick, dx_slide, expected_slide);
    CHECK(std::fabs(dx_stick) < 2.0e-4f, "Static friction (mu=0.5 > tan 20 deg) arrests block via stiction");
    CHECK(std::fabs(dx_slide - expected_slide) / expected_slide < 0.12f,
          "Low-friction synovial sliding (mu=0.01) matches analytical g*(sin-mu*cos)");

    // Non-adhering two-body compression & clean rebound (zero fusion!)
    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1200.0f, 1e6f, 0.01f, 0.01f);
    pal.mats[0].contact_stiffness = 2.0e4f;
    pal.mats[0].contact_damping = 0.1f;
    pal.mats[0].adhesion_mask_lo = 0u; // non-adhering!
    pal.count = 1;

    SolverConfig cfg{};
    cfg.backend = run_gpu ? Backend::CUDA : Backend::CPU_REF;
    cfg.max_particles = 64;
    cfg.feature_flags = FEAT_CONTACT_FRICTION;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    SoftMatterSolver s;
    s.init(cfg, pal);
    // Body 1 moving right, Body 2 moving left -> collide head-on
    s.add_particle(0.046f, 0.05f, 0.05f,  0.5f, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
    s.add_particle(0.054f, 0.05f, 0.05f, -0.5f, 0, 0, m, h, 0, 2, 2, PFLAG_ACTIVE);
    s.upload_to_device();
    for (int step = 0; step < 200; ++step) s.step(1.0e-4f);
    s.download_to_host();
    const float sep = std::fabs(s.host().pos_h[0].x - s.host().pos_h[1].x);
    std::printf("    Non-adhering two-body collision final separation = %.5f m\n", sep);
    CHECK(sep > 0.008f, "Non-adhering solid bodies rebound cleanly with zero fusion");
}

// 5. Opt-In Sources & Sinks: Tap-and-Drain Open Flow + Exact Mass Conservation + Parity
void test_tap_and_drain_sources_sinks(bool run_gpu) {
    std::printf("[P1-Test 5] Opt-In Sources & Sinks: Tap-and-Drain Open Flow + Parity\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].viscosity = 0.01f;
    pal.count = 1;

    const float h  = 0.01f;
    const float dx = 0.5f * h;
    const float m  = 1000.0f * dx * dx * dx;

    auto setup = [&](Backend b) {
        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 2048;
        cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SOURCES_SINKS;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.10f, 0.12f, 0.10f, 0};
        cfg.smoothing_radius = h;

        auto s = std::make_unique<SoftMatterSolver>();
        s->init(cfg, pal);

        // Overhead tap emitter at y=0.10 pouring downward at 500 particles/s
        EmitterDesc tap{};
        tap.pos_radius       = Float4{0.05f, 0.10f, 0.05f, 0.008f};
        tap.vel_rate         = Float4{0.0f, -0.5f, 0.0f, 500.0f};
        tap.dir_temp         = Float4{0.0f, -1.0f, 0.0f, 320.0f};
        tap.mat_body_active  = Uint4{0u, 0u, 1u, 0u};
        tap.mass_h_moist_acc = Float4{m, h, 1.0f, 0.0f};
        s->add_emitter(tap);

        // Bottom drain sink box at y in [0.0, 0.018]
        SinkDesc drain{};
        drain.box_min   = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        drain.box_max   = Float4{0.10f, 0.018f, 0.10f, 0.0f};
        drain.flags_pad = Uint4{1u, INVALID_INDEX, 0u, 0u};
        s->add_sink(drain);

        s->upload_to_device();
        return s;
    };

    auto cpu = setup(Backend::CPU_REF);
    std::unique_ptr<SoftMatterSolver> gpu;
    if (run_gpu) gpu = setup(Backend::CUDA);

    // Run 1200 steps at CFL-safe dt=1.5e-4 s (0.18 s) so tap particles fall into drain and retire
    const float dt = 1.5e-4f;
    for (int step = 0; step < 1200; ++step) {
        cpu->step(dt);
        if (gpu) gpu->step(dt);
    }
    if (gpu) gpu->download_to_host();

    const SoftMatterStats sc = cpu->compute_stats();
    const double lhs = sc.total_mass_kg + sc.sunk_mass_kg;
    const double rhs = sc.emitted_mass_kg;
    const double mass_err = std::fabs(lhs - rhs) / std::max(rhs, 1e-12);
    std::printf("    CPU: emitted=%llu, sunk=%llu, active=%u, mass_balance_err=%.2e\n",
                (unsigned long long)sc.emitted_count, (unsigned long long)sc.sunk_count,
                sc.active_particles, mass_err);
    CHECK(sc.emitted_count >= 80 && sc.sunk_count >= 15, "Tap emits particles and drain retires them cleanly");
    CHECK(sc.active_particles + sc.sunk_count == sc.emitted_count, "Exact particle count balance (no pool leaks)");
    CHECK(mass_err < 1e-5, "Exact open-boundary mass conservation");
    {
        HealthMonitor mon; mon.capture_reference(*cpu, dx);
        HealthThresholds th{}; th.min_nn_ratio = 0.25f; th.min_median_nn_ratio = 0.50f;
        const HealthReport hr = mon.check(*cpu, dt, th);
        std::printf("    Tap-drain health: %s\n", hr.summary().c_str());
        CHECK(!hr.has_instability && hr.nan_inf_count == 0, "Tap-and-drain open flow numerically stable");
    }

    if (gpu) {
        const SoftMatterStats sg = gpu->compute_stats();
        std::printf("    GPU: emitted=%llu, sunk=%llu, active=%u\n",
                    (unsigned long long)sg.emitted_count, (unsigned long long)sg.sunk_count, sg.active_particles);
        CHECK(sg.emitted_count == sc.emitted_count && sg.sunk_count == sc.sunk_count,
              "GPU and CPU emit & retire identical counts");
        ParityReport rep = compare_parity(cpu->host(), gpu->host(), 5e-4f, 1e-5f);
        CHECK(rep.passed, "Tap-and-drain open flow CPU vs CUDA parity");
    }
}

// 6. Opt-In Hidden-State Diffusion: Thermal Conduction & Compartment-Confined Moisture
void test_hidden_state_diffusion(bool run_gpu) {
    std::printf("[P1-Test 6] Opt-In Hidden-State Diffusion (Heat + Compartment Moisture + Parity)\n");
    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1000.0f, 1e6f);
    pal.mats[0].specific_heat = 1000.0f;
    pal.mats[0].thermal_conductivity = 5.0e4f; // alpha = k/(rho*cp) = 5e-2 m^2/s for 8 ms diffusion benchmark
    pal.mats[0].moisture_diffusivity = 2.0e-2f;
    pal.mats[0].adhesion_mask_lo = 0u; // non-adhering across different surface_ids!
    pal.count = 1;

    const float h  = 0.015f;
    const float dx = 0.5f * h;
    const float m  = 1000.0f * dx * dx * dx;

    auto setup = [&](Backend b) {
        SolverConfig cfg{};
        cfg.backend = b;
        cfg.max_particles = 512;
        cfg.feature_flags = FEAT_STATE_DIFFUSION; // Pure diffusion (no fluid forces needed!)
        cfg.num_state_channels = 2;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.15f, 0.06f, 0.06f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = h;

        auto s = std::make_unique<SoftMatterSolver>();
        s->init(cfg, pal);

        // 12x3x3 bar along X: x < 6 is compartment 1 (wet=1.0), x >= 6 is compartment 2 (dry=0.0)
        // Left face (ix==0) is fixed hot heat bath (350 K); rest starts at 290 K
        for (int ix = 0; ix < 12; ++ix) {
            for (int iy = 0; iy < 3; ++iy) {
                for (int iz = 0; iz < 3; ++iz) {
                    const uint32_t surf_id = (ix < 6) ? 1u : 2u;
                    const uint32_t flags = (ix == 0 || ix == 11) ? (PFLAG_ACTIVE | PFLAG_FIXED) : PFLAG_ACTIVE;
                    const uint32_t idx = s->add_particle(0.02f + ix * dx, 0.02f + iy * dx, 0.02f + iz * dx,
                                                         0, 0, 0, m, h, 0, 1, surf_id, flags);
                    s->set_state_channel(idx, CHAN_TEMPERATURE, (ix == 0) ? 350.0f : 290.0f);
                    s->set_state_channel(idx, CHAN_MOISTURE, (ix < 3) ? 1.0f : 0.0f);
                }
            }
        }
        s->upload_to_device();
        return s;
    };

    auto cpu = setup(Backend::CPU_REF);
    std::unique_ptr<SoftMatterSolver> gpu;
    if (run_gpu) gpu = setup(Backend::CUDA);

    const float dt = 1.0e-4f;
    for (int step = 0; step < 80; ++step) {
        cpu->step(dt);
        if (gpu) gpu->step(dt);
    }
    if (gpu) gpu->download_to_host();

    // Verify heat diffused monotonically from left to right AND moisture stayed confined to compartment 1!
    double T_near = 0, T_mid = 0, T_far = 0;
    double W_comp1_mid = 0, W_comp2_max = 0;
    int c_near = 0, c_mid = 0, c_far = 0, c_w1 = 0;
    const auto& hb = cpu->host();
    for (uint32_t i = 0; i < hb.active_count; ++i) {
        const float x = hb.pos_h[i].x;
        const float T = cpu->get_state_channel(i, CHAN_TEMPERATURE);
        const float W = cpu->get_state_channel(i, CHAN_MOISTURE);
        const uint32_t surf_id = hb.mat_body_flags[i].z;
        if (x > 0.024f && x < 0.032f) { T_near += T; c_near++; }
        if (x > 0.050f && x < 0.062f) { T_mid  += T; c_mid++;  }
        if (x > 0.080f && x < 0.095f) { T_far  += T; c_far++;  }
        if (surf_id == 1u && x > 0.042f && x < 0.058f) { W_comp1_mid += W; c_w1++; }
        if (surf_id == 2u) { if (W > W_comp2_max) W_comp2_max = W; }
    }
    T_near /= std::max(c_near, 1);
    T_mid  /= std::max(c_mid, 1);
    T_far  /= std::max(c_far, 1);
    W_comp1_mid /= std::max(c_w1, 1);
    std::printf("    Heat profile: T_near=%.2f K > T_mid=%.2f K > T_far=%.2f K\n", T_near, T_mid, T_far);
    std::printf("    Moisture wicking: comp1_mid=%.4f (wicked!), comp2_max=%.6f (barrier blocked!)\n",
                W_comp1_mid, W_comp2_max);

    CHECK(T_near > T_mid && T_mid > T_far && T_near > 315.0,
          "Heat diffuses monotonically across thermal interface");
    CHECK(W_comp1_mid > 0.1 && W_comp2_max < 1e-6,
          "Moisture wicks within compartment 1 and is blocked by non-adhering compartment barrier");

    if (gpu) {
        ParityReport rep = compare_parity(cpu->host(), gpu->host(), 1e-4f, 1e-4f);
        std::printf("    Diffusion parity: max_state_abs=%.2e\n", rep.max_state_abs_err);
        CHECK(rep.passed, "Hidden-state diffusion CPU vs CUDA parity");
    }
}

} // namespace

int main(int argc, char** argv) {
    bool run_gpu = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) run_gpu = false;
    }

    test_hydrostatic_column(run_gpu);
    test_surface_tension_and_wetting(run_gpu);
    test_non_newtonian_shear_thinning(run_gpu);
    test_coulomb_friction_and_non_adhesion(run_gpu);
    test_tap_and_drain_sources_sinks(run_gpu);
    test_hidden_state_diffusion(run_gpu);

    if (g_failures == 0) {
        std::printf("\nALL PHASE 1 BENCHMARKS PASSED.\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nPHASE 1 BENCHMARKS FAILED (%d failures).\n", g_failures);
        return 1;
    }
}
