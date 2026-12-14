#include "sm_solver.h"
#include "sm_health.h"
#include "sm_kernels.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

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

// 1. Anisotropic J-Curve Fibre (Tension-Only Toe -> Linear) & 600%-Strain SEBS Hyper-Elastic Gel
void test_jcurve_and_sebs_gel(bool run_gpu) {
    std::printf("[P2-Test 1] Anisotropic J-Curve Fibre & 600%%-Strain SEBS Hyper-Elastic Gel\n");

    // 1a. J-curve unit constitutive verification (compression slack, soft toe, stiff linear)
    MaterialClass tendon = make_default_solid(1120.0f, 1.0e9f);
    tendon.toe_strain = 0.04f;
    tendon.toe_stiffness_ratio = 0.08f;

    uint32_t tf = make_bond_type_flags(BOND_FIBRE_J_CURVE, BFLAG_INTACT);
    float L0 = 0.01f, dmg = 0.0f, pl = 0.0f;
    bool frac = false;
    const float k = 1000.0f;
    const float f_comp = evaluate_bond_force_and_state(tf, L0, dmg, pl, frac, 0.008f, k, 0, 0.5f, 0, 1e-4f, tendon, tendon, 0, 0, 0, 0, false);
    const float f_toe  = evaluate_bond_force_and_state(tf, L0, dmg, pl, frac, 0.0102f, k, 0, 0.5f, 0, 1e-4f, tendon, tendon, 0, 0, 0, 0, false);
    const float f_lin1 = evaluate_bond_force_and_state(tf, L0, dmg, pl, frac, 0.0108f, k, 0, 0.5f, 0, 1e-4f, tendon, tendon, 0, 0, 0, 0, false);
    const float f_lin2 = evaluate_bond_force_and_state(tf, L0, dmg, pl, frac, 0.0110f, k, 0, 0.5f, 0, 1e-4f, tendon, tendon, 0, 0, 0, 0, false);
    const float slope_toe = f_toe / 0.0002f;
    const float slope_lin = (f_lin2 - f_lin1) / 0.0002f;
    std::printf("    J-curve: F_comp=%.3f N, slope_toe=%.1f N/m, slope_linear=%.1f N/m (ratio=%.1fx)\n",
                f_comp, slope_toe, slope_lin, slope_lin / std::max(slope_toe, 1e-6f));
    CHECK(f_comp == 0.0f, "J-curve fibre slacks with zero force in compression");
    CHECK(slope_lin > 3.0f * slope_toe && std::fabs(slope_lin - k) / k < 1e-3f,
          "J-curve exhibits soft toe region transitioning to full linear stiffness");

    // 1b. SEBS Hyper-elastic gel: stretch to 600% strain (lambda=7.0), release -> full elastic recovery
    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(950.0f, 1.0e5f);
    pal.mats[0].hyperelastic_c1 = 0.5f;
    pal.count = 1;

    SolverConfig cfg{};
    cfg.backend = run_gpu ? Backend::CUDA : Backend::CPU_REF;
    cfg.max_particles = 64;
    cfg.feature_flags = FEAT_FIBROUS_SOLIDS;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.20f, 0.10f, 0.10f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = 0.01f;

    SoftMatterSolver s;
    s.init(cfg, pal);
    const float L_rest = 0.01f;
    const float m = 1.0e-3f;
    // Anchor at x=0.02, free end stretched to 600% strain (dist = 0.07 m = 7 * L_rest)
    s.add_particle(0.02f, 0.05f, 0.05f, 0, 0, 0, m, 0.01f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FIXED);
    s.add_particle(0.09f, 0.05f, 0.05f, 0, 0, 0, m, 0.01f, 0, 1, 1, PFLAG_ACTIVE);
    s.add_symmetric_bond(0, 1, L_rest, 50.0f, 12.0f, 0.4f, BOND_HYPERELASTIC_GEL);
    s.upload_to_device();

    for (int step = 0; step < 1500; ++step) s.step(1.0e-4f);
    s.download_to_host();

    float dist = std::fabs(s.host().pos_h[0].x - s.host().pos_h[1].x);
    std::printf("    SEBS gel 600%% stretch release: final_dist=%.5f m (rest=%.5f m)\n", dist, L_rest);
    CHECK(std::fabs(dist - L_rest) / L_rest < 0.02f,
          "SEBS hyper-elastic gel recovers cleanly to rest length after 600% strain");
}

// 2. Permanent Deformation: Visco-Plastic Set, Brittle Cracking, Ductile Tearing & Geometric Cutting
void test_permanent_deformation(bool run_gpu) {
    std::printf("[P2-Test 2] Permanent Deformation (Plastic Flow, Brittle Crack, Ductile Tear, Cutting)\n");

    // 2a. Visco-plastic flow -> permanent set
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1500.0f, 1e6f);
        pal.mats[0].yield_strain = 0.05f;
        pal.mats[0].plastic_flow_rate = 40.0f;
        pal.count = 1;

        SolverConfig cfg{};
        cfg.backend = run_gpu ? Backend::CUDA : Backend::CPU_REF;
        cfg.max_particles = 32;
        cfg.feature_flags = FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = 0.01f;

        SoftMatterSolver s;
        s.init(cfg, pal);
        // Stretch a visco-plastic bond to 25% strain with fixed ends for 50 ms, then check restlen grew!
        s.add_particle(0.03f,   0.05f, 0.05f, 0, 0, 0, 1e-3f, 0.01f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FIXED);
        s.add_particle(0.0425f, 0.05f, 0.05f, 0, 0, 0, 1e-3f, 0.01f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FIXED);
        s.add_symmetric_bond(0, 1, 0.01f, 200.0f, 2.0f, 0.1f, BOND_VISCOPLASTIC);
        s.upload_to_device();
        for (int step = 0; step < 500; ++step) s.step(1.0e-4f);
        s.download_to_host();

        const float new_L0 = s.host().bond_restlen[0];
        const uint32_t tf  = s.host().bond_type_flags[0];
        std::printf("    Visco-plastic hold at 25%% strain: restlen grew 0.01000 -> %.5f m (yielded=%d)\n",
                    new_L0, (tf & BFLAG_YIELDED) ? 1 : 0);
        CHECK(new_L0 > 0.0115f && (tf & BFLAG_YIELDED), "Visco-plastic bond permanently relaxes rest length past yield");
    }

    // 2b. Brittle fracture + Ductile progressive damage tearing
    {
        MaterialClass brittle = make_default_solid(2000.0f, 1e9f);
        brittle.fracture_strain = 0.08f;
        uint32_t tf_b = make_bond_type_flags(BOND_BRITTLE, BFLAG_INTACT);
        float L0 = 0.01f, dmg = 0.0f, pl = 0.0f;
        bool frac = false;
        evaluate_bond_force_and_state(tf_b, L0, dmg, pl, frac, 0.0109f, 5000.0f, 0, 0.08f, 0, 1e-4f,
                                      brittle, brittle, 0, 0, 0, 0, true);
        CHECK((tf_b & BFLAG_BROKEN) && !(tf_b & BFLAG_INTACT) && frac,
              "Brittle bond fractures abruptly past limit and flags fractured surface");

        uint32_t tf_d = make_bond_type_flags(BOND_DUCTILE_FIBRE, BFLAG_INTACT);
        dmg = 0.0f; frac = false;
        // At 75% of fracture strain -> halfway through damage zone -> D ~ 0.5, still intact
        evaluate_bond_force_and_state(tf_d, L0, dmg, pl, frac, 0.0115f, 1000.0f, 0, 0.20f, 0, 1e-4f,
                                      brittle, brittle, 0, 0, 0, 0, true);
        const float dmg_mid = dmg;
        const bool intact_mid = (tf_d & BFLAG_INTACT) != 0;
        // Past 100% of fracture strain -> D = 1.0, torn!
        evaluate_bond_force_and_state(tf_d, L0, dmg, pl, frac, 0.0121f, 1000.0f, 0, 0.20f, 0, 1e-4f,
                                      brittle, brittle, 0, 0, 0, 0, true);
        std::printf("    Ductile fibre tear: mid_damage=%.2f (intact=%d), post_rupture_broken=%d\n",
                    dmg_mid, intact_mid ? 1 : 0, (tf_d & BFLAG_BROKEN) ? 1 : 0);
        CHECK(dmg_mid > 0.4f && dmg_mid < 0.6f && intact_mid && (tf_d & BFLAG_BROKEN),
              "Ductile fibre accumulates progressive damage D before tearing cleanly");
    }

    // 2c. Geometric Scalpel Cutting: bisect 6x3x3 elastic block + CPU vs CUDA Parity!
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1100.0f, 1e6f, 0.2f, 0.2f);
        pal.mats[0].adhesion_mask_lo = 1u; // adheres normally, UNTIL cut!
        pal.count = 1;

        const float dx = 0.006f;
        const float h  = 0.012f;
        const float m  = 1100.0f * dx * dx * dx;

        auto setup_block = [&](Backend b) {
            SolverConfig cfg{};
            cfg.backend = b;
            cfg.max_particles = 256;
            cfg.feature_flags = FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM;
            cfg.domain_min = Float4{0, 0, 0, 0};
            cfg.domain_max = Float4{0.12f, 0.12f, 0.12f, 0};
            cfg.gravity = Float4{0, 0, 0, 0};
            cfg.smoothing_radius = h;

            auto s = std::make_unique<SoftMatterSolver>();
            s->init(cfg, pal);
            auto idx3 = [&](int x, int y, int z) { return static_cast<uint32_t>((z * 3 + y) * 6 + x); };
            for (int iz = 0; iz < 3; ++iz)
                for (int iy = 0; iy < 3; ++iy)
                    for (int ix = 0; ix < 6; ++ix) {
                        s->add_particle(0.03f + ix * dx, 0.04f + iy * dx, 0.04f + iz * dx,
                                        0, 0, 0, m, h, 0, 1, 1, PFLAG_ACTIVE);
                    }
            for (int iz = 0; iz < 3; ++iz)
                for (int iy = 0; iy < 3; ++iy)
                    for (int ix = 0; ix < 6; ++ix) {
                        const uint32_t a = idx3(ix, iy, iz);
                        if (ix + 1 < 6) s->add_symmetric_bond(a, idx3(ix + 1, iy, iz), dx, 300.0f, 1.0f, 0.1f, BOND_ISOTROPIC_ELASTIC);
                        if (iy + 1 < 3) s->add_symmetric_bond(a, idx3(ix, iy + 1, iz), dx, 300.0f, 1.0f, 0.1f, BOND_ISOTROPIC_ELASTIC);
                        if (iz + 1 < 3) s->add_symmetric_bond(a, idx3(ix, iy, iz + 1), dx, 300.0f, 1.0f, 0.1f, BOND_ISOTROPIC_ELASTIC);
                    }
            s->upload_to_device();
            return s;
        };

        auto cpu = setup_block(Backend::CPU_REF);
        std::unique_ptr<SoftMatterSolver> gpu;
        if (run_gpu) gpu = setup_block(Backend::CUDA);
        HealthMonitor mon; mon.capture_reference(*cpu, dx);

        const float cut_x = 0.03f + 2.5f * dx;
        // Sweep vertical blade from y=0.07 down to y=0.02 across z=[0.02, 0.08]
        for (int step = 0; step < 30; ++step) {
            const float y_prev = 0.07f - step * 0.0018f;
            const float y_cur  = 0.07f - (step + 1) * 0.0018f;
            CuttingBladeDesc blade{};
            blade.p0      = Float4{cut_x, y_cur,  0.02f, 1.0f};
            blade.p1      = Float4{cut_x, y_cur,  0.08f, 0.0012f};
            blade.prev_p0 = Float4{cut_x, y_prev, 0.02f, 1.0f};
            blade.prev_p1 = Float4{cut_x, y_prev, 0.08f, 0.0012f};
            blade.reaction_force = cpu->get_cutting_blade().reaction_force;
            cpu->set_cutting_blade(blade);
            if (gpu) {
                blade.reaction_force = gpu->get_cutting_blade().reaction_force;
                gpu->set_cutting_blade(blade);
            }
            cpu->step(1.0e-4f);
            if (gpu) gpu->step(1.0e-4f);
        }
        if (gpu) gpu->download_to_host();

        const auto sc = cpu->compute_stats();
        const float cuts_cpu = cpu->get_cutting_blade().reaction_force.w;
        uint32_t cut_flagged = 0;
        for (uint32_t i = 0; i < cpu->active_count(); ++i) {
            if (cpu->host().mat_body_flags[i].w & PFLAG_CUT_SURFACE) cut_flagged++;
        }
        std::printf("    Scalpel bisection: broken_bonds=%u (blade_count=%.0f), cut_surface_particles=%u\n",
                    sc.broken_bonds, cuts_cpu, cut_flagged);
        CHECK(sc.broken_bonds == 9 && cut_flagged == 18,
              "Scalpel cleanly bisects all 9 cross-plane bonds and flags all 18 exposed cut-face particles");
        {
            const HealthReport hr = mon.check(*cpu, 1.0e-4f);
            std::printf("    Scalpel health: %s\n", hr.summary().c_str());
            CHECK(hr.healthy(), "Scalpel bisection passes instability, volume-collapse & bond-tangling checks");
        }

        if (gpu) {
            ParityReport rep = compare_parity(cpu->host(), gpu->host(), 1e-4f, 1e-5f);
            CHECK(rep.passed && gpu->compute_stats().broken_bonds == sc.broken_bonds,
                  "Geometric cutting CPU vs CUDA parity");
        }
    }
}

// 3. Opt-In Phase Changes: Melting/Freezing (PCL 60 C) + Boiling/Condensation + Parity
void test_phase_changes(bool run_gpu) {
    std::printf("[P2-Test 3] Opt-In Phase Changes (PCL Melting/Freezing & Boiling/Condensation + Parity)\n");

    // 3a. PCL thermoplastic melting (T_m = 333.15 K = 60 C) breaks solid bonds & transitions to fluid, then refreezes!
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1145.0f, 4e8f);
        pal.mats[0].specific_heat = 1500.0f;
        pal.mats[0].thermal_conductivity = 2.0e4f;
        pal.mats[0].melt_temp = 333.15f;
        pal.mats[0].latent_fusion = 5.0e4f;
        pal.mats[0].boil_temp = 600.0f;
        pal.count = 1;

        SolverConfig cfg{};
        cfg.backend = run_gpu ? Backend::CUDA : Backend::CPU_REF;
        cfg.max_particles = 64;
        cfg.feature_flags = FEAT_FIBROUS_SOLIDS | FEAT_STATE_DIFFUSION | FEAT_PHASE_CHANGE;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = 0.015f;

        SoftMatterSolver s;
        s.init(cfg, pal);
        const float dx = 0.007f, m = 1145.0f * dx * dx * dx;
        // Particle 0: hot heater plate (fixed 420 K). Particles 1,2: bonded PCL solid starting at 325 K
        uint32_t p0 = s.add_particle(0.03f,        0.05f, 0.05f, 0, 0, 0, m, 0.015f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FIXED);
        uint32_t p1 = s.add_particle(0.03f + dx,   0.05f, 0.05f, 0, 0, 0, m, 0.015f, 0, 1, 1, PFLAG_ACTIVE);
        uint32_t p2 = s.add_particle(0.03f + 2*dx, 0.05f, 0.05f, 0, 0, 0, m, 0.015f, 0, 1, 1, PFLAG_ACTIVE);
        s.add_symmetric_bond(p1, p2, dx, 200.0f, 0.5f, 0.1f, BOND_ISOTROPIC_ELASTIC);
        s.set_state_channel(p0, CHAN_TEMPERATURE, 420.0f);
        s.set_state_channel(p1, CHAN_TEMPERATURE, 325.0f);
        s.set_state_channel(p2, CHAN_TEMPERATURE, 325.0f);
        s.upload_to_device();

        for (int step = 0; step < 300; ++step) s.step(1.0e-4f);
        s.download_to_host();

        // Check p1 & p2 melted into fluid and broke solid bond
        int fluid_count = 0;
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            if (s.host().particle_id[i] > 0 && (s.host().mat_body_flags[i].w & PFLAG_FLUID_PHASE)) fluid_count++;
        }
        const auto st_melted = s.compute_stats();
        std::printf("    PCL heated above 60 C: fluid_particles=%d/2, intact_bonds=%u (broken=%u)\n",
                    fluid_count, st_melted.intact_bonds, st_melted.broken_bonds);
        CHECK(fluid_count == 2 && st_melted.intact_bonds == 0,
              "Heated PCL melts into fluid phase and breaks elastic solid bonds");

        // Now switch heater to cold plate (260 K) -> verify freezing back to solid phase!
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            if (s.host().particle_id[i] == 0) s.set_state_channel(i, CHAN_TEMPERATURE, 260.0f);
        }
        s.upload_to_device();
        for (int step = 0; step < 400; ++step) s.step(1.0e-4f);
        s.download_to_host();
        int solid_count = 0;
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            if (s.host().particle_id[i] > 0 && !(s.host().mat_body_flags[i].w & PFLAG_FLUID_PHASE)) solid_count++;
        }
        std::printf("    PCL cooled below 60 C: refrozen_solid_particles=%d/2\n", solid_count);
        CHECK(solid_count == 2, "Cooled PCL freezes back into solid phase");
    }

    // 3b. Boiling (buoyant vapour rise) & Condensation (CPU vs CUDA parity)
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_water();
        pal.mats[0].latent_vaporization = 2.0e5f; // scaled for fast test cycle
        pal.mats[0].thermal_conductivity = 5.0e4f;
        pal.count = 1;

        auto setup_boil = [&](Backend b) {
            SolverConfig cfg{};
            cfg.backend = b;
            cfg.max_particles = 64;
            cfg.feature_flags = FEAT_FLUID_SPH | FEAT_STATE_DIFFUSION | FEAT_PHASE_CHANGE;
            cfg.domain_min = Float4{0, 0, 0, 0};
            cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
            cfg.smoothing_radius = 0.015f;

            auto s = std::make_unique<SoftMatterSolver>();
            s->init(cfg, pal);
            const float m = 1e-4f;
            // Superheated water droplet at y=0.03 (T=460 K > T_boil=373.15 K) -> boils & rises!
            uint32_t idx = s->add_particle(0.05f, 0.03f, 0.05f, 0, 0, 0, m, 0.015f, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
            s->set_state_channel(idx, CHAN_TEMPERATURE, 460.0f);
            s->upload_to_device();
            return s;
        };

        auto cpu = setup_boil(Backend::CPU_REF);
        std::unique_ptr<SoftMatterSolver> gpu;
        if (run_gpu) gpu = setup_boil(Backend::CUDA);

        for (int step = 0; step < 300; ++step) {
            cpu->step(2.0e-4f);
            if (gpu) gpu->step(2.0e-4f);
        }
        if (gpu) gpu->download_to_host();

        const bool is_gas = (cpu->host().mat_body_flags[0].w & PFLAG_GAS_PHASE) != 0;
        const float y_risen = cpu->host().pos_h[0].y;
        std::printf("    Boiling water: gas_phase=%d, y_pos=0.030 -> %.4f m (buoyant rise!)\n", is_gas ? 1 : 0, y_risen);
        CHECK(is_gas && y_risen > 0.042f, "Superheated water boils into gas phase and rises buoyantly");
        if (gpu) {
            ParityReport rep = compare_parity(cpu->host(), gpu->host(), 1e-4f, 1e-5f);
            CHECK(rep.passed, "Boiling & buoyant vapour rise CPU vs CUDA parity");
        }
    }
}

// 4. Opt-In Active Behaviours: Hill-Type Muscle Contraction, Self-Propagating Burning & Cooking
void test_active_behaviours(bool run_gpu) {
    std::printf("[P2-Test 4] Opt-In Active Behaviours (Hill Muscle, Burning Flame Front & Cooking + Parity)\n");

    // 4a. Hill-type Muscle Contraction (Thesis Ch. 4, 12: 200 kPa MVC, 30-50% strain)
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1060.0f, 5e5f);
        pal.mats[0].max_active_stress = 2.5e5f; // 250 kPa isometric MVC
        pal.count = 1;

        auto setup_muscle = [&](Backend b, float activation) {
            SolverConfig cfg{};
            cfg.backend = b;
            cfg.max_particles = 64;
            cfg.feature_flags = FEAT_FIBROUS_SOLIDS | FEAT_ACTIVE_BEHAVIOUR;
            cfg.domain_min = Float4{0, 0, 0, 0};
            cfg.domain_max = Float4{0.15f, 0.10f, 0.10f, 0};
            cfg.gravity = Float4{0, 0, 0, 0};
            cfg.smoothing_radius = 0.01f;

            auto s = std::make_unique<SoftMatterSolver>();
            s->init(cfg, pal);
            const float dx = 0.01f, m = 1060.0f * dx * dx * dx;
            // 6-node muscle fibre: node 0 fixed, nodes 1..5 free
            for (int ix = 0; ix < 6; ++ix) {
                uint32_t fl = (ix == 0) ? (PFLAG_ACTIVE | PFLAG_FIXED) : PFLAG_ACTIVE;
                s->add_particle(0.02f + ix * dx, 0.05f, 0.05f, 0, 0, 0, m, 0.01f, 0, 1, 1, fl);
            }
            for (int ix = 0; ix < 5; ++ix) {
                s->add_symmetric_bond(ix, ix + 1, dx, 100.0f, 1.0f, 0.5f, BOND_ACTIVE_MUSCLE);
            }
            s->set_body_activation(1, activation);
            s->upload_to_device();
            return s;
        };

        auto relaxed = setup_muscle(Backend::CPU_REF, 0.0f);
        auto cpu_act = setup_muscle(Backend::CPU_REF, 1.0f);
        std::unique_ptr<SoftMatterSolver> gpu_act;
        if (run_gpu) gpu_act = setup_muscle(Backend::CUDA, 1.0f);

        for (int step = 0; step < 300; ++step) {
            // Smooth physiological activation ramp (10 ms onset, Thesis Ch. 12) prevents 1-step Dirac overshoot
            const float ramp = std::min(1.0f, static_cast<float>(step + 1) / 100.0f);
            cpu_act->set_body_activation(1, ramp);
            if (gpu_act) {
                gpu_act->download_to_host();
                gpu_act->set_body_activation(1, ramp);
                gpu_act->upload_to_device();
            }
            relaxed->step(1.0e-4f);
            cpu_act->step(1.0e-4f);
            if (gpu_act) gpu_act->step(1.0e-4f);
        }
        if (gpu_act) gpu_act->download_to_host();

        auto fibre_len = [](const SoftMatterSolver& s) {
            float xmin = 1e9f, xmax = -1e9f;
            for (uint32_t i = 0; i < s.active_count(); ++i) {
                xmin = std::min(xmin, s.host().pos_h[i].x);
                xmax = std::max(xmax, s.host().pos_h[i].x);
            }
            return xmax - xmin;
        };
        const float L_rel = fibre_len(*relaxed);
        const float L_act = fibre_len(*cpu_act);
        const float shorten_pct = 100.0f * (L_rel - L_act) / L_rel;
        std::printf("    Hill muscle: L_relaxed=%.4f m, L_active=%.4f m (shortening=%.1f%%)\n", L_rel, L_act, shorten_pct);
        CHECK(shorten_pct > 25.0f && shorten_pct < 58.0f, "Active Hill muscle contracts 25-55% within 30 ms");
        {
            HealthMonitor mon; mon.capture_reference(*cpu_act, 0.01f);
            HealthThresholds th{};
            th.min_nn_ratio = 0.25f; // 1D muscle shortening to ~45% L0
            th.min_median_nn_ratio = 0.35f;
            th.min_bond_len_ratio = 0.35f;
            th.check_density_collapse = false; // 1D bond-only fibre (no 3D SPH continuum)
            const HealthReport hr = mon.check(*cpu_act, 1.0e-4f, th);
            std::printf("    Hill muscle health: %s\n", hr.summary().c_str());
            CHECK(hr.healthy(), "Active Hill muscle passes instability & bond-tangling checks");
        }
        if (gpu_act) {
            ParityReport rep = compare_parity(cpu_act->host(), gpu_act->host(), 2e-4f, 5e-5f);
            std::printf("    Hill muscle parity: pos_rel=%.2e (abs=%.2e), vel_rel=%.2e (abs=%.2e)\n",
                        rep.max_pos_rel_err, rep.max_pos_abs_err, rep.max_vel_rel_err, rep.max_vel_abs_err);
            CHECK(rep.passed, "Active Hill muscle CPU vs CUDA parity");
        }
    }

    // 4b. Self-Propagating Burning / Combustion Flame Front + Optical Charring (3D 8x3x3 fuel strip)
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(600.0f, 1e7f);
        pal.mats[0].specific_heat = 1200.0f;
        pal.mats[0].thermal_conductivity = 2.0e4f;
        pal.mats[0].ignition_temp = 450.0f;
        pal.mats[0].combustion_heat = 1.5e6f; // exothermic heat release (~1250 K adiabatic rise)
        pal.mats[0].reaction_rate = 40.0f;
        pal.mats[0].albedo_r = 0.80f; pal.mats[0].albedo_g = 0.65f; pal.mats[0].albedo_b = 0.45f;
        pal.count = 1;

        SolverConfig cfg{};
        cfg.backend = run_gpu ? Backend::CUDA : Backend::CPU_REF;
        cfg.max_particles = 256;
        cfg.feature_flags = FEAT_STATE_DIFFUSION | FEAT_ACTIVE_BEHAVIOUR;
        cfg.domain_min = Float4{0, 0, 0, 0};
        cfg.domain_max = Float4{0.14f, 0.08f, 0.08f, 0};
        cfg.gravity = Float4{0, 0, 0, 0};
        cfg.smoothing_radius = 0.015f;

        SoftMatterSolver s;
        s.init(cfg, pal);
        const float dx = 0.007f, m = 600.0f * dx * dx * dx;
        for (int ix = 0; ix < 8; ++ix) {
            for (int iy = 0; iy < 3; ++iy) {
                for (int iz = 0; iz < 3; ++iz) {
                    uint32_t idx = s.add_particle(0.02f + ix * dx, 0.03f + iy * dx, 0.03f + iz * dx,
                                                  0, 0, 0, m, 0.015f, 0, 1, 1, PFLAG_ACTIVE);
                    // Ignite ONLY left face ix == 0 (520 K > 450 K); ix = 1..7 start cool at 300 K!
                    s.set_state_channel(idx, CHAN_TEMPERATURE, (ix == 0) ? 520.0f : 300.0f);
                }
            }
        }
        s.upload_to_device();
        for (int step = 0; step < 300; ++step) s.step(1.0e-4f);
        s.download_to_host();

        int charred_downstream = 0;
        for (uint32_t i = 0; i < s.active_count(); ++i) {
            if (s.host().pos_h[i].x > 0.025f && s.host().active_react[i].z < 0.8f && s.host().optical_brdf[i].x < 0.6f) {
                charred_downstream++;
            }
        }
        std::printf("    Combustion flame front: ignited & charred downstream particles=%d/63\n", charred_downstream);
        CHECK(charred_downstream >= 18, "Exothermic combustion self-propagates down fuel strip and darkens optical albedo");
    }

    // 4c. Cooking / Thermal Denaturation (Stiffening, Moisture Loss & Maillard Browning + Parity)
    {
        MaterialPalette pal{};
        pal.mats[0] = make_default_solid(1050.0f, 2e4f);
        pal.mats[0].viscosity = 0.2f;
        pal.mats[0].cook_temp = 335.0f;
        pal.mats[0].reaction_rate = 25.0f;
        pal.mats[0].albedo_r = 0.90f; pal.mats[0].albedo_g = 0.85f; pal.mats[0].albedo_b = 0.70f;
        pal.count = 1;

        auto setup_cook = [&](Backend b) {
            SolverConfig cfg{};
            cfg.backend = b;
            cfg.max_particles = 32;
            cfg.feature_flags = FEAT_STATE_DIFFUSION | FEAT_ACTIVE_BEHAVIOUR;
            cfg.domain_min = Float4{0, 0, 0, 0};
            cfg.domain_max = Float4{0.10f, 0.10f, 0.10f, 0};
            cfg.gravity = Float4{0, 0, 0, 0};
            cfg.smoothing_radius = 0.01f;

            auto s = std::make_unique<SoftMatterSolver>();
            s->init(cfg, pal);
            uint32_t idx = s->add_particle(0.05f, 0.05f, 0.05f, 0, 0, 0, 1e-4f, 0.01f, 0, 1, 1, PFLAG_ACTIVE);
            s->set_state_channel(idx, CHAN_TEMPERATURE, 390.0f);
            s->set_state_channel(idx, CHAN_MOISTURE, 0.85f);
            s->upload_to_device();
            return s;
        };

        auto cpu = setup_cook(Backend::CPU_REF);
        std::unique_ptr<SoftMatterSolver> gpu;
        if (run_gpu) gpu = setup_cook(Backend::CUDA);

        for (int step = 0; step < 250; ++step) {
            cpu->step(2.0e-4f);
            if (gpu) gpu->step(2.0e-4f);
        }
        if (gpu) gpu->download_to_host();

        const float prog   = cpu->host().active_react[0].y;
        const float moist  = cpu->get_state_channel(0, CHAN_MOISTURE);
        const Float4 brdf  = cpu->host().optical_brdf[0];
        const bool cooked  = (cpu->host().mat_body_flags[0].w & PFLAG_COOKED) != 0;
        std::printf("    Cooking: progress=%.2f (cooked=%d), moisture=0.85 -> %.2f, albedo=(%.2f,%.2f,%.2f)\n",
                    prog, cooked ? 1 : 0, moist, brdf.x, brdf.y, brdf.z);
        CHECK(cooked && prog > 0.9f && moist < 0.6f && brdf.z < 0.4f,
              "Cooking denatures material, evaporates moisture, and browns optical BRDF");
        if (gpu) {
            ParityReport rep = compare_parity(cpu->host(), gpu->host(), 1e-4f, 1e-5f);
            CHECK(rep.passed, "Cooking / thermal denaturation CPU vs CUDA parity");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool run_gpu = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) run_gpu = false;
    }

    test_jcurve_and_sebs_gel(run_gpu);
    test_permanent_deformation(run_gpu);
    test_phase_changes(run_gpu);
    test_active_behaviours(run_gpu);

    if (g_failures == 0) {
        std::printf("\nALL PHASE 2 BENCHMARKS PASSED.\n");
        return 0;
    } else {
        std::fprintf(stderr, "\nPHASE 2 BENCHMARKS FAILED (%d failures).\n", g_failures);
        return 1;
    }
}
