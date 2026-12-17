#include "sm_solver.h"
#include "sm_health.h"
#include "sm_kernels.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace sm;

namespace {

struct PvdSeries {
    fs::path dir;
    std::string name;
    std::vector<std::pair<double, std::string>> entries;

    void init(const fs::path& out_root, const std::string& demo_name) {
        name = demo_name;
        dir  = out_root / demo_name;
        fs::create_directories(dir);
        entries.clear();
    }

    std::string next_frame_path(int frame_idx, double sim_time_s, const std::string& prefix = "frame_") {
        std::ostringstream oss;
        oss << prefix << std::setw(4) << std::setfill('0') << frame_idx << ".vtp";
        const std::string fname = oss.str();
        if (prefix == "frame_") {
            entries.emplace_back(sim_time_s, fname);
        }
        return (dir / fname).string();
    }

    void write_pvd(const std::string& pvd_suffix = "") const {
        const fs::path pvd_path = dir / (name + pvd_suffix + ".pvd");
        std::ofstream out(pvd_path);
        out << "<?xml version=\"1.0\"?>\n";
        out << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
        out << "  <Collection>\n";
        out << std::setprecision(6);
        for (const auto& kv : entries) {
            out << "    <DataSet timestep=\"" << kv.first << "\" group=\"\" part=\"0\" file=\"" << kv.second << "\"/>\n";
        }
        out << "  </Collection>\n";
        out << "</VTKFile>\n";
    }
};

void export_blade_vtp(const std::string& path, const CuttingBladeDesc& b) {
    std::ofstream out(path);
    out << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
        << "  <PolyData>\n"
        << "    <Piece NumberOfPoints=\"2\" NumberOfVerts=\"0\" NumberOfLines=\"1\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
        << "      <Points><DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n"
        << b.p0.x << " " << b.p0.y << " " << b.p0.z << "\n"
        << b.p1.x << " " << b.p1.y << " " << b.p1.z << "\n"
        << "      </DataArray></Points>\n"
        << "      <Lines>\n"
        << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">0 1</DataArray>\n"
        << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">2</DataArray>\n"
        << "      </Lines>\n"
        << "    </Piece>\n"
        << "  </PolyData>\n"
        << "</VTKFile>\n";
}

// Helper: add 3D bonded lattice block with optional distinct X-fibre vs transverse/diagonal matrix bond type
uint32_t add_bonded_block(SoftMatterSolver& s,
                          float x0, float y0, float z0,
                          int nx, int ny, int nz, float dx, float h, float mass,
                          uint32_t mat_id, uint32_t body_id, uint32_t surf_id,
                          float k_axial, float k_diag, float limit_strain, float damping,
                          uint32_t bond_type_x,
                          uint32_t base_flags = PFLAG_ACTIVE,
                          uint32_t bond_type_yz_diag = INVALID_INDEX) {
    const uint32_t mat_btype = (bond_type_yz_diag == INVALID_INDEX) ? bond_type_x : bond_type_yz_diag;
    const uint32_t base = s.active_count();
    auto idx3 = [&](int x, int y, int z) {
        return base + static_cast<uint32_t>((z * ny + y) * nx + x);
    };
    for (int iz = 0; iz < nz; ++iz)
        for (int iy = 0; iy < ny; ++iy)
            for (int ix = 0; ix < nx; ++ix)
                s.add_particle(x0 + ix * dx, y0 + iy * dx, z0 + iz * dx,
                               0, 0, 0, mass, h, mat_id, body_id, surf_id, base_flags);

    const float diag_len = dx * std::sqrt(2.0f);
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                const uint32_t a = idx3(ix, iy, iz);
                if (ix + 1 < nx) s.add_symmetric_bond(a, idx3(ix + 1, iy, iz), dx, k_axial, limit_strain, damping, bond_type_x);
                if (iy + 1 < ny) s.add_symmetric_bond(a, idx3(ix, iy + 1, iz), dx, k_axial, 2.0f, damping, mat_btype);
                if (iz + 1 < nz) s.add_symmetric_bond(a, idx3(ix, iy, iz + 1), dx, k_axial, 2.0f, damping, mat_btype);
                if (k_diag > 0.0f) {
                    const uint32_t xdiag_btype = (bond_type_x == BOND_BRITTLE || bond_type_x == BOND_DUCTILE_FIBRE)
                        ? bond_type_x : mat_btype;
                    const float xdiag_lim = (xdiag_btype == bond_type_x) ? limit_strain : 2.0f;
                    if (ix + 1 < nx && iy + 1 < ny)
                        s.add_symmetric_bond(a, idx3(ix + 1, iy + 1, iz), diag_len, k_diag, xdiag_lim, damping * 0.5f, xdiag_btype);
                    if (ix + 1 < nx && iz + 1 < nz)
                        s.add_symmetric_bond(a, idx3(ix + 1, iy, iz + 1), diag_len, k_diag, xdiag_lim, damping * 0.5f, xdiag_btype);
                    if (iy + 1 < ny && iz + 1 < nz)
                        s.add_symmetric_bond(a, idx3(ix, iy + 1, iz + 1), diag_len, k_diag, 2.0f, damping * 0.5f, mat_btype);
                }
            }
        }
    }
    return base;
}

struct DemoHealthTracker {
    HealthMonitor monitor;
    HealthThresholds thresh;
    int unhealthy_frames = 0;
    float worst_speed = 0.0f;
    float worst_min_nn = 1e9f;
    float worst_rho = 0.0f;
    uint32_t max_inv_triads = 0;
    uint32_t max_crossed = 0;
    std::string first_issue;

    void init(const SoftMatterSolver& s, float dx, const HealthThresholds& th = HealthThresholds{}) {
        thresh = th;
        monitor.capture_reference(s, dx);
    }

    void check_frame(const SoftMatterSolver& s, float dt, int frame) {
        const HealthReport r = monitor.check(s, dt, thresh);
        if (r.max_speed > worst_speed) worst_speed = r.max_speed;
        if (r.min_nn_ratio < worst_min_nn) worst_min_nn = r.min_nn_ratio;
        if (r.max_density_ratio > worst_rho) worst_rho = r.max_density_ratio;
        if (r.inverted_triads > max_inv_triads) max_inv_triads = r.inverted_triads;
        if (r.crossed_bond_pairs > max_crossed) max_crossed = r.crossed_bond_pairs;
        if (!r.healthy()) {
            unhealthy_frames++;
            if (first_issue.empty()) {
                first_issue = "frame " + std::to_string(frame) + ": " + r.summary();
            }
        }
    }

    bool print_and_ok() const {
        std::printf("  Health: %s | vmax=%.2f m/s, min_nn=%.2fx, max_rho=%.2fx, inv_triads=%u, crossed=%u\n",
                    unhealthy_frames == 0 ? "PASS" : "FAIL",
                    worst_speed, worst_min_nn, worst_rho, max_inv_triads, max_crossed);
        if (!first_issue.empty()) {
            std::printf("    First alert -> %s\n", first_issue.c_str());
        }
        return unhealthy_frames == 0;
    }
};

int g_health_failures = 0;

// ===========================================================================
// Demo 1: 3D Dam Break (Wendland C2 SPH Fluid + Surface Tension)
// ===========================================================================
void demo_dam_break(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 1/8] dam_break (Wendland C2 SPH + Surface Tension)\n");
    PvdSeries pvd; pvd.init(out_root, "01_dam_break");

    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].viscosity = 0.02f;
    pal.mats[0].eos_stiffness = 3.0e4f;
    pal.mats[0].surface_tension = 0.05f;
    pal.count = 1;

    const float dx = 0.006f;
    const float h  = 2.1f * dx;
    const float m  = 1000.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 16384;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SURFACE_TENSION;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.28f, 0.20f, 0.12f, 0};
    cfg.smoothing_radius = h;
    cfg.wall_stiffness = 3.0e3f;
    cfg.wall_damping = 1.5f;

    SoftMatterSolver s;
    s.init(cfg, pal);
    const float margin = 0.5f * h;
    // 14 x 20 x 14 = 3,920 water particles
    for (int iy = 0; iy < 20; ++iy)
        for (int iz = 0; iz < 14; ++iz)
            for (int ix = 0; ix < 14; ++ix)
                s.add_particle(margin + ix * dx, margin + iy * dx, margin + iz * dx,
                               0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);

    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();
    const float dt = 1.0e-4f;
    const int n_frames = 70;
    const int substeps = 50; // 5 ms/frame -> 0.35 s total
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", n_frames + 1, s.active_count(), (pvd.dir / "01_dam_break.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 2: Tap-and-Drain Open Flow (Opt-In FEAT_SOURCES_SINKS + Thermal Mixing)
// ===========================================================================
void demo_tap_and_drain(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 2/8] tap_and_drain (Opt-In Sources & Sinks + Warm/Cool Thermal Mixing)\n");
    PvdSeries pvd; pvd.init(out_root, "02_tap_and_drain");

    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].viscosity = 0.02f;
    pal.mats[0].eos_stiffness = 3.0e4f;
    pal.mats[0].thermal_conductivity = 1.5e4f;
    pal.count = 1;

    const float dx = 0.006f;
    const float h  = 2.1f * dx;
    const float m  = 1000.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 12000;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SOURCES_SINKS | FEAT_STATE_DIFFUSION;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.16f, 0.18f, 0.16f, 0};
    cfg.smoothing_radius = h;
    cfg.wall_stiffness = 3.0e3f;
    cfg.wall_damping = 1.5f;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // Pre-fill cool basin layer (285 K)
    const float margin = 0.5f * h;
    for (int iy = 0; iy < 3; ++iy)
        for (int iz = 0; iz < 14; ++iz)
            for (int ix = 0; ix < 14; ++ix) {
                uint32_t idx = s.add_particle(0.03f + ix * dx, margin + 0.015f + iy * dx, 0.03f + iz * dx,
                                              0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
                s.set_state_channel(idx, CHAN_TEMPERATURE, 285.0f);
            }

    // Overhead hot water tap (345 K) matched to nozzle flux capacity (no inlet overpacking!)
    EmitterDesc tap{};
    tap.pos_radius       = Float4{0.08f, 0.16f, 0.08f, 0.016f};
    tap.vel_rate         = Float4{0.0f, -0.9f, 0.0f, 1100.0f};
    tap.dir_temp         = Float4{0.0f, -1.0f, 0.0f, 345.0f};
    tap.mat_body_active  = Uint4{0u, 0u, 1u, 0u};
    tap.mass_h_moist_acc = Float4{m, h, 1.0f, 0.0f};
    s.add_emitter(tap);

    // Central bottom drain sink box
    SinkDesc drain{};
    drain.box_min   = Float4{0.055f, 0.0f, 0.055f, 0.0f};
    drain.box_max   = Float4{0.105f, 0.018f, 0.105f, 0.0f};
    drain.flags_pad = Uint4{1u, INVALID_INDEX, 0u, 0u};
    s.add_sink(drain);

    DemoHealthTracker ht;
    HealthThresholds th{}; th.min_nn_ratio = 0.30f; // allow brief jet-impact compression
    ht.init(s, dx, th);
    s.upload_to_device();
    const float dt = 1.0e-4f;
    const int n_frames = 70;
    const int substeps = 50;
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    const auto st = s.compute_stats();
    std::printf("  Wrote %d frames (emitted=%llu, sunk=%llu, active=%u) -> %s\n",
                n_frames + 1, (unsigned long long)st.emitted_count, (unsigned long long)st.sunk_count,
                st.active_particles, (pvd.dir / "02_tap_and_drain.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 3: Surface Tension & Hydrophobic vs Hydrophilic Wetting
// ===========================================================================
void demo_droplet_wetting(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 3/8] droplet_wetting (Akinci Surface Tension: Hydrophobic vs Hydrophilic)\n");
    PvdSeries pvd; pvd.init(out_root, "03_droplet_wetting");

    MaterialPalette pal{};
    // Material 0: hydrophobic droplet (strong surface tension, zero wall adhesion)
    pal.mats[0] = make_default_water();
    pal.mats[0].eos_stiffness = 3.0e4f;
    pal.mats[0].surface_tension = 1.6f;
    pal.mats[0].wall_adhesion = 0.0f;
    pal.mats[0].viscosity = 0.04f;
    // Material 1: hydrophilic droplet (strong wetting floor adhesion)
    pal.mats[1] = make_default_water();
    pal.mats[1].eos_stiffness = 3.0e4f;
    pal.mats[1].surface_tension = 0.25f;
    pal.mats[1].wall_adhesion = 55.0f;
    pal.mats[1].viscosity = 0.04f;
    pal.count = 2;

    const float dx = 0.005f;
    const float h  = 2.2f * dx;
    const float m  = 1000.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 4096;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SURFACE_TENSION;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.20f, 0.10f, 0.10f, 0};
    cfg.gravity = Float4{0, -1.5f, 0, 0}; // gentle gravity so capillary beading vs wetting contrast is dramatic
    cfg.smoothing_radius = h;
    cfg.wall_stiffness = 600.0f;
    cfg.wall_damping = 0.6f;

    SoftMatterSolver s;
    s.init(cfg, pal);
    const float margin = 0.5f * h;
    // Left droplet (mat 0, hydrophobic) — elongated cuboid beads into a sphere
    for (int iz = 0; iz < 6; ++iz)
        for (int iy = 0; iy < 6; ++iy)
            for (int ix = 0; ix < 10; ++ix)
                s.add_particle(0.025f + ix * dx, margin + 0.002f + iy * dx, 0.035f + iz * dx,
                               0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);

    // Right droplet (mat 1, hydrophilic) — spreads & wets floor
    for (int iz = 0; iz < 6; ++iz)
        for (int iy = 0; iy < 6; ++iy)
            for (int ix = 0; ix < 10; ++ix)
                s.add_particle(0.115f + ix * dx, margin + 0.002f + iy * dx, 0.035f + iz * dx,
                               0, 0, 0, m, h, 1, 1, 1, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);

    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();
    const float dt = 1.0e-4f;
    const int n_frames = 60;
    const int substeps = 25;
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", n_frames + 1, s.active_count(), (pvd.dir / "03_droplet_wetting.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 4: Coulomb Friction (Stiction vs Synovial Sliding) + Non-Adhering Collision
// ===========================================================================
void demo_incline_friction(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 4/8] incline_friction (Synovial Low-Friction Block vs High-Friction Block + Rebound)\n");
    PvdSeries pvd; pvd.init(out_root, "04_incline_friction");

    const float theta = 16.0f * SM_PI / 180.0f;
    const float g = 9.80665f;

    MaterialPalette pal{};
    // Material 0: Fixed floor rail (high friction mu=0.70)
    pal.mats[0] = make_default_solid(2000.0f, 1e8f, 0.70f, 0.65f);
    pal.mats[0].contact_stiffness = 2.0e3f; pal.mats[0].contact_damping = 0.8f;
    pal.mats[0].adhesion_mask_lo = 0u;
    // Material 1: High-friction rubber pad (mu=0.75 -> sqrt(0.70*0.75)=0.72 > tan 16 deg -> ARRESTS!)
    pal.mats[1] = make_default_solid(1200.0f, 1e6f, 0.75f, 0.70f);
    pal.mats[1].contact_stiffness = 2.0e3f; pal.mats[1].contact_damping = 0.8f;
    pal.mats[1].adhesion_mask_lo = 0u;
    // Material 2: Synovial lubricated cartilage block (mu=0.002 -> sqrt(0.55*0.002)=0.033 -> SLIDES!)
    pal.mats[2] = make_default_solid(1200.0f, 1e6f, 0.002f, 0.002f);
    pal.mats[2].contact_stiffness = 2.0e3f; pal.mats[2].contact_damping = 0.8f;
    pal.mats[2].adhesion_mask_lo = 0u;
    pal.count = 3;

    const float dx = 0.006f;
    const float h  = 0.012f;
    const float m  = 1200.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 4096;
    cfg.feature_flags = FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.32f, 0.12f, 0.14f, 0};
    cfg.gravity = Float4{g * std::sin(theta), -g * std::cos(theta), 0, 0};
    cfg.smoothing_radius = h;
    cfg.wall_stiffness = 2.0e3f;
    cfg.wall_damping = 0.8f;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // Fixed inclined ramp surface (body 0, mat 0)
    for (int iz = 0; iz < 16; ++iz)
        for (int ix = 0; ix < 44; ++ix)
            s.add_particle(0.02f + ix * dx, 0.02f, 0.02f + iz * dx,
                           0, 0, 0, m, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FIXED);

    // Fixed bumper at far right end (body 3, mat 0) so synovial block bounces cleanly without fusing!
    for (int iy = 1; iy <= 5; ++iy)
        for (int iz = 8; iz < 16; ++iz)
            s.add_particle(0.02f + 42 * dx, 0.02f + iy * dx, 0.02f + iz * dx,
                           0, 0, 0, m, h, 0, 3, 3, PFLAG_ACTIVE | PFLAG_FIXED);

    const float dc = 0.55f * h;
    // Block 1 (high friction, z = 0.032..0.050): STICKS to ramp!
    add_bonded_block(s, 0.04f, 0.02f + dc, 0.032f, 5, 4, 4, dx, h, m, 1, 1, 1, 800.0f, 400.0f, 0.5f, 0.5f, BOND_ISOTROPIC_ELASTIC);
    // Block 2 (synovial low friction, z = 0.074..0.092): SLIDES rapidly down ramp and rebounds off bumper!
    add_bonded_block(s, 0.04f, 0.02f + dc, 0.074f, 5, 4, 4, dx, h, m, 2, 2, 2, 800.0f, 400.0f, 0.5f, 0.5f, BOND_ISOTROPIC_ELASTIC);

    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();
    const float dt = 1.0e-4f;
    const int n_frames = 85;
    const int substeps = 60; // 0.51 s total (low-friction block slides all the way to bumper & rebounds!)
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", n_frames + 1, s.active_count(), (pvd.dir / "04_incline_friction.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 5: Geometric Scalpel Cutting (Bisecting Elastic Block + Blade Overlay)
// ===========================================================================
void demo_scalpel_cut(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 5/8] scalpel_cut (Kinematic Scalpel Bisecting Bonded Block + Non-Adhering Halves)\n");
    PvdSeries pvd; pvd.init(out_root, "05_scalpel_cut");
    PvdSeries blade_pvd; blade_pvd.init(out_root, "05_scalpel_cut");

    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1100.0f, 1e6f, 0.2f, 0.2f);
    pal.mats[0].adhesion_mask_lo = 1u;
    pal.count = 1;

    const float dx = 0.006f;
    const float h  = 0.012f;
    const float m  = 1100.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 2048;
    cfg.feature_flags = FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.18f, 0.14f, 0.12f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // 10 x 6 x 5 elastic block (300 particles); outer left (ix=0) & right (ix=9) gently pulled outward
    const int nx = 10, ny = 6, nz = 5;
    add_bonded_block(s, 0.05f, 0.04f, 0.04f, nx, ny, nz, dx, h, m, 0, 1, 1, 350.0f, 150.0f, 1.5f, 0.3f, BOND_ISOTROPIC_ELASTIC);
    for (uint32_t i = 0; i < s.active_count(); ++i) {
        const float x = s.host().pos_h[i].x;
        if (x < 0.05f + 0.5f * dx || x > 0.05f + (nx - 1.5f) * dx) {
            s.host().mat_body_flags[i].w |= PFLAG_FIXED;
        }
    }
    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();

    const float cut_x = 0.05f + 4.5f * dx;
    const float dt = 1.0e-4f;
    const int n_frames = 60;
    const int substeps = 25;
    CuttingBladeDesc blade{};
    blade.p0 = Float4{cut_x, 0.095f, 0.025f, 1.0f};
    blade.p1 = Float4{cut_x, 0.095f, 0.085f, 0.0018f};
    blade.prev_p0 = blade.p0;
    blade.prev_p1 = blade.p1;

    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            // Pull outer fixed ends gently apart after frame 10 while blade sweeps downward through frames 1..40
            s.download_to_host();
            const float pull_dx = (f > 10) ? 0.00045f : 0.0f;
            for (uint32_t i = 0; i < s.active_count(); ++i) {
                if (s.host().mat_body_flags[i].w & PFLAG_FIXED) {
                    if (s.host().pos_h[i].x < cut_x) s.host().pos_h[i].x -= pull_dx;
                    else                              s.host().pos_h[i].x += pull_dx;
                }
            }
            s.upload_to_device();

            for (int k = 0; k < substeps; ++k) {
                if (f <= 40) {
                    blade.prev_p0 = blade.p0;
                    blade.prev_p1 = blade.p1;
                    const float dy = -0.070f / (40.0f * substeps);
                    blade.p0.y += dy;
                    blade.p1.y += dy;
                    blade.p0.w = 1.0f;
                    s.set_cutting_blade(blade);
                } else {
                    blade.p0.w = 0.0f;
                    s.set_cutting_blade(blade);
                }
                s.step(dt);
            }
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        const double t_s = f * substeps * dt;
        s.export_vtp(pvd.next_frame_path(f, t_s));
        const std::string bfile = blade_pvd.next_frame_path(f, t_s, "blade_");
        export_blade_vtp(bfile, blade);
        blade_pvd.entries.emplace_back(t_s, fs::path(bfile).filename().string());
    }
    pvd.write_pvd();
    blade_pvd.write_pvd("_blade");
    const auto st = s.compute_stats();
    std::printf("  Wrote %d frames (intact=%u, broken=%u) -> %s\n",
                n_frames + 1, st.intact_bonds, st.broken_bonds, (pvd.dir / "05_scalpel_cut.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 6: Permanent Deformation Trio (Brittle Crack, Ductile Tear, Plastic Flow)
// ===========================================================================
void demo_plastic_and_tear(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 6/8] plastic_and_tear (Brittle Fracture vs Ductile Tearing vs Visco-Plastic Set)\n");
    PvdSeries pvd; pvd.init(out_root, "06_plastic_and_tear");

    MaterialPalette pal{};
    // Mat 0: Brittle ceramic/bone bar
    pal.mats[0] = make_default_solid(1800.0f, 1e9f);
    pal.mats[0].fracture_strain = 0.14f;
    // Mat 1: Ductile fibrous membrane
    pal.mats[1] = make_default_solid(1100.0f, 1e7f);
    pal.mats[1].fracture_strain = 0.30f;
    pal.mats[1].toe_strain = 0.03f;
    // Mat 2: Visco-plastic clay/metal bar
    pal.mats[2] = make_default_solid(1500.0f, 1e6f);
    pal.mats[2].yield_strain = 0.04f;
    pal.mats[2].plastic_flow_rate = 35.0f;
    pal.mats[2].fracture_strain = 2.0f;
    pal.count = 3;

    const float dx = 0.006f;
    const float h  = 2.1f * dx;
    const float m  = 1200.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 2048;
    // Weakly compressible SPH matrix + anisotropic fibrous bonds + permanent deformation
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.20f, 0.14f, 0.12f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    SoftMatterSolver s;
    s.init(cfg, pal);

    const int nx = 12, ny = 3, nz = 3;
    // Bar 0 (top, y=0.095): Brittle fracture (X bonds brittle, transverse/diag elastic matrix)
    add_bonded_block(s, 0.03f, 0.095f, 0.04f, nx, ny, nz, dx, h, m, 0, 1, 1, 400.0f, 160.0f, 0.14f, 0.35f,
                     BOND_BRITTLE, PFLAG_ACTIVE, BOND_ISOTROPIC_ELASTIC);
    // Bar 1 (mid, y=0.060): Ductile progressive damage tearing (X fibres ductile J-curve, transverse/diag elastic matrix!)
    add_bonded_block(s, 0.03f, 0.060f, 0.04f, nx, ny, nz, dx, h, m, 1, 2, 2, 400.0f, 160.0f, 0.30f, 0.35f,
                     BOND_DUCTILE_FIBRE, PFLAG_ACTIVE, BOND_ISOTROPIC_ELASTIC);
    // Bar 2 (bot, y=0.025): Visco-plastic permanent set (stretch then release!)
    add_bonded_block(s, 0.03f, 0.025f, 0.04f, nx, ny, nz, dx, h, m, 2, 3, 3, 400.0f, 160.0f, 2.00f, 0.35f,
                     BOND_VISCOPLASTIC, PFLAG_ACTIVE, BOND_ISOTROPIC_ELASTIC);

    // Fix left (ix==0) and right (ix==nx-1) clamp faces
    for (uint32_t i = 0; i < s.active_count(); ++i) {
        const float x = s.host().pos_h[i].x;
        if (x < 0.03f + 0.5f * dx || x > 0.03f + (nx - 1.5f) * dx) {
            s.host().mat_body_flags[i].w |= PFLAG_FIXED;
        }
    }
    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();

    const float dt = 1.0e-4f;
    const int n_frames = 60;
    const int substeps = 30;
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            s.download_to_host();
            for (uint32_t i = 0; i < s.active_count(); ++i) {
                const float x = s.host().pos_h[i].x;
                if (x > 0.08f && (s.host().mat_body_flags[i].w & PFLAG_FIXED)) {
                    if (f <= 35) {
                        // Pull right end steadily to 35% global strain
                        s.host().pos_h[i].x += 0.0007f;
                    } else if (f == 36 && s.host().mat_body_flags[i].x == 2u) {
                        // Release right clamp on the visco-plastic bar to show permanent set!
                        s.host().mat_body_flags[i].w &= ~PFLAG_FIXED;
                    }
                }
            }
            s.upload_to_device();
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", n_frames + 1, s.active_count(), (pvd.dir / "06_plastic_and_tear.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 7: Phase Change (PCL 60 C Melting + Water Boiling & Lid Condensation)
// ===========================================================================
void demo_pcl_melt_and_boil(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 7/8] pcl_melt_and_boil (PCL Melting on Hot Plate + Boiling/Condensing Pot)\n");
    PvdSeries pvd; pvd.init(out_root, "07_pcl_melt_and_boil");

    MaterialPalette pal{};
    // Mat 0: Heater / Cool lid metal plate (fixed thermal bath)
    pal.mats[0] = make_default_solid(4000.0f, 1e9f);
    pal.mats[0].thermal_conductivity = 4.0e4f;
    pal.mats[0].melt_temp = 1500.0f; pal.mats[0].boil_temp = 3000.0f;
    // Mat 1: PCL thermoplastic block (melts at 333.15 K = 60 C)
    pal.mats[1] = make_default_solid(1145.0f, 4e8f);
    pal.mats[1].viscosity = 0.06f;
    pal.mats[1].specific_heat = 1500.0f;
    pal.mats[1].thermal_conductivity = 2.0e4f;
    pal.mats[1].melt_temp = 333.15f;
    pal.mats[1].latent_fusion = 4.0e4f;
    pal.mats[1].boil_temp = 650.0f;
    // Mat 2: Water boiling at 373.15 K & condensing on cool lid (310 K)
    pal.mats[2] = make_default_water();
    pal.mats[2].viscosity = 0.02f;
    pal.mats[2].thermal_conductivity = 3.0e4f;
    pal.mats[2].latent_vaporization = 8.0e4f; // scaled for visible boiling/condensing cycle in 0.4s
    pal.count = 3;

    const float dx = 0.006f;
    const float h  = 2.2f * dx;
    const float m_pcl = 1145.0f * dx * dx * dx;
    const float m_wat = 1000.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 4096;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_STATE_DIFFUSION | FEAT_PHASE_CHANGE;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.20f, 0.12f, 0.10f, 0};
    cfg.smoothing_radius = h;
    cfg.wall_stiffness = 2.0e3f;
    cfg.wall_damping = 1.2f;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // Left side: hot floor plate (430 K) + bonded PCL cube (6x6x6, starts solid at 315 K)
    for (int iz = 0; iz < 8; ++iz)
        for (int ix = 0; ix < 8; ++ix) {
            uint32_t idx = s.add_particle(0.02f + ix * dx, 0.010f, 0.025f + iz * dx,
                                          0, 0, 0, m_pcl, h, 0, 0, 0, PFLAG_ACTIVE | PFLAG_FIXED);
            s.set_state_channel(idx, CHAN_TEMPERATURE, 430.0f);
        }
    uint32_t pcl_base = add_bonded_block(s, 0.026f, 0.010f + dx, 0.031f, 6, 6, 6, dx, h, m_pcl,
                                         1, 1, 1, 250.0f, 100.0f, 0.6f, 0.2f, BOND_ISOTROPIC_ELASTIC);
    for (uint32_t i = pcl_base; i < s.active_count(); ++i) {
        s.set_state_channel(i, CHAN_TEMPERATURE, 315.0f);
    }

    // Right side: hot burner floor (460 K) + water puddle (starts 360 K) + cool top condensing lid (305 K)
    for (int iz = 0; iz < 8; ++iz)
        for (int ix = 0; ix < 8; ++ix) {
            uint32_t b_idx = s.add_particle(0.115f + ix * dx, 0.010f, 0.025f + iz * dx,
                                            0, 0, 0, m_wat, h, 0, 2, 2, PFLAG_ACTIVE | PFLAG_FIXED);
            s.set_state_channel(b_idx, CHAN_TEMPERATURE, 460.0f);
            uint32_t lid_idx = s.add_particle(0.115f + ix * dx, 0.088f, 0.025f + iz * dx,
                                              0, 0, 0, m_wat, h, 0, 3, 3, PFLAG_ACTIVE | PFLAG_FIXED);
            s.set_state_channel(lid_idx, CHAN_TEMPERATURE, 305.0f);
        }
    for (int iy = 0; iy < 3; ++iy)
        for (int iz = 0; iz < 6; ++iz)
            for (int ix = 0; ix < 6; ++ix) {
                uint32_t w_idx = s.add_particle(0.121f + ix * dx, 0.010f + (iy + 1) * dx, 0.031f + iz * dx,
                                                0, 0, 0, m_wat, h, 2, 4, 4, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
                s.set_state_channel(w_idx, CHAN_TEMPERATURE, 360.0f);
            }

    DemoHealthTracker ht;
    HealthThresholds th{};
    th.max_density_ratio = 1.50f; // allows thermal fluid-solid-gas boundary compression
    ht.init(s, dx, th);
    s.upload_to_device();
    const float dt = 1.0e-4f;
    const int n_frames = 70;
    const int substeps = 40;
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", n_frames + 1, s.active_count(), (pvd.dir / "07_pcl_melt_and_boil.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 8: Active Particle Behaviours (Hill Muscle + Burning Strip + Cooking Slab)
// ===========================================================================
void demo_muscle_burn_cook(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 8/8] muscle_burn_cook (Hill Muscle Contraction + Flame Front + Cooking/Browning)\n");
    PvdSeries pvd; pvd.init(out_root, "08_muscle_burn_cook");

    MaterialPalette pal{};
    // Mat 0: Hill-type active muscle embedded in weakly compressible sarcoplasm matrix (reddish)
    // Weakly compressible bulk modulus K = gamma * B = 7 * 60 kPa = 420 kPa >> 65 kPa active stress!
    pal.mats[0] = make_default_solid(1060.0f, 5e5f);
    pal.mats[0].eos_gamma = 7.0f;
    pal.mats[0].eos_stiffness = 6.0e4f;
    pal.mats[0].viscosity = 0.12f;
    pal.mats[0].max_active_stress = 6.5e4f;
    pal.mats[0].albedo_r = 0.78f; pal.mats[0].albedo_g = 0.22f; pal.mats[0].albedo_b = 0.22f;
    // Mat 1: Combustible wood/paper strip (tan -> black charcoal)
    pal.mats[1] = make_default_solid(600.0f, 1e7f);
    pal.mats[1].eos_gamma = 7.0f;
    pal.mats[1].eos_stiffness = 3.0e4f;
    pal.mats[1].specific_heat = 1200.0f;
    pal.mats[1].thermal_conductivity = 2.5e4f;
    pal.mats[1].ignition_temp = 450.0f;
    pal.mats[1].combustion_heat = 1.5e6f;
    pal.mats[1].reaction_rate = 35.0f;
    pal.mats[1].albedo_r = 0.82f; pal.mats[1].albedo_g = 0.68f; pal.mats[1].albedo_b = 0.45f;
    // Mat 2: Raw food / dough slab cooking on hot skillet (cream -> golden Maillard brown)
    pal.mats[2] = make_default_solid(1050.0f, 3e4f);
    pal.mats[2].eos_gamma = 7.0f;
    pal.mats[2].eos_stiffness = 3.0e4f;
    pal.mats[2].specific_heat = 2000.0f;
    pal.mats[2].thermal_conductivity = 1.5e4f;
    pal.mats[2].cook_temp = 335.0f;
    pal.mats[2].reaction_rate = 18.0f;
    pal.mats[2].albedo_r = 0.94f; pal.mats[2].albedo_g = 0.88f; pal.mats[2].albedo_b = 0.72f;
    // Mat 3: Hot skillet plate (fixed 420 K, dark iron)
    pal.mats[3] = make_default_solid(7000.0f, 1e9f);
    pal.mats[3].thermal_conductivity = 4.0e4f;
    pal.mats[3].albedo_r = 0.25f; pal.mats[3].albedo_g = 0.25f; pal.mats[3].albedo_b = 0.28f;
    pal.count = 4;

    const float dx = 0.007f;
    const float h  = 2.15f * dx;
    const float m_musc = 1060.0f * dx * dx * dx;
    const float m_wood = 600.0f  * dx * dx * dx;
    const float m_food = 1050.0f * dx * dx * dx;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 2048;
    // Include FEAT_FLUID_SPH so muscle & soft solids preserve volume (isovolumetric bulging!)
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_STATE_DIFFUSION | FEAT_ACTIVE_BEHAVIOUR;
    cfg.domain_min = Float4{0, 0, 0, 0};
    cfg.domain_max = Float4{0.18f, 0.14f, 0.10f, 0};
    cfg.gravity = Float4{0, 0, 0, 0};
    cfg.smoothing_radius = h;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // Row A (top, y=0.095): 10x3x3 ANISOTROPIC Hill-type active muscle bundle:
    // X-axis = contractile BOND_ACTIVE_MUSCLE fibres, Y/Z/diag = passive elastic endomysium + SPH sarcoplasm!
    uint32_t m_base = add_bonded_block(s, 0.02f, 0.095f, 0.035f, 10, 3, 3, dx, h, m_musc,
                                       0, 1, 1, 180.0f, 80.0f, 1.5f, 0.6f,
                                       BOND_ACTIVE_MUSCLE, PFLAG_ACTIVE, BOND_ISOTROPIC_ELASTIC);
    for (uint32_t i = m_base; i < s.active_count(); ++i) {
        if (s.host().pos_h[i].x < 0.02f + 0.5f * dx) s.host().mat_body_flags[i].w |= PFLAG_FIXED;
    }

    // Row B (middle, y=0.055): 14x3x3 burning wood strip (left face ignited at 520 K!)
    uint32_t w_base = add_bonded_block(s, 0.02f, 0.055f, 0.035f, 14, 3, 3, dx, h, m_wood,
                                       1, 2, 2, 200.0f, 80.0f, 0.5f, 0.35f, BOND_ISOTROPIC_ELASTIC);
    for (uint32_t i = w_base; i < s.active_count(); ++i) {
        const bool left_end = (s.host().pos_h[i].x < 0.02f + 0.5f * dx);
        s.set_state_channel(i, CHAN_TEMPERATURE, left_end ? 520.0f : 300.0f);
        if (left_end) s.host().mat_body_flags[i].w |= PFLAG_FIXED;
    }

    // Row C (bottom, y=0.015): hot skillet (420 K) + 10x3x3 moist food slab (starts 295 K, moisture=0.85)
    for (int iz = 0; iz < 3; ++iz)
        for (int ix = 0; ix < 10; ++ix) {
            uint32_t sk = s.add_particle(0.02f + ix * dx, 0.015f, 0.035f + iz * dx,
                                         0, 0, 0, m_food, h, 3, 3, 3, PFLAG_ACTIVE | PFLAG_FIXED);
            s.set_state_channel(sk, CHAN_TEMPERATURE, 420.0f);
        }
    uint32_t f_base = add_bonded_block(s, 0.02f, 0.015f + dx, 0.035f, 10, 3, 3, dx, h, m_food,
                                       2, 4, 4, 120.0f, 40.0f, 1.0f, 0.35f, BOND_ISOTROPIC_ELASTIC);
    for (uint32_t i = f_base; i < s.active_count(); ++i) {
        s.set_state_channel(i, CHAN_TEMPERATURE, 295.0f);
        s.set_state_channel(i, CHAN_MOISTURE, 0.85f);
    }

    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();
    const float dt = 1.0e-4f;
    const int n_frames = 60;
    const int substeps = 25;
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            // Smooth physiological muscle activation ramp (Thesis Ch. 12: ~60 ms onset, no hammer shock!)
            s.download_to_host();
            float act = 0.0f;
            if (f >= 5 && f <= 20)       act = static_cast<float>(f - 5) / 15.0f;
            else if (f > 20 && f <= 38)  act = 1.0f;
            else if (f > 38 && f <= 48)  act = 1.0f - static_cast<float>(f - 38) / 10.0f;
            s.set_body_activation(1, act);
            s.upload_to_device();
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", n_frames + 1, s.active_count(), (pvd.dir / "08_muscle_burn_cook.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 09: Peri-Tendon Local Hyper-Elastic Shear (Thesis Ch. 7, 1000% Shear & Recoil)
// Anatomically continuous tendon sheath tunnel + long inner fibrous tendon +
// compliant SEBS hyper-elastic peri-tendon cuff shearing to 1000% and recoiling!
// ===========================================================================
void demo_peritendon_shear(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 09] Peri-Tendon Local Hyper-Elastic Shear (1000%% Shear & Elastic Recoil)\n");
    PvdSeries pvd;
    pvd.init(out_root, "09_peritendon_shear");

    const float dx = 0.005f, h = 0.010f;
    const float m  = 1000.0f * dx * dx * dx;
    const int nz = 3;
    const int nx_sheath = 8;   // 4 cm outer tendon sheath anchor
    const int nx_tendon = 8;   // 4 cm stiff inner tendon core (Warren-truss braced)
    const int gel_i0    = 0;   // full-length SEBS peri-tendon gel lamina (matches Test 5)
    const int nx_gel    = 8;
    const float t_gap = 2.0f * dx;
    const float target_excursion = 10.0f * t_gap; // 0.100 m = 1000% local shear strain

    MaterialPalette pal{};
    pal.mats[0] = make_default_solid(1060.0f, 5.0e4f); // Outer tendon sheath
    pal.mats[0].eos_stiffness = 2.0e3f; pal.mats[0].viscosity = 0.03f;
    pal.mats[1] = make_default_solid(1060.0f, 5.0e3f); // Compliant SEBS peri-tendon gel
    pal.mats[1].eos_stiffness = 2.0e3f; pal.mats[1].viscosity = 0.02f; pal.mats[1].hyperelastic_c1 = 0.25f;
    pal.mats[2] = make_default_solid(1060.0f, 1.0e5f); // Stiff fibrous inner tendon
    pal.mats[2].eos_stiffness = 2.0e3f; pal.mats[2].viscosity = 0.03f;
    pal.mats[2].toe_strain = 0.02f; pal.mats[2].toe_stiffness_ratio = 0.20f;
    pal.count = 3;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 1024;
    cfg.max_bonds_per_particle = 12;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS;
    cfg.domain_min = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg.domain_max = Float4{0.26f, 0.09f, 0.06f, 0.0f};
    cfg.gravity    = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg.smoothing_radius = h;

    SoftMatterSolver s;
    s.init(cfg, pal);

    const float x0 = 0.02f, y0 = 0.025f, z0 = 0.025f;
    std::vector<uint32_t> sheath_bot(nx_sheath * nz), sheath_top(nx_sheath * nz);
    std::vector<uint32_t> gel_bot(nx_gel * nz), gel_top(nx_gel * nz);
    std::vector<uint32_t> ten_bot(nx_tendon * nz), ten_top(nx_tendon * nz);

    for (int iz = 0; iz < nz; ++iz) {
        for (int ix = 0; ix < nx_sheath; ++ix) {
            sheath_bot[iz * nx_sheath + ix] = s.add_particle(x0 + ix * dx, y0 + 0 * dx, z0 + iz * dx,
                                                             0, 0, 0, m, h, 0, 1, 0, PFLAG_ACTIVE | PFLAG_FIXED);
            sheath_top[iz * nx_sheath + ix] = s.add_particle(x0 + ix * dx, y0 + 5 * dx, z0 + iz * dx,
                                                             0, 0, 0, m, h, 0, 1, 0, PFLAG_ACTIVE | PFLAG_FIXED);
        }
        for (int ig = 0; ig < nx_gel; ++ig) {
            const int ix = gel_i0 + ig;
            gel_bot[iz * nx_gel + ig] = s.add_particle(x0 + ix * dx, y0 + 1 * dx, z0 + iz * dx,
                                                       0, 0, 0, m, h, 1, 1, 1, PFLAG_ACTIVE);
            gel_top[iz * nx_gel + ig] = s.add_particle(x0 + ix * dx, y0 + 4 * dx, z0 + iz * dx,
                                                       0, 0, 0, m, h, 1, 1, 1, PFLAG_ACTIVE);
        }
        for (int ix = 0; ix < nx_tendon; ++ix) {
            const uint32_t fl = (ix == nx_tendon - 1) ? (PFLAG_ACTIVE | PFLAG_FIXED) : PFLAG_ACTIVE;
            ten_bot[iz * nx_tendon + ix] = s.add_particle(x0 + ix * dx, y0 + 2 * dx, z0 + iz * dx,
                                                          0, 0, 0, m, h, 2, 1, 2, fl);
            ten_top[iz * nx_tendon + ix] = s.add_particle(x0 + ix * dx, y0 + 3 * dx, z0 + iz * dx,
                                                          0, 0, 0, m, h, 2, 1, 2, fl);
        }
    }

    const float diag = dx * std::sqrt(2.0f);
    // Inner stiff tendon core bonds (isotropic elastic matrix resisting both tensile pull & compressive recoil)
    for (int iz = 0; iz < nz; ++iz) {
        for (int ix = 0; ix < nx_tendon; ++ix) {
            const uint32_t tb = ten_bot[iz * nx_tendon + ix];
            const uint32_t tt = ten_top[iz * nx_tendon + ix];
            s.add_symmetric_bond(tb, tt, dx, 300.0f, 5.0f, 0.12f, BOND_ISOTROPIC_ELASTIC);
            if (ix + 1 < nx_tendon) {
                const uint32_t tb_r = ten_bot[iz * nx_tendon + (ix + 1)];
                const uint32_t tt_r = ten_top[iz * nx_tendon + (ix + 1)];
                s.add_symmetric_bond(tb, tb_r, dx, 600.0f, 5.0f, 0.20f, BOND_ISOTROPIC_ELASTIC);
                s.add_symmetric_bond(tt, tt_r, dx, 600.0f, 5.0f, 0.20f, BOND_ISOTROPIC_ELASTIC);
                // Alternating Warren-truss diagonals: zero crossing, zero chiral bending bias during recoil!
                if ((ix & 1) == 0) s.add_symmetric_bond(tb, tt_r, diag, 240.0f, 5.0f, 0.12f, BOND_ISOTROPIC_ELASTIC);
                else               s.add_symmetric_bond(tt, tb_r, diag, 240.0f, 5.0f, 0.12f, BOND_ISOTROPIC_ELASTIC);
            }
            if (iz + 1 < nz) {
                const uint32_t tb_z = ten_bot[(iz + 1) * nx_tendon + ix];
                const uint32_t tt_z = ten_top[(iz + 1) * nx_tendon + ix];
                s.add_symmetric_bond(tb, tb_z, dx, 300.0f, 5.0f, 0.12f, BOND_ISOTROPIC_ELASTIC);
                s.add_symmetric_bond(tt, tt_z, dx, 300.0f, 5.0f, 0.12f, BOND_ISOTROPIC_ELASTIC);
                if ((iz & 1) == 0) s.add_symmetric_bond(tb, tt_z, diag, 200.0f, 5.0f, 0.10f, BOND_ISOTROPIC_ELASTIC);
                else               s.add_symmetric_bond(tt, tb_z, diag, 200.0f, 5.0f, 0.10f, BOND_ISOTROPIC_ELASTIC);
                if (ix + 1 < nx_tendon) {
                    s.add_symmetric_bond(tb, ten_bot[(iz + 1) * nx_tendon + (ix + 1)], diag, 200.0f, 5.0f, 0.10f, BOND_ISOTROPIC_ELASTIC);
                    s.add_symmetric_bond(tt, ten_top[(iz + 1) * nx_tendon + (ix + 1)], diag, 200.0f, 5.0f, 0.10f, BOND_ISOTROPIC_ELASTIC);
                }
            }
        }
        // Compliant SEBS hyper-elastic peri-tendon cuff bonds (sheath <-> gel <-> tendon)
        for (int ig = 0; ig < nx_gel; ++ig) {
            const int ix = gel_i0 + ig;
            const uint32_t gb = gel_bot[iz * nx_gel + ig];
            const uint32_t gt = gel_top[iz * nx_gel + ig];
            // f_el >> |f_damp| throughout both 1000% flexion & relaxation so shear bonds never buckle in compression!
            s.add_symmetric_bond(sheath_bot[iz * nx_sheath + ix], gb, dx, 2.0f, 20.0f, 0.010f, BOND_HYPERELASTIC_GEL);
            s.add_symmetric_bond(gb, ten_bot[iz * nx_tendon + ix],    dx, 2.0f, 20.0f, 0.010f, BOND_HYPERELASTIC_GEL);
            s.add_symmetric_bond(ten_top[iz * nx_tendon + ix], gt,    dx, 2.0f, 20.0f, 0.010f, BOND_HYPERELASTIC_GEL);
            s.add_symmetric_bond(gt, sheath_top[iz * nx_sheath + ix], dx, 2.0f, 20.0f, 0.010f, BOND_HYPERELASTIC_GEL);
            if (ig + 1 < nx_gel) {
                s.add_symmetric_bond(gb, gel_bot[iz * nx_gel + (ig + 1)], dx, 12.0f, 20.0f, 0.020f, BOND_HYPERELASTIC_GEL);
                s.add_symmetric_bond(gt, gel_top[iz * nx_gel + (ig + 1)], dx, 12.0f, 20.0f, 0.020f, BOND_HYPERELASTIC_GEL);
            }
            if (iz + 1 < nz) {
                s.add_symmetric_bond(gb, gel_bot[(iz + 1) * nx_gel + ig], dx, 12.0f, 20.0f, 0.020f, BOND_HYPERELASTIC_GEL);
                s.add_symmetric_bond(gt, gel_top[(iz + 1) * nx_gel + ig], dx, 12.0f, 20.0f, 0.020f, BOND_HYPERELASTIC_GEL);
            }
        }
    }

    HealthThresholds th{};
    // Under 1000% simple shear (84.3 deg tilt), parallel sheared strands pack to <0.10*dx; 0.01*dx detects true crossings (d -> 0)
    th.bond_crossing_ratio = 0.01f;
    DemoHealthTracker ht; ht.init(s, dx, th);
    s.upload_to_device();

    const float dt = 1.0e-4f;
    const int pull_frames   = 50; // smooth flexor glide to 1000% local peri-tendon shear
    const int hold_frames   = 5;  // hold at 1000% shear
    const int relax_frames  = 50; // physiological flexor relaxation down to 150% shear
    const int recoil_frames = 20; // completely free unrestrained elastic recoil to 0% rest
    const int total_frames  = pull_frames + hold_frames + relax_frames + recoil_frames;
    const int substeps      = 40; // 4 ms per frame
    const float pull_x_end_0 = x0 + (nx_tendon - 1) * dx;

    for (int f = 0; f <= total_frames; ++f) {
        if (f > 0) {
            for (int c = 0; c < 4; ++c) { // 4 smooth kinematic sub-ramps per frame
                const int step_idx    = (f - 1) * 4 + c + 1;
                const int pull_steps  = pull_frames * 4;
                const int hold_end    = (pull_frames + hold_frames) * 4;
                const int relax_end   = (pull_frames + hold_frames + relax_frames) * 4;
                if (step_idx <= relax_end) {
                    s.download_to_host();
                    float disp = target_excursion;
                    float vx   = 0.0f;
                    if (step_idx <= pull_steps) {
                        const float u = static_cast<float>(step_idx) / static_cast<float>(pull_steps);
                        disp = target_excursion * 0.5f * (1.0f - std::cos(3.14159265f * u));
                        vx   = target_excursion * 0.5f * (3.14159265f / (pull_frames * substeps * dt)) * std::sin(3.14159265f * u);
                    } else if (step_idx > hold_end) {
                        const float u = static_cast<float>(step_idx - hold_end) / static_cast<float>(relax_frames * 4);
                        const float release_span = 0.85f * target_excursion;
                        disp = target_excursion - release_span * 0.5f * (1.0f - std::cos(3.14159265f * u));
                        vx   = -release_span * 0.5f * (3.14159265f / (relax_frames * substeps * dt)) * std::sin(3.14159265f * u);
                    }
                    for (uint32_t i = 0; i < s.active_count(); ++i) {
                        auto& mbf = s.host().mat_body_flags[i];
                        if (mbf.x == 2u && (mbf.w & PFLAG_FIXED)) {
                            s.set_particle_fixed_pos(i, pull_x_end_0 + disp, s.host().pos_h[i].y, s.host().pos_h[i].z, vx, 0, 0);
                        }
                    }
                    s.upload_to_device();
                } else if (step_idx == relax_end + 1) {
                    s.download_to_host();
                    for (uint32_t i = 0; i < s.active_count(); ++i) {
                        auto& mbf = s.host().mat_body_flags[i];
                        if (mbf.x == 2u && (mbf.w & PFLAG_FIXED)) mbf.w &= ~PFLAG_FIXED;
                    }
                    s.upload_to_device();
                }
                for (int k = 0; k < substeps / 4; ++k) s.step(dt);
            }
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    pvd.write_pvd();
    std::printf("  Wrote %d frames (%u particles) -> %s\n", total_frames + 1, s.active_count(), (pvd.dir / "09_peritendon_shear.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 10: Ellipsoidal Thin Sheets & Bidirectional SLAM Surfel Coupling (Phase 3)
// ===========================================================================
void demo_ellipsoid_surfels(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 10] Ellipsoidal Thin Sheets & Bidirectional SLAM Surfel Coupling\n");
    PvdSeries pvd, pvd_slam, pvd_pred;
    pvd.init(out_root, "10_ellipsoid_surfels");
    pvd_slam.dir = pvd.dir; pvd_slam.name = "10_ellipsoid_surfels";
    pvd_pred.dir = pvd.dir; pvd_pred.name = "10_ellipsoid_surfels";

    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].eos_stiffness = 1.5e4f;
    pal.mats[0].viscosity     = 0.008f;
    pal.mats[0].contact_stiffness = 500.0f;
    pal.mats[0].contact_damping   = 0.08f;
    pal.mats[0].friction_static   = 0.15f;
    pal.mats[0].friction_dynamic  = 0.10f;
    pal.mats[1] = make_default_solid(1000.0f, 3.0e4f, 0.20f, 0.15f);
    pal.mats[1].contact_stiffness = 500.0f;
    pal.mats[1].contact_damping   = 0.08f;
    pal.count = 2;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 2048;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_SURFACE_TENSION | FEAT_ELLIPSOIDAL | FEAT_SURFEL_COUPLING;
    cfg.domain_min = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg.domain_max = Float4{0.18f, 0.14f, 0.10f, 0.0f};
    cfg.gravity    = Float4{0.0f, -9.80665f, 0.0f, 0.0f};
    cfg.smoothing_radius = 0.010f;
    cfg.max_surfels = 1024;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // Inclined SLAM surfel ramp (15 deg slope) catching a falling fluid splash
    const float dx = 0.005f, m = 1000.0f * dx * dx * dx;
    const float theta = 0.2618f; // 15 degrees
    const float cs = std::cos(theta), sn = std::sin(theta);
    for (int iz = 0; iz < 10; ++iz) {
        for (int ix = 0; ix < 20; ++ix) {
            const float u = ix * dx;
            const float px = 0.03f + u * cs;
            const float py = 0.065f - u * sn;
            const float pz = 0.025f + iz * dx;
            SurfelDesc sd{};
            sd.pos_radius   = Float4{px, py, pz, 0.0045f};
            sd.normal_minor = Float4{sn, cs, 0.0f, 0.0045f};
            sd.vel_conf     = Float4{0.0f, 0.0f, 0.0f, 0.98f};
            sd.albedo_rough = Float4{0.55f, 0.55f, 0.60f, 0.45f};
            sd.meta         = Uint4{1u, 1u, SFLAG_ACTIVE | SFLAG_STATIC | SFLAG_OBSERVED, INVALID_INDEX};
            s.add_surfel(sd);
        }
    }

    // Fluid block dropping onto the inclined SLAM surfel ramp -> spreads into an ellipsoidal sheet!
    for (int iz = 0; iz < 6; ++iz) {
        for (int iy = 0; iy < 6; ++iy) {
            for (int ix = 0; ix < 6; ++ix) {
                s.add_particle(0.045f + ix * dx, 0.080f + iy * dx, 0.035f + iz * dx,
                               0, 0, 0, m, 0.010f, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FLUID_PHASE | PFLAG_SENSOR);
            }
        }
    }

    DemoHealthTracker ht; ht.init(s, dx);
    s.upload_to_device();

    const float dt = 1.0e-4f;
    const int n_frames = 50;
    const int substeps = 25;
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        const double t_s = f * substeps * dt;
        s.export_vtp(pvd.next_frame_path(f, t_s));
        const std::string slam_p = pvd.next_frame_path(f, t_s, "slam_surfels_");
        s.export_surfels_vtp(slam_p, s.host().surfels);
        pvd_slam.entries.emplace_back(t_s, fs::path(slam_p).filename().string());
        const auto pred = s.extract_surface_surfels();
        const std::string pred_p = pvd.next_frame_path(f, t_s, "pred_surfels_");
        s.export_surfels_vtp(pred_p, pred);
        pvd_pred.entries.emplace_back(t_s, fs::path(pred_p).filename().string());
    }
    pvd.write_pvd();
    pvd_slam.write_pvd("_slam");
    pvd_pred.write_pvd("_pred");
    std::printf("  Wrote %d frames (%u particles, %zu SLAM surfels) -> %s\n",
                n_frames + 1, s.active_count(), s.host().surfels.size(), (pvd.dir / "10_ellipsoid_surfels.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

// ===========================================================================
// Demo 11: Multi-Resolution Dynamic Foveation Split & Merge (Phase 3)
// ===========================================================================
void demo_multires_foveation(const fs::path& out_root, Backend backend) {
    std::printf("\n[Demo 11] Multi-Resolution Dynamic Foveation (Moving Gaze/Tool ROI Split & Merge)\n");
    PvdSeries pvd;
    pvd.init(out_root, "11_multires_foveation");

    MaterialPalette pal{};
    pal.mats[0] = make_default_water();
    pal.mats[0].eos_stiffness = 1.2e4f;
    pal.mats[0].viscosity     = 0.015f;
    pal.count = 1;

    SolverConfig cfg{};
    cfg.backend = backend;
    cfg.max_particles = 4096;
    cfg.feature_flags = FEAT_FLUID_SPH | FEAT_MULTI_RES;
    cfg.domain_min = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg.domain_max = Float4{0.20f, 0.10f, 0.12f, 0.0f};
    cfg.gravity    = Float4{0.0f, -9.80665f, 0.0f, 0.0f};
    cfg.smoothing_radius     = 0.008f; // h_min = 8 mm (dx = 4 mm)
    cfg.smoothing_radius_max = 0.016f; // h_max = 16 mm (dx = 8 mm, 8x volume ratio!)
    cfg.adapt_cooldown_steps = 10;

    SoftMatterSolver s;
    s.init(cfg, pal);

    // Fill pool with coarse particles (dx = 8 mm, h = 16 mm)
    const float dx_c = 0.008f, h_c = 0.016f;
    const float m_c  = 1000.0f * dx_c * dx_c * dx_c;
    for (int iz = 0; iz < 8; ++iz) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int ix = 0; ix < 16; ++ix) {
                s.add_particle(0.035f + ix * dx_c, 0.012f + iy * dx_c, 0.030f + iz * dx_c,
                               0, 0, 0, m_c, h_c, 0, 1, 1, PFLAG_ACTIVE | PFLAG_FLUID_PHASE);
            }
        }
    }

    // Moving foveation ROI sweeping from left (x = 0.045) to right (x = 0.155) across the pool!
    FoveationDesc roi{};
    roi.center_r_in   = Float4{0.045f, 0.028f, 0.060f, 0.018f};
    roi.r_out_h_range = Float4{0.040f, 0.008f, 0.016f, 1.0f};
    roi.vel_mode      = Float4{0.55f, 0.0f, 0.0f, 0.0f};
    s.add_foveation_roi(roi);

    HealthThresholds th{};
    th.min_nn_ratio = 0.22f; // variable-radius split daughters start at 0.5 * dx_fine
    DemoHealthTracker ht; ht.init(s, 0.004f, th);
    s.upload_to_device();

    const float dt = 1.0e-4f;
    const int n_frames = 50;
    const int substeps = 40; // 4 ms/frame -> 0.20 s total -> ROI sweeps 0.11 m across the pool!
    for (int f = 0; f <= n_frames; ++f) {
        if (f > 0) {
            for (int k = 0; k < substeps; ++k) s.step(dt);
        }
        s.download_to_host();
        ht.check_frame(s, dt, f);
        s.export_vtp(pvd.next_frame_path(f, f * substeps * dt));
    }
    const SpmpTelemetry tel = s.compute_spmp_telemetry();
    pvd.write_pvd();
    std::printf("  Wrote %d frames (final=%u particles, splits=%llu, merges=%llu, h=[%.4f,%.4f]) -> %s\n",
                n_frames + 1, s.active_count(),
                static_cast<unsigned long long>(tel.total_splits),
                static_cast<unsigned long long>(tel.total_merges),
                tel.min_h_m, tel.max_h_m, (pvd.dir / "11_multires_foveation.pvd").c_str());
    if (!ht.print_and_ok()) g_health_failures++;
}

void write_paraview_readme(const fs::path& out_root) {
    std::ofstream out(out_root / "README_PARAVIEW.txt");
    out << "SoftMatterCore ParaView Demonstration Guide (v0.2.1)\n"
        << "=====================================================\n\n"
        << "Open any .pvd file in ParaView and click Play (recommended: Representation = Point Gaussian or Points + Wireframe).\n\n"
        << "01_dam_break/01_dam_break.pvd\n"
        << "  - Feature: Wendland C2 SPH fluid + surface tension\n"
        << "  - Color by: Speed or Pressure\n\n"
        << "02_tap_and_drain/02_tap_and_drain.pvd\n"
        << "  - Feature: Opt-in FEAT_SOURCES_SINKS (hot tap + bottom drain) + FEAT_STATE_DIFFUSION\n"
        << "  - Color by: Temperature_K (watch hot 345 K jet mix into 285 K pool & exit drain)\n\n"
        << "03_droplet_wetting/03_droplet_wetting.pvd\n"
        << "  - Feature: Akinci surface tension (left = hydrophobic beading, right = hydrophilic floor wetting)\n"
        << "  - Color by: MaterialID or SurfaceNormal\n\n"
        << "04_incline_friction/04_incline_friction.pvd\n"
        << "  - Feature: Coulomb stiction (Mat 1 sticks on 20 deg ramp) vs synovial low-friction sliding (Mat 2 slides & rebounds)\n"
        << "  - Color by: MaterialID or Speed\n\n"
        << "05_scalpel_cut/05_scalpel_cut.pvd  (+ 05_scalpel_cut_blade.pvd)\n"
        << "  - Feature: Kinematic cutting blade bisecting bonded elastic block into non-adhering halves\n"
        << "  - Open BOTH .pvd files together! Color block by ParticleFlags (cut faces highlight) or BondStrain\n\n"
        << "06_plastic_and_tear/06_plastic_and_tear.pvd\n"
        << "  - Feature: Top = Brittle crack, Middle = Ductile progressive damage tear, Bottom = Visco-plastic permanent set\n"
        << "  - Color by: BondDamage (CellData) or MaterialID\n\n"
        << "07_pcl_melt_and_boil/07_pcl_melt_and_boil.pvd\n"
        << "  - Feature: Left = PCL solid melting above 60 C (bonds dissolve), Right = Water boiling & condensing on cool lid\n"
        << "  - Color by: PhaseState (0=solid, 1=fluid, 2=gas) or Temperature_K\n\n"
        << "08_muscle_burn_cook/08_muscle_burn_cook.pvd\n"
        << "  - Feature: Top = Hill-type muscle contraction, Mid = Exothermic burning flame front, Bot = Cooking slab\n"
        << "  - Color by: AlbedoRGB (uncheck 'Map Scalars' for true charring/browning colors!), Temperature_K, or Moisture\n\n"
        << "09_peritendon_shear/09_peritendon_shear.pvd\n"
        << "  - Feature: Stiff inner fibrous tendon (Mat 2) gliding inside compliant SEBS hyper-elastic peri-tendon gel (Mat 1)\n"
        << "             anchored to outer tendon sheath (Mat 0) to 1000%% local shear strain, then recoiling elastically!\n"
        << "  - Color by: MaterialID (points) and BondStrain (lines)\n\n"
        << "10_ellipsoid_surfels/10_ellipsoid_surfels.pvd  (+ _slam.pvd & _pred.pvd)\n"
        << "  - Feature: Fluid splash landing on inclined SLAM surfel ramp, flattening into Yu-Turk ellipsoids & emitting predicted surfels\n"
        << "  - Color by: FlatnessRatio or SurfelContact (open _slam.pvd alongside to see the inclined surfel ramp!)\n\n"
        << "11_multires_foveation/11_multires_foveation.pvd\n"
        << "  - Feature: Moving foveation ROI sweeping left->right across fluid pool, dynamically splitting & coarsening (8x volume ratio)\n"
        << "  - Color by: SmoothingRadius_h or ResLevel (0=finest fovea, 3=coarsest periphery)\n";
}

void print_usage(const char* prog) {
    std::printf("Usage: %s [--out <dir>] [--cpu] [--demo <name|all>]\n"
                "  Demos: dam_break, tap_and_drain, droplet_wetting, incline_friction,\n"
                "         scalpel_cut, plastic_and_tear, pcl_melt_and_boil, muscle_burn_cook,\n"
                "         peritendon_shear, ellipsoid_surfels, multires_foveation, all\n", prog);
}

} // namespace

int main(int argc, char** argv) {
    fs::path out_root = "./sm_demos_output";
    Backend backend   = Backend::CUDA;
    std::string which = "all";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_root = argv[++i];
        } else if (std::strcmp(argv[i], "--cpu") == 0) {
            backend = Backend::CPU_REF;
        } else if (std::strcmp(argv[i], "--demo") == 0 && i + 1 < argc) {
            which = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    fs::create_directories(out_root);
    write_paraview_readme(out_root);

    const auto t0 = std::chrono::steady_clock::now();
    std::printf("SoftMatterCore Demo Suite (backend=%s, out=%s)\n",
                backend == Backend::CUDA ? "CUDA" : "CPU_REF", out_root.c_str());

    auto want = [&](const char* name) { return which == "all" || which == name; };
    if (want("dam_break"))           demo_dam_break(out_root, backend);
    if (want("tap_and_drain"))       demo_tap_and_drain(out_root, backend);
    if (want("droplet_wetting"))     demo_droplet_wetting(out_root, backend);
    if (want("incline_friction"))    demo_incline_friction(out_root, backend);
    if (want("scalpel_cut"))         demo_scalpel_cut(out_root, backend);
    if (want("plastic_and_tear"))    demo_plastic_and_tear(out_root, backend);
    if (want("pcl_melt_and_boil"))   demo_pcl_melt_and_boil(out_root, backend);
    if (want("muscle_burn_cook"))    demo_muscle_burn_cook(out_root, backend);
    if (want("peritendon_shear"))    demo_peritendon_shear(out_root, backend);
    if (want("ellipsoid_surfels"))   demo_ellipsoid_surfels(out_root, backend);
    if (want("multires_foveation"))  demo_multires_foveation(out_root, backend);

    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    std::printf("\nAll requested demos completed in %.2f s (health failures: %d).\n"
                "See %s for ParaView viewing tips.\n",
                secs, g_health_failures, (out_root / "README_PARAVIEW.txt").c_str());
    return g_health_failures == 0 ? 0 : 1;
}
