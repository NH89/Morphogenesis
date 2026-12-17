#include "sm_solver.h"
#include "sm_health.h"
#include "sm_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace sm;

namespace {

constexpr double MIB = 1024.0 * 1024.0;
constexpr double GIB = 1024.0 * 1024.0 * 1024.0;

struct GridDims {
    int nx = 0, ny = 0, nz = 0;
    uint32_t particles = 0;
    uint32_t grid_cells = 0;
};

// Choose a near-cubic (nx, ny, nz) lattice (with optional ny multiple constraint)
// whose total GPU footprint (including double buffering + spatial grid + margin)
// fits tightly within target_bytes.
GridDims solve_lattice_for_budget(size_t target_bytes,
                                  uint32_t feature_flags,
                                  uint32_t K,
                                  uint32_t C,
                                  float dx,
                                  float h,
                                  float capacity_headroom = 1.0f,
                                  int ny_multiple = 1,
                                  float x_pad_extra_m = 0.0f) {
    const size_t bpp = SoftMatterSolver::bytes_per_particle_gpu(feature_flags, K, C);
    // Approximate grid overhead (~12 B/cell, ~8 particles/cell => ~1.5 B/particle)
    const double approx_n = static_cast<double>(target_bytes) /
                            (static_cast<double>(bpp + 2) * static_cast<double>(capacity_headroom));
    int side = std::max(8, static_cast<int>(std::cbrt(approx_n)));

    auto make_dims = [&](int s) -> GridDims {
        GridDims d;
        d.ny = std::max(ny_multiple, (s / ny_multiple) * ny_multiple);
        d.nx = s;
        d.nz = s;
        d.particles = static_cast<uint32_t>(static_cast<uint64_t>(d.nx) * d.ny * d.nz);
        const uint32_t max_p = static_cast<uint32_t>(std::ceil(d.particles * capacity_headroom));
        const float lx = d.nx * dx + 4.0f * h + x_pad_extra_m;
        const float ly = d.ny * dx + 4.0f * h;
        const float lz = d.nz * dx + 4.0f * h;
        const int gx = std::max(1, static_cast<int>(std::ceil(lx / h)));
        const int gy = std::max(1, static_cast<int>(std::ceil(ly / h)));
        const int gz = std::max(1, static_cast<int>(std::ceil(lz / h)));
        d.grid_cells = static_cast<uint32_t>(gx) * static_cast<uint32_t>(gy) * static_cast<uint32_t>(gz);
        (void)max_p;
        return d;
    };

    auto est_bytes = [&](const GridDims& d) -> size_t {
        const uint32_t max_p = static_cast<uint32_t>(std::ceil(d.particles * capacity_headroom));
        return SoftMatterSolver::estimate_device_bytes(max_p, d.grid_cells, feature_flags, K, C);
    };

    GridDims best = make_dims(side);
    while (est_bytes(best) > target_bytes && side > 8) {
        --side;
        best = make_dims(side);
    }
    while (true) {
        GridDims cand = make_dims(side + 1);
        if (est_bytes(cand) <= target_bytes) {
            best = cand;
            ++side;
        } else {
            break;
        }
    }
    return best;
}

// Fast O(1) symmetric bond writer for multi-million-particle benchmarks (identical SoA layout to add_symmetric_bond)
inline bool fast_add_bond(SoftMatterHostBuffers& h,
                          std::vector<uint8_t>& slot_cnt,
                          uint32_t i, uint32_t j,
                          float rest_len, float stiffness,
                          float limit_strain, float damping,
                          uint32_t bond_type, uint32_t bond_flags = BFLAG_INTACT) {
    const uint32_t K = h.max_bonds_per_particle;
    if (slot_cnt[i] >= K || slot_cnt[j] >= K) return false;
    const uint32_t tf = make_bond_type_flags(bond_type, bond_flags);
    const bool has_def = (h.feature_flags & FEAT_PERMANENT_DEFORM) != 0;

    auto write = [&](uint32_t a, uint32_t b) {
        const size_t s = static_cast<size_t>(a) * K + slot_cnt[a]++;
        h.bond_partner[s]    = b;
        h.bond_restlen[s]    = rest_len;
        h.bond_stiffness[s]  = stiffness;
        h.bond_limit[s]      = limit_strain;
        h.bond_damping[s]    = damping;
        h.bond_type_flags[s] = tf;
        if (has_def) {
            h.bond_damage[s]         = 0.0f;
            h.bond_plastic_strain[s] = 0.0f;
        }
    };
    write(i, j);
    write(j, i);
    return true;
}

struct BenchResult {
    std::string name;
    uint32_t    flags = 0;
    size_t      bytes_per_p = 0;
    uint32_t    particles = 0;
    uint64_t    undir_bonds = 0;
    double      est_vram_mib = 0.0;
    double      meas_vram_mib = 0.0;
    int         steps_timed = 0;
    double      ms_per_step = 0.0;
    double      steps_per_sec = 0.0;
    double      mpart_steps_per_sec = 0.0;
    bool        healthy = false;
    std::string health_summary;
    std::string note;
};

struct ProfileSpec {
    const char* name;
    uint32_t    flags;
    uint32_t    K;
    uint32_t    C;
    const char* desc;
};

void print_vram_capacity_table(size_t total_vram, size_t half_vram) {
    const ProfileSpec specs[] = {
        {"01_fluid_sph",               FEAT_FLUID_SPH,                                                                                       0,  0, "Wendland C2 WCSPH fluid"},
        {"02_non_newtonian",           FEAT_FLUID_SPH | FEAT_NON_NEWTONIAN,                                                                  0,  0, "Carreau-Yasuda shear-thinning synovial"},
        {"03_surface_tension",         FEAT_FLUID_SPH | FEAT_SURFACE_TENSION,                                                                0,  0, "Akinci cohesion + wall wetting"},
        {"04_sources_sinks_diff",      FEAT_FLUID_SPH | FEAT_SOURCES_SINKS | FEAT_STATE_DIFFUSION,                                           0,  2, "Tap/drain open boundary + T/moisture diff"},
        {"05_phase_change",            FEAT_FLUID_SPH | FEAT_STATE_DIFFUSION | FEAT_PHASE_CHANGE,                                            0,  2, "Latent heat melt/freeze/boil/condense"},
        {"06_fibrous_contact",         FEAT_FLUID_SPH | FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS,                                        12,  0, "Anisotropic J-curve fibres + Coulomb"},
        {"07_permanent_deform",        FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM,                                        12,  0, "Visco-plastic + brittle/ductile + cutting"},
        {"08_active_muscle_react",     FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_STATE_DIFFUSION | FEAT_ACTIVE_BEHAVIOUR,                 12,  2, "Hill muscle + burning + cooking + BRDF"},
        {"09_peritendon_shear",        FEAT_FLUID_SPH | FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS,                                        12,  0, "SEBS hyper-elastic 1000% shear lamina"},
        {"10_all_features_combined",   FEAT_FLUID_SPH | FEAT_NON_NEWTONIAN | FEAT_SURFACE_TENSION | FEAT_CONTACT_FRICTION |
                                       FEAT_SOURCES_SINKS | FEAT_STATE_DIFFUSION | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM |
                                       FEAT_PHASE_CHANGE | FEAT_ACTIVE_BEHAVIOUR,                                                           12,  2, "Full Phase 0-2 multiphysics stack"},
    };

    std::printf("\n========================================================================================================\n");
    std::printf("PART 1: EXACT HALF-VRAM CAPACITY CALCULATION (DOUBLE-BUFFERED PING-PONG + SPATIAL GRID)\n");
    std::printf("  GPU Total VRAM = %.1f MiB (%.2f GiB)  |  Half-VRAM Target = %.1f MiB (%.2f GiB)\n",
                total_vram / MIB, total_vram / GIB, half_vram / MIB, half_vram / GIB);
    std::printf("  Grid assumption: dense 3D lattice at dx = 0.5*h (~8 particles/cell => ~1.5 B/particle grid+scan)\n");
    std::printf("--------------------------------------------------------------------------------------------------------\n");
    std::printf("%-26s | %6s | %11s | %11s | %11s | %s\n",
                "Behaviour Profile", "B/part", "Max Part.", "Max Bonds*", "Bond Slots", "Description");
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    for (const auto& sp : specs) {
        const size_t bpp = SoftMatterSolver::bytes_per_particle_gpu(sp.flags, sp.K, sp.C);
        // Exact solver for N with grid cells = N/8 (+12 B/cell including Thrust scan workspace)
        const double eff_bpp = static_cast<double>(bpp) + 12.0 / 8.0;
        const uint64_t max_p = static_cast<uint64_t>(static_cast<double>(half_vram) / eff_bpp);
        const uint64_t max_slots = max_p * sp.K;
        const uint64_t max_undir = max_slots / 2;
        std::printf("%-26s | %6zu | %9.2f M | %9.2f M | %9.2f M | %s\n",
                    sp.name, bpp,
                    max_p / 1e6,
                    max_undir / 1e6,
                    max_slots / 1e6,
                    sp.desc);
    }
    std::printf("--------------------------------------------------------------------------------------------------------\n");
    std::printf("  *Max Bonds = undirected symmetric bond pairs (each undirected bond occupies 2 gather-only slots, i->j & j->i).\n");
    std::printf("   For K=12 slots/particle, a 3D lattice with 3 axial + 3 face-diagonal bonds/cell achieves ~5.9 undirected bonds/particle.\n");
    std::printf("========================================================================================================\n\n");
}

BenchResult run_profile(const std::string& name,
                        uint32_t flags,
                        uint32_t K,
                        uint32_t C,
                        size_t target_alloc_bytes,
                        int warmup_steps,
                        int timed_steps,
                        const std::string& scenario) {
    BenchResult res;
    res.name = name;
    res.flags = flags;
    res.bytes_per_p = SoftMatterSolver::bytes_per_particle_gpu(flags, K, C);

    const float dx = 0.002f;       // 2 mm particle spacing
    const float h  = 2.0f * dx;    // 4 mm smoothing radius (~25-30 neighbors/particle)
    const float m  = 1000.0f * dx * dx * dx; // 8.0e-6 kg
    const float dt = 4.0e-5f;      // CFL-safe explicit timestep (~0.5 CFL at cs=13 m/s)

    const bool is_sources = (scenario == "sources_sinks_diff");
    const bool is_peritendon = (scenario == "peritendon_shear");
    const float headroom = is_sources ? 1.015f : 1.0f;
    const int ny_mult = is_peritendon ? 6 : 1;
    const float extra_x = 0.0f;

    GridDims dims = solve_lattice_for_budget(target_alloc_bytes, flags, K, C, dx, h, headroom, ny_mult, extra_x);
    const uint32_t max_p = static_cast<uint32_t>(std::ceil(dims.particles * headroom));

    MaterialPalette pal{};
    // Mat 0: Standard water / base fluid (cs = sqrt(7*2.5e4/1000) = 13.2 m/s)
    pal.mats[0] = make_default_water();
    pal.mats[0].eos_stiffness     = 2.5e4f;
    pal.mats[0].viscosity         = 0.004f;
    pal.mats[0].contact_stiffness = 120.0f;
    pal.mats[0].contact_damping   = 0.02f;
    if (scenario == "non_newtonian") {
        pal.mats[0].eos_stiffness = 2.5e4f;
        pal.mats[0].visc_max      = 0.08f;
        pal.mats[0].visc_min      = 0.004f;
        pal.mats[0].shear_thin_k  = 0.5f;
        pal.mats[0].shear_thin_n  = 0.5f;
    } else if (scenario == "surface_tension") {
        pal.mats[0].surface_tension = 0.072f;
        pal.mats[0].wall_adhesion   = 0.04f;
    } else if (scenario == "sources_sinks_diff") {
        pal.mats[0].thermal_conductivity = 40.0f;
        pal.mats[0].moisture_diffusivity = 1.0e-4f;
    } else if (scenario == "phase_change") {
        pal.mats[0].thermal_conductivity = 50.0f;
        pal.mats[0].melt_temp = 273.15f;
        pal.mats[0].boil_temp = 373.15f;
        pal.mats[0].latent_fusion       = 5.0e4f;
        pal.mats[0].latent_vaporization = 2.0e5f;
    }
    // Mat 1: Soft biological solid / SEBS gel / ductile tissue
    pal.mats[1] = make_default_solid(1020.0f, 2.0e4f);
    pal.mats[1].eos_stiffness = 2.5e4f;
    pal.mats[1].viscosity     = 0.008f;
    pal.mats[1].hyperelastic_c1 = 0.25f;
    pal.mats[1].toe_strain = 0.04f;
    pal.mats[1].toe_stiffness_ratio = 0.15f;
    pal.mats[1].yield_strain = 0.08f;
    pal.mats[1].plastic_flow_rate = 15.0f;
    pal.mats[1].fracture_strain = 0.35f;
    pal.mats[1].contact_stiffness = 120.0f;
    pal.mats[1].contact_damping   = 0.02f;
    pal.mats[1].friction_static   = 0.35f;
    pal.mats[1].friction_dynamic  = 0.25f;
    pal.mats[1].thermal_conductivity = 40.0f;
    pal.mats[1].moisture_diffusivity = 1.0e-4f;
    pal.mats[1].max_active_stress = 4.5e4f; // physiological isometric active stress balanced against bulk EOS
    pal.mats[1].ignition_temp = 450.0f;
    pal.mats[1].combustion_heat = 8.0e5f;
    pal.mats[1].cook_temp = 335.0f;
    pal.mats[1].reaction_rate = 15.0f;
    // Mat 2: Stiff fibrous tendon / muscle / sheath
    pal.mats[2] = pal.mats[1];
    pal.mats[2].rest_density = 1100.0f;
    pal.mats[2].toe_strain = 0.02f;
    pal.mats[2].toe_stiffness_ratio = 0.20f;
    pal.mats[2].friction_static = 0.04f;
    pal.mats[2].friction_dynamic = 0.02f;
    if (is_peritendon) {
        // Sheath (0), SEBS peri-tendon gel (1), and inner tendon (2) form a bonded adhering composite
        pal.mats[0].adhesion_mask_lo = 0x7u;
        pal.mats[1].adhesion_mask_lo = 0x7u;
        pal.mats[2].adhesion_mask_lo = 0x7u;
    }
    pal.count = 3;

    SolverConfig cfg{};
    cfg.backend                = Backend::CUDA;
    cfg.max_particles          = max_p;
    cfg.max_bonds_per_particle = K;
    cfg.feature_flags          = flags;
    cfg.num_state_channels     = (C > 0 ? C : 2u);
    cfg.smoothing_radius       = h;
    cfg.domain_min             = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    cfg.domain_max             = Float4{dims.nx * dx + 4.0f * h + extra_x,
                                        dims.ny * dx + 4.0f * h,
                                        dims.nz * dx + 4.0f * h, 0.0f};
    cfg.gravity                = is_peritendon ? Float4{0.0f, 0.0f, 0.0f, 0.0f}
                                               : Float4{0.0f, -9.80665f, 0.0f, 0.0f};
    cfg.wall_stiffness         = 120.0f;
    cfg.wall_damping           = 0.02f;
    cfg.wall_friction_mu       = 0.1f;

    // Record free VRAM before allocating this solver
    cudaDeviceSynchronize();
    size_t free_before = 0, total_vram = 0;
    cudaMemGetInfo(&free_before, &total_vram);

    auto solver = std::make_unique<SoftMatterSolver>();
    if (!solver->init(cfg, pal)) {
        res.note = "CUDA init failed (OOM)";
        return res;
    }

    const float x0 = 2.0f * h;
    const float y0 = 1.5f * h;
    const float z0 = 2.0f * h;
    const float Ly = dims.ny * dx;

    const bool has_bonds = (flags & FEAT_FIBROUS_SOLIDS) != 0;
    const bool has_diff  = (flags & FEAT_STATE_DIFFUSION) != 0;
    const bool has_act   = (flags & FEAT_ACTIVE_BEHAVIOUR) != 0;

    // Populate particles on host
    for (int iz = 0; iz < dims.nz; ++iz) {
        for (int iy = 0; iy < dims.ny; ++iy) {
            for (int ix = 0; ix < dims.nx; ++ix) {
                float px = x0 + ix * dx;
                float py = y0 + iy * dx;
                float pz = z0 + iz * dx;
                float vx = 0.0f, vy = 0.0f, vz = 0.0f;
                uint32_t mid = has_bonds ? 1u : 0u;
                uint32_t bid = 1u;
                uint32_t pflags = has_bonds ? PFLAG_ACTIVE : (PFLAG_ACTIVE | PFLAG_FLUID_PHASE);

                if (scenario == "non_newtonian") {
                    vx = 0.35f * std::sin(6.2831853f * (iy * dx) / std::max(Ly, 1e-4f));
                } else if (scenario == "fibrous_contact") {
                    if (iy >= dims.ny / 2) {
                        bid = 2u;
                        mid = 2u;
                        vx  = 0.15f;
                    }
                } else if (is_peritendon) {
                    const int layer = iy % 6; // 0,5=fixed continuous sheath; 1,4=SEBS gel; 2,3=stiff continuous tendon
                    const bool is_sheath = (layer == 0 || layer == 5);
                    const bool is_tendon = (layer == 2 || layer == 3);
                    mid = is_sheath ? 0u : (is_tendon ? 2u : 1u);
                    if (is_sheath) {
                        pflags = PFLAG_ACTIVE | PFLAG_FIXED;
                    }
                } else if (scenario == "all_features_combined") {
                    if (iy < dims.ny / 3) {
                        mid = 0u;
                        pflags = PFLAG_ACTIVE | PFLAG_FLUID_PHASE;
                    } else if (iy < (2 * dims.ny) / 3) {
                        mid = 1u; bid = 1u;
                    } else {
                        mid = 2u; bid = 2u;
                    }
                }

                const uint32_t idx = solver->add_particle(px, py, pz, vx, vy, vz, m, h, mid, bid, bid, pflags);

                if (has_diff) {
                    float T = 295.0f;
                    float W = 0.5f;
                    if (scenario == "sources_sinks_diff") {
                        T = 285.0f + 55.0f * (static_cast<float>(iy) / std::max(dims.ny - 1, 1));
                        W = 0.2f + 0.7f * (static_cast<float>(ix) / std::max(dims.nx - 1, 1));
                    } else if (scenario == "phase_change") {
                        // Span solid (265 K) -> liquid (305 K) -> warm surface (370 K, near boiling)
                        T = 265.0f + 105.0f * (static_cast<float>(iy) / std::max(dims.ny - 1, 1));
                    } else if (scenario == "active_muscle_react" || scenario == "all_features_combined") {
                        if (ix < dims.nx / 6) T = 490.0f; // burning edge
                        else if (ix < dims.nx / 2) { T = 380.0f; W = 0.85f; } // cooking zone
                        else { T = 310.0f; W = 0.4f; } // active muscle zone
                    }
                    solver->set_state_channel(idx, CHAN_TEMPERATURE, T);
                    if (C > CHAN_MOISTURE) solver->set_state_channel(idx, CHAN_MOISTURE, W);
                }
                if (has_act && (scenario == "active_muscle_react" || scenario == "all_features_combined")) {
                    if (ix >= dims.nx / 2) {
                        solver->set_particle_activation(idx, 0.35f);
                    }
                }
            }
        }
    }

    // Build symmetric bonds for fibrous / solid profiles
    uint64_t undir_bonds = 0;
    if (has_bonds) {
        std::vector<uint8_t> slot_cnt(dims.particles, 0u);
        auto& hb = solver->host();
        auto idx3 = [&](int ix, int iy, int iz) -> uint32_t {
            return static_cast<uint32_t>((static_cast<uint64_t>(iz) * dims.ny + iy) * dims.nx + ix);
        };
        const float diag = dx * std::sqrt(2.0f);

        for (int iz = 0; iz < dims.nz; ++iz) {
            for (int iy = 0; iy < dims.ny; ++iy) {
                for (int ix = 0; ix < dims.nx; ++ix) {
                    const uint32_t a = idx3(ix, iy, iz);
                    if (hb.mat_body_flags[a].w & PFLAG_FLUID_PHASE) continue;

                    if (is_peritendon) {
                        const int layer = iy % 6;
                        const bool is_tendon = (layer == 2 || layer == 3);
                        const bool is_gel    = (layer == 1 || layer == 4);
                        const float k_gel = 0.8f,  c_gel = 0.003f;
                        const float k_ten = 45.0f, c_ten = 0.008f; // CFL-safe damping at m=8e-6 kg, dt=4e-5 s
                        const int shear_hop = 10; // 10*dx per layer => 20*dx over 2*dx gap = 1000% local shear!

                        if (ix + 1 < dims.nx) {
                            if (is_tendon && fast_add_bond(hb, slot_cnt, a, idx3(ix + 1, iy, iz), dx, k_ten, 5.0f, c_ten, BOND_FIBRE_J_CURVE)) undir_bonds++;
                            else if (is_gel && fast_add_bond(hb, slot_cnt, a, idx3(ix + 1, iy, iz), dx, k_gel, 20.0f, c_gel, BOND_HYPERELASTIC_GEL)) undir_bonds++;
                        }
                        if (iz + 1 < dims.nz) {
                            if (is_tendon && fast_add_bond(hb, slot_cnt, a, idx3(ix, iy, iz + 1), dx, 25.0f, 5.0f, 0.006f, BOND_ISOTROPIC_ELASTIC)) undir_bonds++;
                            else if (is_gel && fast_add_bond(hb, slot_cnt, a, idx3(ix, iy, iz + 1), dx, k_gel, 20.0f, c_gel, BOND_HYPERELASTIC_GEL)) undir_bonds++;
                        }
                        if (iy + 1 < dims.ny && layer < 5) {
                            if (layer == 2) {
                                if (fast_add_bond(hb, slot_cnt, a, idx3(ix, iy + 1, iz), dx, 25.0f, 5.0f, 0.006f, BOND_ISOTROPIC_ELASTIC)) undir_bonds++;
                            } else if (layer == 0 || layer == 1) {
                                // Bottom peri-tendon lamina sheared +10*dx per layer (rest length L0 = dx -> lambda = 10.05!)
                                if (ix + shear_hop < dims.nx) {
                                    if (fast_add_bond(hb, slot_cnt, a, idx3(ix + shear_hop, iy + 1, iz), dx, k_gel, 20.0f, c_gel, BOND_HYPERELASTIC_GEL)) undir_bonds++;
                                }
                            } else if (layer == 3 || layer == 4) {
                                // Top peri-tendon lamina symmetrically sheared -10*dx going upward to fixed upper sheath
                                if (ix >= shear_hop) {
                                    if (fast_add_bond(hb, slot_cnt, a, idx3(ix - shear_hop, iy + 1, iz), dx, k_gel, 20.0f, c_gel, BOND_HYPERELASTIC_GEL)) undir_bonds++;
                                }
                            }
                        }
                        if (is_tendon) {
                            if (ix + 1 < dims.nx && layer == 2 && fast_add_bond(hb, slot_cnt, a, idx3(ix + 1, iy + 1, iz), diag, 15.0f, 5.0f, 0.004f, BOND_ISOTROPIC_ELASTIC)) undir_bonds++;
                            if (ix + 1 < dims.nx && iz + 1 < dims.nz && fast_add_bond(hb, slot_cnt, a, idx3(ix + 1, iy, iz + 1), diag, 15.0f, 5.0f, 0.004f, BOND_ISOTROPIC_ELASTIC)) undir_bonds++;
                            if (layer == 2 && iz + 1 < dims.nz && fast_add_bond(hb, slot_cnt, a, idx3(ix, iy + 1, iz + 1), diag, 15.0f, 5.0f, 0.004f, BOND_ISOTROPIC_ELASTIC)) undir_bonds++;
                        }
                    } else {
                        uint32_t bx = BOND_FIBRE_J_CURVE;
                        uint32_t bm = BOND_ISOTROPIC_ELASTIC;
                        float lim = 2.0f;
                        if (scenario == "permanent_deform") {
                            if (iy < dims.ny / 3)      { bx = BOND_VISCOPLASTIC;  bm = BOND_VISCOPLASTIC;  lim = 1.5f; }
                            else if (iy < 2*dims.ny/3) { bx = BOND_DUCTILE_FIBRE; bm = BOND_ISOTROPIC_ELASTIC; lim = 0.4f; }
                            else                       { bx = BOND_BRITTLE;       bm = BOND_ISOTROPIC_ELASTIC; lim = 0.35f; }
                        } else if (scenario == "active_muscle_react" || scenario == "all_features_combined") {
                            if (ix >= dims.nx / 2) bx = BOND_ACTIVE_MUSCLE;
                        }
                        const float k_ax = 35.0f, k_dg = 15.0f, c_d = 0.014f;
                        const uint32_t body_a = hb.mat_body_flags[a].y;

                        auto try_b = [&](int jx, int jy, int jz, float L, float k, float cd, uint32_t bt) {
                            const uint32_t b = idx3(jx, jy, jz);
                            if (hb.mat_body_flags[b].w & PFLAG_FLUID_PHASE) return;
                            if (hb.mat_body_flags[b].y != body_a) return; // keep distinct contact bodies unbonded
                            if (fast_add_bond(hb, slot_cnt, a, b, L, k, lim, cd, bt)) undir_bonds++;
                        };
                        if (ix + 1 < dims.nx) try_b(ix + 1, iy, iz, dx, k_ax, c_d, bx);
                        if (iy + 1 < dims.ny) try_b(ix, iy + 1, iz, dx, k_ax, c_d, bm);
                        if (iz + 1 < dims.nz) try_b(ix, iy, iz + 1, dx, k_ax, c_d, bm);
                        if (ix + 1 < dims.nx && iy + 1 < dims.ny) try_b(ix + 1, iy + 1, iz, diag, k_dg, 0.5f * c_d, bm);
                        if (ix + 1 < dims.nx && iz + 1 < dims.nz) try_b(ix + 1, iy, iz + 1, diag, k_dg, 0.5f * c_d, bm);
                        if (iy + 1 < dims.ny && iz + 1 < dims.nz) try_b(ix, iy + 1, iz + 1, diag, k_dg, 0.5f * c_d, bm);
                    }
                }
            }
        }
    }

    // Configure opt-in emitter/sink or cutting blade when enabled
    if (flags & FEAT_SOURCES_SINKS) {
        EmitterDesc em{};
        const float r_tap = 3.0f * h;
        const float v_tap = 0.5f;
        // Exact continuity rate: A * v / dx^3 (~28,274 particles/s for r=12mm, v=0.5m/s, dx=2mm)
        const float rate_tap = (3.14159265f * r_tap * r_tap * v_tap) / (dx * dx * dx);
        em.pos_radius = Float4{x0 + 0.5f * dims.nx * dx, y0 + dims.ny * dx + 1.0f * h, z0 + 0.5f * dims.nz * dx, r_tap};
        em.dir_temp   = Float4{0.0f, -1.0f, 0.0f, 345.0f};
        em.vel_rate   = Float4{0.0f, -v_tap, 0.0f, rate_tap};
        em.mass_h_moist_acc = Float4{m, h, 0.9f, 0.0f};
        em.mat_body_active  = Uint4{0u, 0u, 1u, 0u};
        solver->add_emitter(em);

        SinkDesc sk{};
        sk.box_min   = Float4{x0 + 0.4f * dims.nx * dx, 0.0f, z0 + 0.4f * dims.nz * dx, 0.0f};
        sk.box_max   = Float4{x0 + 0.6f * dims.nx * dx, y0 + 0.5f * dx, z0 + 0.6f * dims.nz * dx, 0.0f};
        sk.flags_pad = Uint4{1u, INVALID_INDEX, 0u, 0u};
        solver->add_sink(sk);
    }
    if (flags & FEAT_PERMANENT_DEFORM) {
        CuttingBladeDesc blade{};
        const float cx = x0 + 0.5f * dims.nx * dx;
        const float cy = y0 + 0.85f * dims.ny * dx;
        blade.p0      = Float4{cx, cy, z0, 1.0f};
        blade.p1      = Float4{cx, cy, z0 + dims.nz * dx, 0.55f * dx};
        blade.prev_p0 = Float4{cx, cy + dx, z0, 0.0f};
        blade.prev_p1 = Float4{cx, cy + dx, z0 + dims.nz * dx, 0.0f};
        solver->set_cutting_blade(blade);
    }

    // Capture reference health geometry on host BEFORE stepping
    HealthMonitor monitor;
    monitor.capture_reference(*solver, dx, /*max_ref_triads=*/50000u);

    if (!solver->upload_to_device()) {
        res.note = "CUDA upload failed";
        return res;
    }

    // Warmup steps (ensures Thrust workspace + GPU boost clocks are settled before timing)
    for (int w = 0; w < warmup_steps; ++w) {
        solver->step(dt);
    }
    cudaDeviceSynchronize();

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_vram);
    const size_t est_bytes = SoftMatterSolver::estimate_device_bytes(
        max_p, solver->host().total_cells, flags, K, C);
    const size_t meas_bytes = (free_before > free_after) ? (free_before - free_after) : 0;

    // Timed GPU simulation loop
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < timed_steps; ++s) {
        solver->step(dt);
    }
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();

    // Download final state and run full stability + volume + bond-tangling verification
    solver->download_to_host();
    HealthThresholds th{};
    th.max_nn_samples     = 100000u;
    th.max_crossing_bonds = 50000u;
    if (is_peritendon) {
        // Under 1000% local simple shear (84.3 deg tilt), parallel strands pack to ~0.099*dx (~0.045*dx at free edge)
        th.bond_crossing_ratio = 0.02f;
    }
    if (scenario == "all_features_combined" || scenario == "phase_change") {
        // Thermal/phase transitions allow slightly wider density variation across solid/liquid/gas interface
        th.max_density_ratio = 1.45f;
    }
    const HealthReport hr = monitor.check(*solver, dt, th);

    res.particles          = solver->active_count();
    res.undir_bonds        = undir_bonds;
    res.est_vram_mib       = est_bytes / MIB;
    res.meas_vram_mib      = meas_bytes / MIB;
    res.steps_timed        = timed_steps;
    res.ms_per_step        = (secs * 1000.0) / timed_steps;
    res.steps_per_sec      = timed_steps / secs;
    res.mpart_steps_per_sec= (static_cast<double>(res.particles) * res.steps_per_sec) / 1e6;
    res.healthy            = hr.healthy();
    res.health_summary     = hr.summary();
    if (is_peritendon) {
        res.note = "1000% local shear dynamic recoil";
    } else if (flags & FEAT_PERMANENT_DEFORM) {
        res.note = "plastic+damage+brittle+blade cut";
    }

    // Explicitly destroy solver before returning so GPU VRAM & host RAM are freed immediately
    solver.reset();
    cudaDeviceSynchronize();
    return res;
}

} // namespace

int main(int argc, char** argv) {
    int timed_steps  = 30;
    int warmup_steps = 5;
    double vram_fraction = 0.485; // ~4,966 MiB allocated + ~150 MiB CUDA/Thrust overhead ≈ 5,120 MiB (50% of 10 GiB)
    std::string only = "all";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            timed_steps = std::max(5, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup_steps = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--vram-frac") == 0 && i + 1 < argc) {
            vram_fraction = std::clamp(std::atof(argv[++i]), 0.05, 0.50);
        } else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            only = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--steps N] [--warmup W] [--vram-frac F] [--only <profile|all>]\n", argv[0]);
            return 0;
        }
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "ERROR: No CUDA GPU detected.\n");
        return 1;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);

    std::printf("SoftMatterCore Large-Scale Half-VRAM Benchmark Suite\n");
    std::printf("  Device      : %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("  VRAM        : %.1f MiB total, %.1f MiB free before run\n", total_b / MIB, free_b / MIB);
    std::printf("  Target Alloc: %.1f MiB (%.1f%% of total VRAM; leaves ~150 MiB for Thrust/CUDA ctx => ~50%% total)\n",
                (total_b * vram_fraction) / MIB, 100.0 * vram_fraction);
    std::printf("  Timing Loop : %d warmup + %d timed steps per behaviour (dt = 4.0e-5 s, dx = 2 mm, h = 4 mm)\n",
                warmup_steps, timed_steps);

    const size_t half_vram   = total_b / 2;
    const size_t alloc_budget = static_cast<size_t>(static_cast<double>(total_b) * vram_fraction);
    if (alloc_budget + 512 * 1024 * 1024ULL > free_b) {
        std::fprintf(stderr, "ERROR: Insufficient free VRAM (%.1f MiB free, need %.1f MiB + 512 MiB desktop headroom).\n",
                     free_b / MIB, alloc_budget / MIB);
        return 1;
    }

    print_vram_capacity_table(total_b, half_vram);

    struct RunEntry {
        const char* name;
        const char* scenario;
        uint32_t    flags;
        uint32_t    K;
        uint32_t    C;
    };
    const RunEntry runs[] = {
        {"01_fluid_sph",            "fluid_sph",             FEAT_FLUID_SPH,                                                                                       0,  0},
        {"02_non_newtonian",        "non_newtonian",         FEAT_FLUID_SPH | FEAT_NON_NEWTONIAN,                                                                  0,  0},
        {"03_surface_tension",      "surface_tension",       FEAT_FLUID_SPH | FEAT_SURFACE_TENSION,                                                                0,  0},
        {"04_sources_sinks_diff",   "sources_sinks_diff",    FEAT_FLUID_SPH | FEAT_SOURCES_SINKS | FEAT_STATE_DIFFUSION,                                           0,  2},
        {"05_phase_change",         "phase_change",          FEAT_FLUID_SPH | FEAT_STATE_DIFFUSION | FEAT_PHASE_CHANGE,                                            0,  2},
        {"06_fibrous_contact",      "fibrous_contact",       FEAT_FLUID_SPH | FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS,                                        12,  0},
        {"07_permanent_deform",     "permanent_deform",      FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM,                                        12,  0},
        {"08_active_muscle_react",  "active_muscle_react",   FEAT_FLUID_SPH | FEAT_FIBROUS_SOLIDS | FEAT_STATE_DIFFUSION | FEAT_ACTIVE_BEHAVIOUR,                 12,  2},
        {"09_peritendon_shear",     "peritendon_shear",      FEAT_FLUID_SPH | FEAT_CONTACT_FRICTION | FEAT_FIBROUS_SOLIDS,                                        12,  0},
        {"10_all_features_combined","all_features_combined", FEAT_FLUID_SPH | FEAT_NON_NEWTONIAN | FEAT_SURFACE_TENSION | FEAT_CONTACT_FRICTION |
                                                             FEAT_SOURCES_SINKS | FEAT_STATE_DIFFUSION | FEAT_FIBROUS_SOLIDS | FEAT_PERMANENT_DEFORM |
                                                             FEAT_PHASE_CHANGE | FEAT_ACTIVE_BEHAVIOUR,                                                           12,  2},
    };

    std::printf("PART 2: LIVE HALF-VRAM BENCHMARKING & STABILITY VERIFICATION\n");
    std::vector<BenchResult> results;
    int failures = 0;

    for (const auto& r : runs) {
        if (only != "all" && only != r.name && only != r.scenario) continue;
        std::printf("\n>>> Running %-26s ... ", r.name);
        std::fflush(stdout);
        BenchResult br = run_profile(r.name, r.flags, r.K, r.C, alloc_budget, warmup_steps, timed_steps, r.scenario);
        std::printf("done! (%6.2f M part, %5.2f M bonds | est %.0f MiB, live %.0f MiB | %.2f ms/step = %.2f steps/s | %s)\n",
                    br.particles / 1e6, br.undir_bonds / 1e6,
                    br.est_vram_mib, br.meas_vram_mib,
                    br.ms_per_step, br.steps_per_sec,
                    br.health_summary.c_str());
        if (!br.healthy) failures++;
        results.push_back(std::move(br));
    }

    std::printf("\n=============================================================================================================================\n");
    std::printf("SUMMARY TABLE (%s, Half-VRAM Target = %.1f MiB)\n", prop.name, half_vram / MIB);
    std::printf("-----------------------------------------------------------------------------------------------------------------------------\n");
    std::printf("%-26s | %8s | %8s | %9s | %9s | %8s | %8s | %9s | %s\n",
                "Behaviour", "Part (M)", "Bond (M)", "Est MiB", "Live MiB", "ms/step", "steps/s", "M p*st/s", "Stability");
    std::printf("-----------------------------------------------------------------------------------------------------------------------------\n");
    for (const auto& br : results) {
        std::printf("%-26s | %8.2f | %8.2f | %9.1f | %9.1f | %8.2f | %8.2f | %9.1f | %s\n",
                    br.name.c_str(),
                    br.particles / 1e6,
                    br.undir_bonds / 1e6,
                    br.est_vram_mib,
                    br.meas_vram_mib,
                    br.ms_per_step,
                    br.steps_per_sec,
                    br.mpart_steps_per_sec,
                    br.healthy ? "PASS" : br.health_summary.c_str());
    }
    std::printf("=============================================================================================================================\n");
    std::printf("Overall stability verification: %d/%zu PASSED (%d failures).\n",
                static_cast<int>(results.size()) - failures, results.size(), failures);

    return failures == 0 ? 0 : 1;
}
