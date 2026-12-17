#include "sm_health.h"
#include "sm_kernels.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace sm {

namespace {

inline bool is_finite3(const Float4& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool is_finite4(const Float4& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

// Compute nearest-neighbor distances via uniform spatial hash (O(N); supports strided sampling for multi-M runs)
void compute_nn_distances(const SoftMatterHostBuffers& h,
                          const SimParams& params,
                          std::vector<float>& out_nn,
                          uint32_t max_samples = 0) {
    const uint32_t N = h.active_count;
    out_nn.assign(N, 1e9f);
    if (N < 2) return;

    const Int4 gres = params.grid_res;
    const uint32_t G = static_cast<uint32_t>(gres.w);
    const float inv_cell = params.cell_size_h.y;

    std::vector<uint32_t> cnt(G, 0u), off(G, 0u), order(N, 0u);
    std::vector<uint32_t> pcell(N, 0u);
    for (uint32_t i = 0; i < N; ++i) {
        const Float4 p = h.pos_h[i];
        if (!is_finite3(p)) continue;
        const uint32_t c = static_cast<uint32_t>(
            pos_to_cell(p.x, p.y, p.z, params.domain_min, inv_cell, gres));
        pcell[i] = c;
        cnt[c]++;
    }
    uint32_t sum = 0;
    for (uint32_t c = 0; c < G; ++c) { off[c] = sum; sum += cnt[c]; }
    std::vector<uint32_t> cur = off;
    for (uint32_t i = 0; i < N; ++i) {
        const Float4 p = h.pos_h[i];
        if (!is_finite3(p)) continue;
        order[cur[pcell[i]]++] = i;
    }

    const uint32_t stride = (max_samples > 0 && N > max_samples) ? (N / max_samples) : 1u;
    for (uint32_t i = 0; i < N; i += stride) {
        const Float4 pi = h.pos_h[i];
        if (!is_finite3(pi)) continue;
        const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((pi.x - params.domain_min.x) * inv_cell)), 0, gres.x - 1);
        const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((pi.y - params.domain_min.y) * inv_cell)), 0, gres.y - 1);
        const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((pi.z - params.domain_min.z) * inv_cell)), 0, gres.z - 1);

        float best_d2 = 1e18f;
        for (int32_t dz = -1; dz <= 1; ++dz) {
            const int32_t nz = cz + dz;
            if (nz < 0 || nz >= gres.z) continue;
            for (int32_t dy = -1; dy <= 1; ++dy) {
                const int32_t ny = cy + dy;
                if (ny < 0 || ny >= gres.y) continue;
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    const int32_t nx = cx + dx;
                    if (nx < 0 || nx >= gres.x) continue;
                    const uint32_t cell = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                    const uint32_t start = off[cell];
                    const uint32_t end   = start + cnt[cell];
                    for (uint32_t k = start; k < end; ++k) {
                        const uint32_t j = order[k];
                        if (j == i) continue;
                        if (h.mat_body_flags[j].w & PFLAG_GAS_PHASE) continue;
                        const Float4 pj = h.pos_h[j];
                        const float rx = pi.x - pj.x;
                        const float ry = pi.y - pj.y;
                        const float rz = pi.z - pj.z;
                        const float d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 < best_d2) best_d2 = d2;
                    }
                }
            }
        }
        if (best_d2 < 1e17f) out_nn[i] = std::sqrt(best_d2);
    }
}

inline uint64_t edge_key(uint32_t a, uint32_t b) {
    const uint32_t lo = (a < b) ? a : b;
    const uint32_t hi = (a < b) ? b : a;
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

} // anonymous namespace

std::string HealthReport::summary() const {
    std::ostringstream oss;
    oss << (healthy() ? "[HEALTHY]" : "[UNHEALTHY]");
    if (has_instability) {
        oss << " INSTABILITY(nan=" << nan_inf_count
            << ", esc=" << escaped_domain_count
            << ", vmax=" << max_speed
            << ", amax=" << max_accel
            << ", cfl=" << cfl_ratio << ")";
    }
    if (has_volume_collapse) {
        oss << " VOLUME_COLLAPSE(min_nn=" << min_nn_ratio
            << "x [cnt=" << collapsed_nn_count << "]"
            << ", med_nn=" << median_nn_ratio
            << "x, max_rho=" << max_density_ratio
            << "x [cnt=" << overcompressed_count << "]"
            << ", min_J=" << min_triad_vol_ratio
            << " [cnt=" << collapsed_triads << "])";
    }
    if (has_bond_tangling) {
        oss << " BOND_TANGLING(inv_triads=" << inverted_triads << "/" << intact_ref_triads
            << ", min_L/L0=" << min_bond_len_ratio << " [cnt=" << collapsed_bonds << "]"
            << ", max_L/L0=" << max_bond_len_ratio << " [cnt=" << overstretched_bonds << "]"
            << ", crossed=" << crossed_bond_pairs << ")";
    }
    return oss.str();
}

void HealthMonitor::capture_reference(const SoftMatterSolver& solver,
                                      float explicit_dx_ref,
                                      uint32_t max_ref_triads) {
    ref_triads_.clear();
    const auto& h = solver.host();
    const uint32_t N = h.active_count;

    if (explicit_dx_ref > 0.0f) {
        dx_ref_ = explicit_dx_ref;
    } else if (N >= 2) {
        std::vector<float> nn;
        compute_nn_distances(h, solver.params(), nn, N > 200000u ? 100000u : 0u);
        std::vector<float> valid;
        valid.reserve(std::min<uint32_t>(N, 200000u));
        for (float d : nn) {
            if (d > 1e-9f && d < 1e8f) valid.push_back(d);
        }
        if (!valid.empty()) {
            std::nth_element(valid.begin(), valid.begin() + valid.size() / 2, valid.end());
            dx_ref_ = valid[valid.size() / 2];
        } else {
            dx_ref_ = 0.5f * solver.params().cell_size_h.z;
        }
    } else {
        dx_ref_ = 0.5f * solver.params().cell_size_h.z;
    }

    // Record reference orthogonal 3D bond triads (strided cleanly when max_ref_triads > 0)
    if (!(h.feature_flags & FEAT_FIBROUS_SOLIDS) || N == 0) return;

    const uint32_t K = h.max_bonds_per_particle;
    const uint32_t p_stride = (max_ref_triads > 0 && N > max_ref_triads) ? (N / max_ref_triads) : 1u;
    for (uint32_t i = 0; i < N; i += p_stride) {
        const Float4 pi = h.pos_h[i];
        const size_t base = static_cast<size_t>(i) * K;
        std::vector<std::pair<float, uint32_t>> nbrs;
        for (uint32_t b = 0; b < K; ++b) {
            const uint32_t j = h.bond_partner[base + b];
            if (j == INVALID_INDEX || j >= N) continue;
            if (!(h.bond_type_flags[base + b] & BFLAG_INTACT)) continue;
            const Float4 pj = h.pos_h[j];
            const float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dist > 1e-9f) nbrs.emplace_back(dist, j);
        }
        if (nbrs.size() < 3) continue;
        // Prefer shortest (axial) neighbors first so we pick clean orthogonal lattice triads
        std::sort(nbrs.begin(), nbrs.end());
        const size_t limit = std::min<size_t>(nbrs.size(), 6);
        bool found = false;
        for (size_t a = 0; a < limit && !found; ++a) {
            for (size_t b = a + 1; b < limit && !found; ++b) {
                for (size_t c = b + 1; c < limit && !found; ++c) {
                    const Float4 pa = h.pos_h[nbrs[a].second];
                    const Float4 pb = h.pos_h[nbrs[b].second];
                    const Float4 pc = h.pos_h[nbrs[c].second];
                    const float e1x = pa.x - pi.x, e1y = pa.y - pi.y, e1z = pa.z - pi.z;
                    const float e2x = pb.x - pi.x, e2y = pb.y - pi.y, e2z = pb.z - pi.z;
                    const float e3x = pc.x - pi.x, e3y = pc.y - pi.y, e3z = pc.z - pi.z;
                    const float cx = e1y * e2z - e1z * e2y;
                    const float cy = e1z * e2x - e1x * e2z;
                    const float cz = e1x * e2y - e1y * e2x;
                    const float vol = cx * e3x + cy * e3y + cz * e3z;
                    const float norm3 = nbrs[a].first * nbrs[b].first * nbrs[c].first;
                    if (std::fabs(vol) > 0.65f * norm3) {
                        ref_triads_.push_back(RefBondTriad{
                            h.particle_id[i],
                            h.particle_id[nbrs[a].second],
                            h.particle_id[nbrs[b].second],
                            h.particle_id[nbrs[c].second],
                            vol
                        });
                        found = true;
                    }
                }
            }
        }
    }
}

HealthReport HealthMonitor::check(const SoftMatterSolver& solver,
                                  float dt,
                                  const HealthThresholds& thresh) const {
    HealthReport rep{};
    const auto& h       = solver.host();
    const auto& params  = solver.params();
    const auto& palette = solver.palette();
    const uint32_t N    = h.active_count;
    const float dx_use  = (dx_ref_ > 1e-9f) ? dx_ref_ : (0.5f * params.cell_size_h.z);
    rep.dx_ref          = dx_use;
    rep.total_ref_triads = static_cast<uint32_t>(ref_triads_.size());

    if (N == 0) return rep;

    // -----------------------------------------------------------------------
    // 1. Numerical Instability Checks
    // -----------------------------------------------------------------------
    const float h_def = params.cell_size_h.z;
    const float esc_m = thresh.domain_escape_margin * h_def;

    for (uint32_t i = 0; i < N; ++i) {
        const Float4 p  = h.pos_h[i];
        const Float4 vm = h.vel_mass[i];
        const Float4 fd = h.force_density[i];
        const Float4 pv = h.pressure_visc[i];

        if (!is_finite4(p) || !is_finite4(vm) || !is_finite4(fd) || !is_finite4(pv)) {
            rep.nan_inf_count++;
            continue;
        }
        if (p.x < params.domain_min.x - esc_m || p.x > params.domain_max.x + esc_m ||
            p.y < params.domain_min.y - esc_m || p.y > params.domain_max.y + esc_m ||
            p.z < params.domain_min.z - esc_m || p.z > params.domain_max.z + esc_m) {
            rep.escaped_domain_count++;
        }

        const float spd = std::sqrt(vm.x * vm.x + vm.y * vm.y + vm.z * vm.z);
        if (spd > rep.max_speed) rep.max_speed = spd;

        if (vm.w > 0.0f && !(h.mat_body_flags[i].w & PFLAG_FIXED)) {
            const float acc = std::sqrt(fd.x * fd.x + fd.y * fd.y + fd.z * fd.z) / vm.w;
            if (acc > rep.max_accel) rep.max_accel = acc;
        }
    }

    if (h.feature_flags & FEAT_STATE_DIFFUSION) {
        for (uint32_t c = 0; c < h.num_state_channels; ++c) {
            const size_t base = static_cast<size_t>(c) * h.max_particles;
            for (uint32_t i = 0; i < N; ++i) {
                if (!std::isfinite(h.state_channels[base + i])) rep.nan_inf_count++;
            }
        }
    }

    if (dt > 0.0f) {
        const float cfl_dt = solver.compute_cfl_dt();
        if (cfl_dt > 1e-12f) rep.cfl_ratio = dt / cfl_dt;
    }

    if (rep.nan_inf_count > 0 ||
        rep.escaped_domain_count > 0 ||
        rep.max_speed > thresh.max_speed_m_s ||
        rep.max_accel > thresh.max_accel_m_s2 ||
        (thresh.max_cfl_ratio > 0.0f && rep.cfl_ratio > thresh.max_cfl_ratio)) {
        rep.has_instability = true;
    }

    // -----------------------------------------------------------------------
    // 2. Volume Collapse of Weakly Compressible Solids & Liquids
    // -----------------------------------------------------------------------
    // 2a. Nearest-neighbor spacing collapse (O(N) spatial hash; strided when max_nn_samples > 0)
    if (thresh.check_nn_collapse && N >= 2) {
        std::vector<float> nn;
        compute_nn_distances(h, params, nn, thresh.max_nn_samples);
        std::vector<float> valid_ratios;
        valid_ratios.reserve(thresh.max_nn_samples > 0 ? std::min(N, thresh.max_nn_samples + 1024u) : N);
        float min_r = 1e9f;
        for (uint32_t i = 0; i < N; ++i) {
            if (h.mat_body_flags[i].w & PFLAG_GAS_PHASE) continue;
            if (nn[i] < 1e8f) {
                const float ratio = nn[i] / dx_use;
                valid_ratios.push_back(ratio);
                if (ratio < min_r) min_r = ratio;
                if (ratio < thresh.min_nn_ratio) rep.collapsed_nn_count++;
            }
        }
        if (!valid_ratios.empty()) {
            rep.min_nn_ratio = min_r;
            std::nth_element(valid_ratios.begin(), valid_ratios.begin() + valid_ratios.size() / 2, valid_ratios.end());
            rep.median_nn_ratio = valid_ratios[valid_ratios.size() / 2];
        }
        if (rep.collapsed_nn_count > 0 || rep.median_nn_ratio < thresh.min_median_nn_ratio) {
            rep.has_volume_collapse = true;
        }
    }

    // 2b. Weakly compressible density spike check (rho / rho_0)
    if (thresh.check_density_collapse) {
        float max_rr = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            const Uint4 mbf = h.mat_body_flags[i];
            if (mbf.w & (PFLAG_GAS_PHASE | PFLAG_FIXED)) continue;
            const uint32_t mid = (mbf.x < palette.count) ? mbf.x : 0u;
            const float rho0 = sm_max(palette.mats[mid].rest_density, 1e-3f);
            const float rr = h.force_density[i].w / rho0;
            if (rr > max_rr) max_rr = rr;
            if (rr > thresh.max_density_ratio) rep.overcompressed_count++;
        }
        rep.max_density_ratio = max_rr;
        if (rep.overcompressed_count > 0) {
            rep.has_volume_collapse = true;
        }
    }

    // -----------------------------------------------------------------------
    // 3. Bond Tangling, Orientation Inversion & Solid Triad Volume Collapse
    // -----------------------------------------------------------------------
    if (h.feature_flags & FEAT_FIBROUS_SOLIDS) {
        const uint32_t K = h.max_bonds_per_particle;

        // Flat O(N) persistent particle_id -> current sorted index lookup (10x less RAM than unordered_map!)
        uint32_t max_pid = 0;
        for (uint32_t i = 0; i < N; ++i) {
            if (h.particle_id[i] != INVALID_INDEX && h.particle_id[i] > max_pid) max_pid = h.particle_id[i];
        }
        std::vector<uint32_t> pid_to_idx;
        if (max_pid < 64000000u) {
            pid_to_idx.assign(max_pid + 1u, INVALID_INDEX);
            for (uint32_t i = 0; i < N; ++i) {
                if (h.particle_id[i] <= max_pid) pid_to_idx[h.particle_id[i]] = i;
            }
        }
        auto find_pid = [&](uint32_t pid) -> uint32_t {
            if (pid < pid_to_idx.size()) return pid_to_idx[pid];
            return INVALID_INDEX;
        };
        auto has_intact_bond_idx = [&](uint32_t idx_a, uint32_t idx_b) -> bool {
            const size_t base = static_cast<size_t>(idx_a) * K;
            for (uint32_t b = 0; b < K; ++b) {
                if (h.bond_partner[base + b] == idx_b && (h.bond_type_flags[base + b] & BFLAG_INTACT)) {
                    return true;
                }
            }
            return false;
        };

        struct ActiveBondSeg { uint32_t a, b; Float4 pa, pb; };
        std::vector<ActiveBondSeg> active_segs;
        const bool collect_segs = thresh.check_bond_crossing;
        const uint32_t seg_cap  = thresh.max_crossing_bonds;
        if (collect_segs) {
            active_segs.reserve(seg_cap > 0 ? seg_cap : static_cast<size_t>(N) * 4);
        }

        // Full 100% bond scan for length collapse / overstretch / NaN L0
        float min_lr = 1e9f, max_lr = 0.0f;
        uint64_t bond_seen = 0;
        const uint64_t est_bonds = static_cast<uint64_t>(N) * 4;
        const uint64_t seg_stride = (seg_cap > 0 && est_bonds > seg_cap) ? (est_bonds / seg_cap) : 1ull;

        for (uint32_t i = 0; i < N; ++i) {
            const Float4 pi = h.pos_h[i];
            const size_t base = static_cast<size_t>(i) * K;
            for (uint32_t b = 0; b < K; ++b) {
                const uint32_t j = h.bond_partner[base + b];
                if (j == INVALID_INDEX || j >= N || j <= i) continue;
                const uint32_t tf = h.bond_type_flags[base + b];
                if (!(tf & BFLAG_INTACT)) continue;

                const float L0 = h.bond_restlen[base + b];
                if (!std::isfinite(L0) || L0 <= 1e-12f) {
                    rep.nan_inf_count++;
                    rep.has_instability = true;
                    continue;
                }
                const Float4 pj = h.pos_h[j];
                const float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
                const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
                const float lr = dist / L0;
                if (lr < min_lr) min_lr = lr;
                if (lr > max_lr) max_lr = lr;

                const uint32_t btype = get_bond_type(tf);
                if (lr < thresh.min_bond_len_ratio) rep.collapsed_bonds++;
                if (btype != BOND_HYPERELASTIC_GEL && lr > thresh.max_bond_len_ratio) {
                    rep.overstretched_bonds++;
                }

                if (collect_segs && (bond_seen % seg_stride == 0) &&
                    (seg_cap == 0 || active_segs.size() < seg_cap)) {
                    active_segs.push_back(ActiveBondSeg{i, j, pi, pj});
                }
                bond_seen++;
            }
        }
        if (min_lr < 1e8f) {
            rep.min_bond_len_ratio = min_lr;
            rep.max_bond_len_ratio = max_lr;
        }
        if (rep.collapsed_bonds > 0 || rep.overstretched_bonds > 0) {
            rep.has_bond_tangling = true;
        }

        // 3a. Reference triad signed-volume check (detects BOTH solid volume collapse AND triad inversion!)
        float min_J = 1e9f;
        for (const auto& tri : ref_triads_) {
            const uint32_t i0 = find_pid(tri.pid0);
            const uint32_t i1 = find_pid(tri.pid1);
            const uint32_t i2 = find_pid(tri.pid2);
            const uint32_t i3 = find_pid(tri.pid3);
            if (i0 == INVALID_INDEX || i1 == INVALID_INDEX ||
                i2 == INVALID_INDEX || i3 == INVALID_INDEX) continue;

            if (!has_intact_bond_idx(i0, i1) ||
                !has_intact_bond_idx(i0, i2) ||
                !has_intact_bond_idx(i0, i3)) continue;

            rep.intact_ref_triads++;
            const Float4 p0 = h.pos_h[i0];
            const Float4 p1 = h.pos_h[i1];
            const Float4 p2 = h.pos_h[i2];
            const Float4 p3 = h.pos_h[i3];
            const float e1x = p1.x - p0.x, e1y = p1.y - p0.y, e1z = p1.z - p0.z;
            const float e2x = p2.x - p0.x, e2y = p2.y - p0.y, e2z = p2.z - p0.z;
            const float e3x = p3.x - p0.x, e3y = p3.y - p0.y, e3z = p3.z - p0.z;
            const float cx = e1y * e2z - e1z * e2y;
            const float cy = e1z * e2x - e1x * e2z;
            const float cz = e1x * e2y - e1y * e2x;
            const float vol = cx * e3x + cy * e3y + cz * e3z;
            const float J = vol / tri.ref_signed_vol;

            if (J < min_J) min_J = J;
            if (J <= 0.0f) {
                rep.inverted_triads++;
            } else if (J < thresh.min_triad_vol_ratio) {
                rep.collapsed_triads++;
            }
        }
        if (min_J < 1e8f) rep.min_triad_vol_ratio = min_J;

        if (thresh.check_triad_collapse && rep.collapsed_triads > 0) {
            rep.has_volume_collapse = true;
        }
        if (thresh.check_bond_inversion && rep.inverted_triads > 0) {
            rep.has_bond_tangling = true;
        }

        // 3b. Non-adjacent bond-to-bond geometric crossing check (spatial-grid accelerated)
        if (thresh.check_bond_crossing && !active_segs.empty()) {
            const Int4 gres = params.grid_res;
            const uint32_t G = static_cast<uint32_t>(gres.w);
            const float inv_cell = params.cell_size_h.y;
            const float clear2 = (thresh.bond_crossing_ratio * dx_use) * (thresh.bond_crossing_ratio * dx_use);

            std::vector<std::vector<uint32_t>> cell_bonds(G);
            for (uint32_t s = 0; s < active_segs.size(); ++s) {
                const auto& seg = active_segs[s];
                const float mx = 0.5f * (seg.pa.x + seg.pb.x);
                const float my = 0.5f * (seg.pa.y + seg.pb.y);
                const float mz = 0.5f * (seg.pa.z + seg.pb.z);
                const uint32_t c = static_cast<uint32_t>(
                    pos_to_cell(mx, my, mz, params.domain_min, inv_cell, gres));
                cell_bonds[c].push_back(s);
            }

            for (uint32_t s1 = 0; s1 < active_segs.size(); ++s1) {
                const auto& b1 = active_segs[s1];
                const float mx = 0.5f * (b1.pa.x + b1.pb.x);
                const float my = 0.5f * (b1.pa.y + b1.pb.y);
                const float mz = 0.5f * (b1.pa.z + b1.pb.z);
                const int32_t cx = std::clamp(static_cast<int32_t>(std::floor((mx - params.domain_min.x) * inv_cell)), 0, gres.x - 1);
                const int32_t cy = std::clamp(static_cast<int32_t>(std::floor((my - params.domain_min.y) * inv_cell)), 0, gres.y - 1);
                const int32_t cz = std::clamp(static_cast<int32_t>(std::floor((mz - params.domain_min.z) * inv_cell)), 0, gres.z - 1);

                for (int32_t dz = -1; dz <= 1; ++dz) {
                    const int32_t nz = cz + dz;
                    if (nz < 0 || nz >= gres.z) continue;
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        const int32_t ny = cy + dy;
                        if (ny < 0 || ny >= gres.y) continue;
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            const int32_t nx = cx + dx;
                            if (nx < 0 || nx >= gres.x) continue;
                            const uint32_t cell = static_cast<uint32_t>((nz * gres.y + ny) * gres.x + nx);
                            for (uint32_t s2 : cell_bonds[cell]) {
                                if (s2 <= s1) continue;
                                const auto& b2 = active_segs[s2];
                                if (b1.a == b2.a || b1.a == b2.b || b1.b == b2.a || b1.b == b2.b) continue;
                                const bool same_quad_diags =
                                    has_intact_bond_idx(b1.a, b2.a) &&
                                    has_intact_bond_idx(b1.a, b2.b) &&
                                    has_intact_bond_idx(b1.b, b2.a) &&
                                    has_intact_bond_idx(b1.b, b2.b);
                                if (same_quad_diags) continue;

                                const float d2 = segment_segment_dist2(
                                    b1.pa.x, b1.pa.y, b1.pa.z, b1.pb.x, b1.pb.y, b1.pb.z,
                                    b2.pa.x, b2.pa.y, b2.pa.z, b2.pb.x, b2.pb.y, b2.pb.z);
                                if (d2 < clear2) {
                                    rep.crossed_bond_pairs++;
                                }
                            }
                        }
                    }
                }
            }
            if (rep.crossed_bond_pairs > 0) {
                rep.has_bond_tangling = true;
            }
        }
    }

    return rep;
}

} // namespace sm
