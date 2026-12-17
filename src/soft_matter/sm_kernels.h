#pragma once

#include "sm_types.h"
#include <cmath>

namespace sm {

// ---------------------------------------------------------------------------
// Portable fp32 math helpers (identical on CPU, CUDA, and translatable 1:1 to GLSL/OpenCL)
// ---------------------------------------------------------------------------
static constexpr float SM_PI = 3.14159265358979323846f;

SM_HD inline float sm_min(float a, float b) { return a < b ? a : b; }
SM_HD inline float sm_max(float a, float b) { return a > b ? a : b; }
SM_HD inline float sm_clamp(float x, float lo, float hi) { return sm_min(sm_max(x, lo), hi); }
SM_HD inline float sm_abs(float x) { return x < 0.0f ? -x : x; }

SM_HD inline float f3_dot(float ax, float ay, float az, float bx, float by, float bz) {
    return ax * bx + ay * by + az * bz;
}

// ---------------------------------------------------------------------------
// 3D Wendland C2 SPH Kernel (support radius H = h; q = r / h in [0, 1])
// Normalized in 3D: integral_{r <= h} W(r, h) 4 pi r^2 dr = 1
//
// W_C2(q, h) = (21 / (2 * pi * h^3)) * (1 - q)^4 * (4*q + 1)
// dW_C2/dr   = (21 / (2 * pi * h^4)) * (-20 * q * (1 - q)^3)
//            = -(210 / (pi * h^4)) * q * (1 - q)^3
// grad W     = (dW/dr) * (r_vec / r) = -(210 / (pi * h^5)) * (1 - q)^3 * r_vec
// Notice grad W is finite and smooth at r -> 0 (no 1/r singularity, no pairing instability!).
// ---------------------------------------------------------------------------
SM_HD inline float wendland_c2_W(float r, float h) {
    if (r >= h || h <= 0.0f) return 0.0f;
    const float q = r / h;
    const float omq = 1.0f - q;
    const float omq2 = omq * omq;
    const float sigma = 21.0f / (2.0f * SM_PI * h * h * h);
    return sigma * omq2 * omq2 * (4.0f * q + 1.0f);
}

// Returns scalar G such that grad_i W(r_i - r_j, h) = G * (r_i - r_j)
// (G <= 0 for r < h, so pressure gradient -(Pi/rhoi^2 + Pj/rhoj^2) * grad W pushes i away from j).
SM_HD inline float wendland_c2_grad_factor(float r, float h) {
    if (r >= h || h <= 0.0f) return 0.0f;
    const float q = r / h;
    const float omq = 1.0f - q;
    const float h2 = h * h;
    const float h5 = h2 * h2 * h;
    return -(210.0f / (SM_PI * h5)) * (omq * omq * omq);
}

// ---------------------------------------------------------------------------
// 3D Wendland C4 SPH Kernel (support radius H = h; q = r / h in [0, 1])
// W_C4(q, h) = (495 / (32 * pi * h^3)) * (1 - q)^6 * (35/3 * q^2 + 6*q + 1)
// dW_C4/dr   = (495 / (32 * pi * h^4)) * (-56/3) * q * (1 - q)^5 * (5*q + 1)
//            = -(1155 / (4 * pi * h^4)) * q * (1 - q)^5 * (5*q + 1)
// grad W     = -(1155 / (4 * pi * h^5)) * (1 - q)^5 * (5*q + 1) * r_vec
// ---------------------------------------------------------------------------
SM_HD inline float wendland_c4_W(float r, float h) {
    if (r >= h || h <= 0.0f) return 0.0f;
    const float q = r / h;
    const float omq = 1.0f - q;
    const float omq2 = omq * omq;
    const float omq6 = omq2 * omq2 * omq2;
    const float sigma = 495.0f / (32.0f * SM_PI * h * h * h);
    return sigma * omq6 * ((35.0f / 3.0f) * q * q + 6.0f * q + 1.0f);
}

SM_HD inline float wendland_c4_grad_factor(float r, float h) {
    if (r >= h || h <= 0.0f) return 0.0f;
    const float q = r / h;
    const float omq = 1.0f - q;
    const float omq2 = omq * omq;
    const float omq5 = omq2 * omq2 * omq;
    const float h2 = h * h;
    const float h5 = h2 * h2 * h;
    return -(1155.0f / (4.0f * SM_PI * h5)) * omq5 * (5.0f * q + 1.0f);
}

// Dispatcher (supports symmetric variable-radius evaluation for Phase 3 multi-res!)
SM_HD inline float sph_W(float r, float h, uint32_t kernel_type) {
    return (kernel_type == KERNEL_WENDLAND_C4) ? wendland_c4_W(r, h) : wendland_c2_W(r, h);
}

SM_HD inline float sph_grad_factor(float r, float h, uint32_t kernel_type) {
    return (kernel_type == KERNEL_WENDLAND_C4) ? wendland_c4_grad_factor(r, h) : wendland_c2_grad_factor(r, h);
}

SM_HD inline float sph_W_sym(float r, float hi, float hj, uint32_t kernel_type) {
    if (hi == hj) return sph_W(r, hi, kernel_type);
    return 0.5f * (sph_W(r, hi, kernel_type) + sph_W(r, hj, kernel_type));
}

SM_HD inline float sph_grad_factor_sym(float r, float hi, float hj, uint32_t kernel_type) {
    if (hi == hj) return sph_grad_factor(r, hi, kernel_type);
    return 0.5f * (sph_grad_factor(r, hi, kernel_type) + sph_grad_factor(r, hj, kernel_type));
}

// ---------------------------------------------------------------------------
// Akinci et al. (2013) Surface Tension Cohesion Kernel C(r, h)
// Repulsive at short range (r < h/2), attractive at medium range (h/2 < r < h).
// ---------------------------------------------------------------------------
SM_HD inline float akinci_cohesion_C(float r, float h) {
    if (r <= 0.0f || r >= h || h <= 0.0f) return 0.0f;
    const float h3 = h * h * h;
    const float h6 = h3 * h3;
    const float h9 = h6 * h3;
    const float coeff = 32.0f / (SM_PI * h9);
    const float hmr = h - r;
    const float hmr3 = hmr * hmr * hmr;
    const float r3 = r * r * r;
    if (2.0f * r > h) {
        return coeff * hmr3 * r3;
    } else {
        return coeff * (2.0f * hmr3 * r3 - (h6 / 64.0f));
    }
}

// Akinci et al. (2013) Boundary Adhesion Kernel A(r, h)
SM_HD inline float akinci_adhesion_A(float r, float h) {
    if (r <= 0.5f * h || r >= h || h <= 0.0f) return 0.0f;
    const float h325 = powf(h, 3.25f);
    const float inner = (-4.0f * r * r / h) + 6.0f * r - 2.0f * h;
    if (inner <= 0.0f) return 0.0f;
    return (0.007f / h325) * powf(inner, 0.25f);
}

// ---------------------------------------------------------------------------
// Tait / Weakly-Compressible Equation of State
// P = B * ( (rho / rho0)^gamma - 1 ), clamped >= 0 to prevent artificial tensile clumping
// (surface tension handles physical cohesion explicitly when FEAT_SURFACE_TENSION is on).
// ---------------------------------------------------------------------------
SM_HD inline float tait_pressure(float rho, float rho0, float B, float gamma) {
    if (rho <= rho0 || rho0 <= 0.0f) return 0.0f;
    const float ratio = rho / rho0;
    if (gamma == 1.0f) {
        return B * (ratio - 1.0f);
    }
    // Fast integer power for gamma == 7.0f
    if (gamma == 7.0f) {
        const float r2 = ratio * ratio;
        const float r4 = r2 * r2;
        return B * (r4 * r2 * ratio - 1.0f);
    }
    return B * (powf(ratio, gamma) - 1.0f);
}

// ---------------------------------------------------------------------------
// Material interaction helpers (adhesion mask, friction, harmonic diffusivity)
// ---------------------------------------------------------------------------
SM_HD inline bool material_adheres_to(const MaterialClass& ma, uint32_t class_b) {
    if (class_b < 32u) return ((ma.adhesion_mask_lo >> class_b) & 1u) != 0u;
    if (class_b < 64u) return ((ma.adhesion_mask_hi >> (class_b - 32u)) & 1u) != 0u;
    return false;
}

SM_HD inline bool materials_can_adhere(const MaterialClass& ma, uint32_t id_a,
                                       const MaterialClass& mb, uint32_t id_b) {
    return material_adheres_to(ma, id_b) && material_adheres_to(mb, id_a);
}

SM_HD inline float harmonic_mean(float a, float b) {
    const float s = a + b;
    return (s > 1e-12f) ? (2.0f * a * b / s) : 0.0f;
}

// ---------------------------------------------------------------------------
// Cross / Carreau Non-Newtonian Shear-Thinning Viscosity
// mu(gamma_dot) = mu_min + (mu_max - mu_min) / (1 + (k * gamma_dot)^(1 - n))
// For Newtonian materials (k <= 0 or n >= 1), returns mat.viscosity.
// ---------------------------------------------------------------------------
SM_HD inline float non_newtonian_viscosity(const MaterialClass& mat, float gamma_dot) {
    if (mat.shear_thin_k <= 0.0f || mat.shear_thin_n >= 0.9999f || mat.visc_max <= mat.visc_min) {
        return mat.viscosity;
    }
    const float kg = mat.shear_thin_k * sm_max(gamma_dot, 0.0f);
    const float denom = 1.0f + powf(kg, 1.0f - mat.shear_thin_n);
    return mat.visc_min + (mat.visc_max - mat.visc_min) / denom;
}

// ---------------------------------------------------------------------------
// Deterministic Emitter Disk Sampling (Fibonacci Golden-Angle Disk)
// Identical on CPU & CUDA so sources match bit-for-bit in --parity tests.
// ---------------------------------------------------------------------------
SM_HD inline void sample_emitter_disk(const EmitterDesc& e, uint32_t sample_idx,
                                      float& ox, float& oy, float& oz) {
    // Normalize emitter axis
    float nx = e.dir_temp.x, ny = e.dir_temp.y, nz = e.dir_temp.z;
    const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
    if (nlen > 1e-6f) {
        nx /= nlen; ny /= nlen; nz /= nlen;
    } else {
        nx = 0.0f; ny = -1.0f; nz = 0.0f;
    }
    // Build orthonormal tangent frame (u, v) perpendicular to n
    float ux, uy, uz;
    if (sm_abs(nx) < 0.9f) {
        // cross((1,0,0), n) = (0, -nz, ny)
        ux = 0.0f; uy = -nz; uz = ny;
    } else {
        // cross((0,1,0), n) = (nz, 0, -nx)
        ux = nz; uy = 0.0f; uz = -nx;
    }
    const float ulen = sqrtf(ux * ux + uy * uy + uz * uz);
    ux /= ulen; uy /= ulen; uz /= ulen;
    const float vx = ny * uz - nz * uy;
    const float vy = nz * ux - nx * uz;
    const float vz = nx * uy - ny * ux;

    // Golden-angle spiral on disk of radius R
    const float R = e.pos_radius.w;
    const uint32_t k = sample_idx % 64u;
    const float r_frac = sqrtf((static_cast<float>(k) + 0.5f) / 64.0f);
    const float theta  = static_cast<float>(sample_idx) * 2.39996323f; // golden angle
    const float rr     = R * r_frac;
    const float cu     = rr * cosf(theta);
    const float cv     = rr * sinf(theta);

    ox = e.pos_radius.x + cu * ux + cv * vx;
    oy = e.pos_radius.y + cu * uy + cv * vy;
    oz = e.pos_radius.z + cu * uz + cv * vz;
}

SM_HD inline bool point_in_sink(const SinkDesc& s, float px, float py, float pz, uint32_t mat_id) {
    if (s.flags_pad.x == 0u) return false;
    if (s.flags_pad.y != INVALID_INDEX && s.flags_pad.y != mat_id) return false;
    return (px >= s.box_min.x && px <= s.box_max.x &&
            py >= s.box_min.y && py <= s.box_max.y &&
            pz >= s.box_min.z && pz <= s.box_max.z);
}

// ---------------------------------------------------------------------------
// Phase 2: 3D Segment-to-Segment Closest Distance Squared (for Geometric Cutting)
// Returns squared distance between segment A(a0,a1) and segment B(b0,b1).
// ---------------------------------------------------------------------------
SM_HD inline float segment_segment_dist2(
    float a0x, float a0y, float a0z, float a1x, float a1y, float a1z,
    float b0x, float b0y, float b0z, float b1x, float b1y, float b1z) {
    const float ux = a1x - a0x, uy = a1y - a0y, uz = a1z - a0z;
    const float vx = b1x - b0x, vy = b1y - b0y, vz = b1z - b0z;
    const float wx = a0x - b0x, wy = a0y - b0y, wz = a0z - b0z;

    const float a = ux * ux + uy * uy + uz * uz;
    const float b = ux * vx + uy * vy + uz * vz;
    const float c = vx * vx + vy * vy + vz * vz;
    const float d = ux * wx + uy * wy + uz * wz;
    const float e = vx * wx + vy * wy + vz * wz;
    const float D = a * c - b * b;

    float sN, sD = D;
    float tN, tD = D;

    if (D < 1e-12f) {
        sN = 0.0f; sD = 1.0f;
        tN = e;    tD = c;
    } else {
        sN = (b * e - c * d);
        tN = (a * e - b * d);
        if (sN < 0.0f) {
            sN = 0.0f; tN = e; tD = c;
        } else if (sN > sD) {
            sN = sD;   tN = e + b; tD = c;
        }
    }

    if (tN < 0.0f) {
        tN = 0.0f;
        if (-d < 0.0f)      sN = 0.0f;
        else if (-d > a)    sN = sD;
        else { sN = -d;     sD = a; }
    } else if (tN > tD) {
        tN = tD;
        if ((-d + b) < 0.0f)   sN = 0.0f;
        else if ((-d + b) > a) sN = sD;
        else { sN = (-d + b);  sD = a; }
    }

    const float sc = (sm_abs(sN) < 1e-12f) ? 0.0f : (sN / sD);
    const float tc = (sm_abs(tN) < 1e-12f) ? 0.0f : (tN / tD);

    const float dx = wx + sc * ux - tc * vx;
    const float dy = wy + sc * uy - tc * vy;
    const float dz = wz + sc * uz - tc * vz;
    return dx * dx + dy * dy + dz * dz;
}

// ---------------------------------------------------------------------------
// Phase 2: Anisotropic Fibrous, Hyper-Elastic, Plastic, Brittle, Ductile &
// Hill-Type Active Muscle Bond Constitutive Law (100% Symmetric & Gather-Safe)
// ---------------------------------------------------------------------------
SM_HD inline float evaluate_bond_force_and_state(
    uint32_t& tf,
    float&    L0,
    float&    damage,
    float&    plastic_strain,
    bool&     mark_fractured,
    float     dist,
    float     k_spring,
    float     c_damp,
    float     limit_strain,
    float     rel_v_axial,
    float     dt,
    const MaterialClass& mati,
    const MaterialClass& matj,
    float     melt_factor,        // 0 = solid, 1 = melted fluid
    float     active_signal,      // [0, 1] average muscle activation
    float     cook_factor,        // [0, 1] average cooking/stiffening progress
    float     char_factor,        // [0, 1] average charring/weakening progress
    bool      enable_deform) {
    mark_fractured = false;
    if (!(tf & BFLAG_INTACT) || L0 <= 1e-12f) return 0.0f;

    // Phase-change melt softening: break bond cleanly once melted
    if (melt_factor >= 0.95f) {
        tf = (tf & ~BFLAG_INTACT) | BFLAG_BROKEN;
        return 0.0f;
    }

    const float strain = (dist - L0) / L0;
    const float lambda = dist / L0;
    const uint32_t btype = get_bond_type(tf);

    // Effective stiffness scaling from melting, cooking (coagulation), and charring (embrittlement)
    const float env_scale = sm_max(0.0f, 1.0f - melt_factor)
                          * (1.0f + 3.0f * cook_factor)
                          * sm_max(0.05f, 1.0f - 0.85f * char_factor);
    const float k_eff_base = k_spring * env_scale;

    // Permanent deformation updates (symmetric on both endpoints!)
    if (enable_deform) {
        if (btype == BOND_VISCOPLASTIC) {
            const float eps_y = sm_max(0.5f * (mati.yield_strain + matj.yield_strain), 1e-4f);
            const float rate  = sm_max(0.5f * (mati.plastic_flow_rate + matj.plastic_flow_rate), 0.0f);
            const float abs_e = sm_abs(strain);
            if (abs_e > eps_y && rate > 0.0f) {
                const float excess = (strain > 0.0f ? 1.0f : -1.0f) * (abs_e - eps_y);
                const float relax  = sm_min(1.0f, rate * dt);
                const float d_eps_p = excess * relax;
                L0 = sm_max(L0 * (1.0f + d_eps_p), 1e-6f);
                plastic_strain += sm_abs(d_eps_p);
                tf |= BFLAG_YIELDED;
            }
            if (limit_strain > 0.0f && strain > limit_strain) {
                tf = (tf & ~BFLAG_INTACT) | BFLAG_BROKEN;
                mark_fractured = true;
                return 0.0f;
            }
        } else if (btype == BOND_BRITTLE) {
            const float eps_f = (limit_strain > 0.0f)
                ? limit_strain : 0.5f * (mati.fracture_strain + matj.fracture_strain);
            if (eps_f > 0.0f && strain > eps_f) {
                tf = (tf & ~BFLAG_INTACT) | BFLAG_BROKEN;
                mark_fractured = true;
                return 0.0f;
            }
        } else if (btype == BOND_DUCTILE_FIBRE) {
            const float eps_f = (limit_strain > 0.0f)
                ? limit_strain : 0.5f * (mati.fracture_strain + matj.fracture_strain);
            const float eps_onset = 0.5f * eps_f;
            if (eps_f > 1e-6f && strain > eps_onset) {
                const float d_target = sm_clamp((strain - eps_onset) / sm_max(eps_f - eps_onset, 1e-6f), 0.0f, 1.0f);
                if (d_target > damage) damage = d_target;
                if (damage >= 0.999f) {
                    tf = (tf & ~BFLAG_INTACT) | BFLAG_BROKEN;
                    mark_fractured = true;
                    return 0.0f;
                }
            }
        }
    }

    const float dmg_scale = enable_deform ? sm_max(0.0f, 1.0f - damage) : 1.0f;
    const float k_eff = k_eff_base * dmg_scale;
    const float cur_strain = (dist - L0) / L0; // recompute after any plastic L0 flow

    float f_el = 0.0f;
    float f_damp = 0.0f;

    if (btype == BOND_FIBRE_J_CURVE || btype == BOND_DUCTILE_FIBRE) {
        // Tension-only nonlinear J-curve (toe region -> linear stiff collagen/PA66/Kevlar)
        if (cur_strain > 0.0f) {
            const float toe_e = sm_max(0.5f * (mati.toe_strain + matj.toe_strain), 1e-5f);
            const float r_toe = sm_clamp(0.5f * (mati.toe_stiffness_ratio + matj.toe_stiffness_ratio), 0.01f, 1.0f);
            if (cur_strain <= toe_e) {
                f_el = k_eff * L0 * (r_toe * cur_strain + 0.5f * (1.0f - r_toe) * (cur_strain * cur_strain) / toe_e);
            } else {
                f_el = k_eff * L0 * (cur_strain - 0.5f * (1.0f - r_toe) * toe_e);
            }
            f_damp = c_damp * dmg_scale * rel_v_axial;
        }
    } else if (btype == BOND_HYPERELASTIC_GEL) {
        // Large-strain Neo-Hookean / strain-stiffening elastomer (SEBS gel up to 1000% strain)
        const float safe_lam = sm_max(lambda, 0.15f);
        const float c1 = sm_max(0.5f * (mati.hyperelastic_c1 + matj.hyperelastic_c1), 0.0f);
        const float neo = (safe_lam - 1.0f / (safe_lam * safe_lam)) / 3.0f;
        const float stiffen = 1.0f + c1 * 0.02f * (safe_lam - 1.0f) * (safe_lam - 1.0f);
        f_el = k_eff * L0 * neo * stiffen;
        f_damp = c_damp * dmg_scale * rel_v_axial;
    } else if (btype == BOND_ACTIVE_MUSCLE) {
        // Hill-type active muscle fibre: slack in passive compression (0.55 <= lambda <= 1.0),
        // passive Z-disc steric stop below lambda < 0.55 (45% physiological max shortening)
        const float sigma_max = 0.5f * (mati.max_active_stress + matj.max_active_stress);
        const float f_max = (sigma_max > 0.0f) ? (sigma_max * L0 * L0) : (k_eff * 0.5f * L0);

        if (cur_strain > 0.0f) {
            // Passive parallel-elastic J-curve tension
            const float toe_e = sm_max(0.5f * (mati.toe_strain + matj.toe_strain), 1e-4f);
            const float r_toe = 0.1f;
            if (cur_strain <= toe_e) {
                f_el = k_eff * L0 * (r_toe * cur_strain + 0.5f * (1.0f - r_toe) * (cur_strain * cur_strain) / toe_e);
            } else {
                f_el = k_eff * L0 * (cur_strain - 0.5f * (1.0f - r_toe) * toe_e);
            }
            f_damp = c_damp * rel_v_axial;
        } else if (lambda < 0.55f) {
            // Gentle sarcomere Z-disc steric cushion (active force fL is already 0 for lambda <= 0.55)
            const float k_stop = sm_max(4.0f * k_eff, 50.0f);
            f_el   = k_stop * (dist - 0.55f * L0);
            f_damp = c_damp * rel_v_axial;
        }
        if (active_signal > 1e-5f) {
            // Length-tension bell curve centered at lambda = 1.0, smoothly reaching 0 at lambda = 0.55
            const float dl = (lambda - 1.0f) / 0.45f;
            const float fL = sm_max(0.0f, 1.0f - dl * dl);
            // Hill force-velocity curve (v_max = 4 * L0 / s)
            const float v_norm = rel_v_axial / sm_max(4.0f * L0, 1e-4f);
            float fV = 1.0f;
            if (v_norm < 0.0f) {
                fV = sm_max(0.0f, (1.0f + v_norm) / sm_max(1.0f - 4.0f * v_norm, 0.1f));
            } else {
                fV = sm_min(1.5f, 1.0f + 0.5f * v_norm / (0.25f + v_norm));
            }
            f_el += active_signal * f_max * fL * fV;
            // Active viscous damping (prevents ringing during rapid contraction)
            f_damp += c_damp * active_signal * rel_v_axial;
        }
    } else {
        // BOND_ISOTROPIC_ELASTIC, BOND_VISCOPLASTIC, BOND_BRITTLE: tension + compression Hookean
        f_el   = k_eff * (dist - L0);
        f_damp = c_damp * dmg_scale * rel_v_axial;
    }

    return f_el + f_damp;
}

// ---------------------------------------------------------------------------
// Phase 2: Opt-In Phase Change (Melting/Freezing/Boiling/Condensing) +
// Active Chemical/Thermochemical Reactions (Burning & Cooking)
// Pure per-particle update -> identical on CPU & CUDA!
// ---------------------------------------------------------------------------
SM_HD inline void update_phase_and_reactions_particle(
    float dt,
    uint32_t feature_flags,
    const MaterialClass& mat,
    float& temp_K,
    float& moisture,
    uint32_t& pflags,
    Float4& phase_lat,      // (phase_id_f [0=solid,1=fluid,2=gas], latent_frac [0..2], melt_prog [0..1], cure_prog [0..1])
    Float4& active_react,   // (activation, reaction_prog [0..1], fuel_rem [0..1], heat_release_W_per_kg)
    Float4& optical_brdf,   // (r, g, b, roughness)
    float&  mu_eff) {
    const float cp = sm_max(mat.specific_heat, 1.0f);

    // 1. Opt-In Phase Change (Enthalpy-Conserving Melt/Freeze/Boil/Condense)
    if (feature_flags & FEAT_PHASE_CHANGE) {
        float phase_f = phase_lat.x;
        float lat     = phase_lat.y; // [0..1] solid->liquid, [1..2] liquid->gas

        // Solid <-> Liquid (Melting & Freezing/Setting)
        if (mat.latent_fusion > 1.0f && mat.melt_temp > 1.0f) {
            if (temp_K > mat.melt_temp && lat < 1.0f) {
                const float avail_Q = cp * (temp_K - mat.melt_temp);
                const float df = sm_min(1.0f - lat, avail_Q / mat.latent_fusion);
                lat    += df;
                temp_K -= (df * mat.latent_fusion) / cp;
            } else if (temp_K < mat.melt_temp && lat > 0.0f && lat <= 1.05f) {
                const float def_Q = cp * (mat.melt_temp - temp_K);
                const float df = sm_min(lat, def_Q / mat.latent_fusion);
                lat    -= df;
                temp_K += (df * mat.latent_fusion) / cp;
            }
        }

        // Liquid <-> Gas (Boiling/Evaporation & Condensation)
        if (mat.latent_vaporization > 1.0f && mat.boil_temp > mat.melt_temp) {
            if (temp_K > mat.boil_temp && lat >= 0.999f && lat < 2.0f) {
                const float avail_Q = cp * (temp_K - mat.boil_temp);
                const float df = sm_min(2.0f - lat, avail_Q / mat.latent_vaporization);
                lat    += df;
                temp_K -= (df * mat.latent_vaporization) / cp;
            } else if (temp_K < mat.boil_temp && lat > 1.0f) {
                const float def_Q = cp * (mat.boil_temp - temp_K);
                const float df = sm_min(lat - 1.0f, def_Q / mat.latent_vaporization);
                lat    -= df;
                temp_K += (df * mat.latent_vaporization) / cp;
            }
        }

        // Update phase state & particle flags
        if (lat >= 1.5f) {
            phase_f = 2.0f;
            pflags = (pflags & ~PFLAG_FLUID_PHASE) | PFLAG_GAS_PHASE;
        } else if (lat >= 0.5f) {
            phase_f = 1.0f;
            pflags = (pflags & ~PFLAG_GAS_PHASE) | PFLAG_FLUID_PHASE;
        } else {
            phase_f = 0.0f;
            pflags = pflags & ~(PFLAG_FLUID_PHASE | PFLAG_GAS_PHASE);
        }

        phase_lat.x = phase_f;
        phase_lat.y = lat;
        phase_lat.z = sm_clamp(lat, 0.0f, 1.0f); // melt_progress [0, 1]
    }

    // 2. Opt-In Active Chemical / Thermochemical Reactions (Burning & Cooking)
    if (feature_flags & FEAT_ACTIVE_BEHAVIOUR) {
        float react_prog = active_react.y;
        float fuel_rem   = active_react.z;
        float q_rate     = 0.0f;

        // 2a. Burning / Combustion (ignition_temp < 1e8 and combustion_heat > 0)
        if (mat.combustion_heat > 0.0f && mat.ignition_temp < 1.0e8f && mat.reaction_rate > 0.0f) {
            if (temp_K >= mat.ignition_temp && fuel_rem > 1e-5f) {
                pflags |= PFLAG_BURNING;
                const float df = sm_min(fuel_rem, mat.reaction_rate * dt);
                fuel_rem -= df;
                const float dT = (df * mat.combustion_heat) / cp;
                temp_K += dT;
                q_rate  = (df * mat.combustion_heat) / sm_max(dt, 1e-7f);
                // Progressive charring: darkens optical albedo toward charcoal & raises roughness
                const float charred = 1.0f - fuel_rem;
                optical_brdf.x = mat.albedo_r * (1.0f - 0.88f * charred);
                optical_brdf.y = mat.albedo_g * (1.0f - 0.90f * charred);
                optical_brdf.z = mat.albedo_b * (1.0f - 0.90f * charred);
                optical_brdf.w = sm_clamp(mat.roughness + 0.4f * charred, 0.0f, 1.0f);
                if (fuel_rem <= 1e-5f) {
                    pflags &= ~PFLAG_BURNING;
                }
            } else {
                pflags &= ~PFLAG_BURNING;
            }
        }

        // 2b. Cooking / Thermal Denaturation (cook_temp < 1e8)
        if (mat.cook_temp < 1.0e8f && mat.reaction_rate > 0.0f && temp_K >= mat.cook_temp && react_prog < 1.0f) {
            const float dr = sm_min(1.0f - react_prog, mat.reaction_rate * dt);
            react_prog += dr;
            if (react_prog >= 0.5f) {
                pflags |= PFLAG_COOKED;
            }
            // Moisture loss at high cooking temperature
            if (temp_K > 350.0f && moisture > 0.0f) {
                moisture = sm_max(0.0f, moisture - 0.5f * dr);
            }
            // Coagulation increases viscosity and Maillard browning shifts optical albedo
            mu_eff *= (1.0f + 5.0f * react_prog);
            optical_brdf.x = sm_clamp(mat.albedo_r * (1.0f - 0.30f * react_prog), 0.05f, 1.0f);
            optical_brdf.y = sm_clamp(mat.albedo_g * (1.0f - 0.50f * react_prog), 0.04f, 1.0f);
            optical_brdf.z = sm_clamp(mat.albedo_b * (1.0f - 0.65f * react_prog), 0.03f, 1.0f);
            optical_brdf.w = sm_clamp(mat.roughness + 0.25f * react_prog, 0.0f, 1.0f);
        }

        active_react.y = react_prog;
        active_react.z = fuel_rem;
        active_react.w = q_rate;
    }
}

// ---------------------------------------------------------------------------
// Spatial grid indexing helper (shared identically between CPU & GPU)
// ---------------------------------------------------------------------------
SM_HD inline int32_t pos_to_cell(float px, float py, float pz,
                                 const Float4& domain_min, float inv_cell,
                                 const Int4& grid_res) {
    int32_t cx = static_cast<int32_t>(floorf((px - domain_min.x) * inv_cell));
    int32_t cy = static_cast<int32_t>(floorf((py - domain_min.y) * inv_cell));
    int32_t cz = static_cast<int32_t>(floorf((pz - domain_min.z) * inv_cell));
    if (cx < 0) cx = 0; else if (cx >= grid_res.x) cx = grid_res.x - 1;
    if (cy < 0) cy = 0; else if (cy >= grid_res.y) cy = grid_res.y - 1;
    if (cz < 0) cz = 0; else if (cz >= grid_res.z) cz = grid_res.z - 1;
    return (cz * grid_res.y + cy) * grid_res.x + cx;
}

// ---------------------------------------------------------------------------
// Phase 3A: Closed-Form Analytic 3x3 Symmetric Eigensolver (Cardano/Smith,
// Yu & Turk 2013 Sec. 5.1) + Quaternion & Anisotropic Pressure Tensor (He 2014)
// Zero iterative loops -> 100% deterministic across CPU/CUDA/OpenCL/Vulkan!
// ---------------------------------------------------------------------------
SM_HD inline bool sym3x3_nullvec(float m00, float m01, float m02,
                                 float m11, float m12, float m22,
                                 float out[3]) {
    // Rows of symmetric matrix M = A - lam*I
    const float r0x = m00, r0y = m01, r0z = m02;
    const float r1x = m01, r1y = m11, r1z = m12;
    const float r2x = m02, r2y = m12, r2z = m22;

    // Cross products of all 3 pairs of rows; pick largest norm
    const float c0x = r0y * r1z - r0z * r1y, c0y = r0z * r1x - r0x * r1z, c0z = r0x * r1y - r0y * r1x;
    const float c1x = r0y * r2z - r0z * r2y, c1y = r0z * r2x - r0x * r2z, c1z = r0x * r2y - r0y * r2x;
    const float c2x = r1y * r2z - r1z * r2y, c2y = r1z * r2x - r1x * r2z, c2z = r1x * r2y - r1y * r2x;

    const float n0 = c0x * c0x + c0y * c0y + c0z * c0z;
    const float n1 = c1x * c1x + c1y * c1y + c1z * c1z;
    const float n2 = c2x * c2x + c2y * c2y + c2z * c2z;

    float bx = c0x, by = c0y, bz = c0z, bn = n0;
    if (n1 > bn) { bx = c1x; by = c1y; bz = c1z; bn = n1; }
    if (n2 > bn) { bx = c2x; by = c2y; bz = c2z; bn = n2; }
    if (bn <= 1e-24f) return false;

    const float inv = 1.0f / sqrtf(bn);
    out[0] = bx * inv; out[1] = by * inv; out[2] = bz * inv;
    return true;
}

SM_HD inline void build_ortho_tangent(const float n[3], float t[3]) {
    if (sm_abs(n[0]) < 0.9f) {
        t[0] = 0.0f; t[1] = -n[2]; t[2] = n[1];
    } else {
        t[0] = n[2]; t[1] = 0.0f; t[2] = -n[0];
    }
    const float len = sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (len > 1e-12f) {
        const float inv = 1.0f / len;
        t[0] *= inv; t[1] *= inv; t[2] *= inv;
    } else {
        t[0] = 1.0f; t[1] = 0.0f; t[2] = 0.0f;
    }
}

SM_HD inline void sym3x3_eigen(float a00, float a01, float a02,
                               float a11, float a12, float a22,
                               float lam[3],
                               float e1[3], float e2[3], float e3[3]) {
    const float q = (a00 + a11 + a22) / 3.0f;
    const float d0 = a00 - q, d1 = a11 - q, d2 = a22 - q;
    const float p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0f * (a01 * a01 + a02 * a02 + a12 * a12);
    const float p  = sqrtf(sm_max(p2 / 6.0f, 0.0f));

    if (p <= 1e-7f * sm_max(sm_abs(q), 1e-6f)) {
        lam[0] = lam[1] = lam[2] = q;
        e1[0] = 1.0f; e1[1] = 0.0f; e1[2] = 0.0f;
        e2[0] = 0.0f; e2[1] = 1.0f; e2[2] = 0.0f;
        e3[0] = 0.0f; e3[1] = 0.0f; e3[2] = 1.0f;
        return;
    }

    const float inv_p = 1.0f / p;
    const float b00 = d0 * inv_p, b11 = d1 * inv_p, b22 = d2 * inv_p;
    const float b01 = a01 * inv_p, b02 = a02 * inv_p, b12 = a12 * inv_p;

    const float detB = b00 * (b11 * b22 - b12 * b12)
                     - b01 * (b01 * b22 - b12 * b02)
                     + b02 * (b01 * b12 - b11 * b02);
    const float r   = sm_clamp(0.5f * detB, -1.0f, 1.0f);
    const float phi = acosf(r) / 3.0f;

    lam[0] = q + 2.0f * p * cosf(phi);
    lam[2] = q + 2.0f * p * cosf(phi + (2.0f * SM_PI / 3.0f));
    lam[1] = 3.0f * q - lam[0] - lam[2];

    // Pick whichever extreme eigenvalue is better separated (handles both pancake & needle degeneracies!)
    if ((lam[0] - lam[1]) >= (lam[1] - lam[2])) {
        if (!sym3x3_nullvec(a00 - lam[0], a01, a02, a11 - lam[0], a12, a22 - lam[0], e1)) {
            e1[0] = 1.0f; e1[1] = 0.0f; e1[2] = 0.0f;
        }
        if (!sym3x3_nullvec(a00 - lam[2], a01, a02, a11 - lam[2], a12, a22 - lam[2], e3)) {
            build_ortho_tangent(e1, e3);
        } else {
            // Re-orthogonalize e3 against e1
            const float dot13 = e1[0] * e3[0] + e1[1] * e3[1] + e1[2] * e3[2];
            e3[0] -= dot13 * e1[0]; e3[1] -= dot13 * e1[1]; e3[2] -= dot13 * e1[2];
            const float l3 = sqrtf(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
            if (l3 > 1e-6f) { e3[0] /= l3; e3[1] /= l3; e3[2] /= l3; }
            else            { build_ortho_tangent(e1, e3); }
        }
    } else {
        if (!sym3x3_nullvec(a00 - lam[2], a01, a02, a11 - lam[2], a12, a22 - lam[2], e3)) {
            e3[0] = 0.0f; e3[1] = 0.0f; e3[2] = 1.0f;
        }
        if (!sym3x3_nullvec(a00 - lam[0], a01, a02, a11 - lam[0], a12, a22 - lam[0], e1)) {
            build_ortho_tangent(e3, e1);
        } else {
            const float dot13 = e3[0] * e1[0] + e3[1] * e1[1] + e3[2] * e1[2];
            e1[0] -= dot13 * e3[0]; e1[1] -= dot13 * e3[1]; e1[2] -= dot13 * e3[2];
            const float l1 = sqrtf(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
            if (l1 > 1e-6f) { e1[0] /= l1; e1[1] /= l1; e1[2] /= l1; }
            else            { build_ortho_tangent(e3, e1); }
        }
    }
    // Right-handed frame: e2 = e3 x e1 => (e1 x e2) . e3 = +1
    e2[0] = e3[1] * e1[2] - e3[2] * e1[1];
    e2[1] = e3[2] * e1[0] - e3[0] * e1[2];
    e2[2] = e3[0] * e1[1] - e3[1] * e1[0];
}

// Convert right-handed column basis [e1, e2, e3] to unit quaternion (qx, qy, qz, qw)
SM_HD inline Float4 mat3_to_quat(const float e1[3], const float e2[3], const float e3[3]) {
    const float m00 = e1[0], m01 = e2[0], m02 = e3[0];
    const float m10 = e1[1], m11 = e2[1], m12 = e3[1];
    const float m20 = e1[2], m21 = e2[2], m22 = e3[2];
    const float tr = m00 + m11 + m22;
    float qx, qy, qz, qw;
    if (tr > 0.0f) {
        const float s = 2.0f * sqrtf(tr + 1.0f);
        qw = 0.25f * s;
        qx = (m21 - m12) / s;
        qy = (m02 - m20) / s;
        qz = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const float s = 2.0f * sqrtf(sm_max(1.0f + m00 - m11 - m22, 1e-12f));
        qw = (m21 - m12) / s;
        qx = 0.25f * s;
        qy = (m01 + m10) / s;
        qz = (m02 + m20) / s;
    } else if (m11 > m22) {
        const float s = 2.0f * sqrtf(sm_max(1.0f + m11 - m00 - m22, 1e-12f));
        qw = (m02 - m20) / s;
        qx = (m01 + m10) / s;
        qy = 0.25f * s;
        qz = (m12 + m21) / s;
    } else {
        const float s = 2.0f * sqrtf(sm_max(1.0f + m22 - m00 - m11, 1e-12f));
        qw = (m10 - m01) / s;
        qx = (m02 + m20) / s;
        qy = (m12 + m21) / s;
        qz = 0.25f * s;
    }
    const float inv = 1.0f / sm_max(sqrtf(qx * qx + qy * qy + qz * qz + qw * qw), 1e-12f);
    // Canonical sign (qw >= 0) for consistent parity comparison
    const float sgn = (qw < 0.0f) ? -inv : inv;
    return Float4{qx * sgn, qy * sgn, qz * sgn, qw * sgn};
}

// Convert unit quaternion (qx, qy, qz, qw) to column basis [e1, e2, e3]
SM_HD inline void quat_to_mat3(const Float4& q, float e1[3], float e2[3], float e3[3]) {
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    e1[0] = 1.0f - 2.0f * (yy + zz); e1[1] = 2.0f * (xy + wz);        e1[2] = 2.0f * (xz - wy);
    e2[0] = 2.0f * (xy - wz);        e2[1] = 1.0f - 2.0f * (xx + zz); e2[2] = 2.0f * (yz + wx);
    e3[0] = 2.0f * (xz + wy);        e3[1] = 2.0f * (yz - wx);        e3[2] = 1.0f - 2.0f * (xx + yy);
}

// Integrate unit quaternion by angular velocity omega [rad/s] over dt [s] (Xu et al. 2020 ASPH)
SM_HD inline Float4 quat_integrate_omega(const Float4& q, float wx, float wy, float wz, float dt) {
    const float dq_x = 0.5f * dt * ( wx * q.w + wy * q.z - wz * q.y);
    const float dq_y = 0.5f * dt * (-wx * q.z + wy * q.w + wz * q.x);
    const float dq_z = 0.5f * dt * ( wx * q.y - wy * q.x + wz * q.w);
    const float dq_w = 0.5f * dt * (-wx * q.x - wy * q.y - wz * q.z);
    Float4 out{q.x + dq_x, q.y + dq_y, q.z + dq_z, q.w + dq_w};
    const float inv = 1.0f / sm_max(sqrtf(out.x * out.x + out.y * out.y + out.z * out.z + out.w * out.w), 1e-12f);
    const float sgn = (out.w < 0.0f) ? -inv : inv;
    out.x *= sgn; out.y *= sgn; out.z *= sgn; out.w *= sgn;
    return out;
}

// Anisotropic pressure-filtering tensor T_i (He et al. 2014, TOG 34(1)):
// Filters spurious out-of-plane repulsive pressure on thin sheets while preserving in-plane stability.
// Returns symmetric 3x3 tensor stored as T[6] = {T00, T01, T02, T11, T12, T22}.
SM_HD inline void ellipsoid_pressure_tensor(const Float4& q, const Float4& semi_axes,
                                            float rho, float rho0, float T[6]) {
    // Bulk interior particles (rho >= rho0) stay isotropic T = I; sparse thin-sheet particles blend toward C / ||C||_2
    const float alpha = sm_clamp(rho / sm_max(rho0, 1e-3f), 0.0f, 1.0f);
    const float a1 = sm_max(semi_axes.x, 1e-6f);
    const float r2 = sm_clamp((semi_axes.y / a1) * (semi_axes.y / a1), 0.0625f, 1.0f);
    const float r3 = sm_clamp((semi_axes.z / a1) * (semi_axes.z / a1), 0.0625f, 1.0f);

    const float d1 = 1.0f;
    const float d2 = alpha + (1.0f - alpha) * r2;
    const float d3 = alpha + (1.0f - alpha) * r3;

    float e1[3], e2[3], e3[3];
    quat_to_mat3(q, e1, e2, e3);

    T[0] = d1 * e1[0] * e1[0] + d2 * e2[0] * e2[0] + d3 * e3[0] * e3[0];
    T[1] = d1 * e1[0] * e1[1] + d2 * e2[0] * e2[1] + d3 * e3[0] * e3[1];
    T[2] = d1 * e1[0] * e1[2] + d2 * e2[0] * e2[2] + d3 * e3[0] * e3[2];
    T[3] = d1 * e1[1] * e1[1] + d2 * e2[1] * e2[1] + d3 * e3[1] * e3[1];
    T[4] = d1 * e1[1] * e1[2] + d2 * e2[1] * e2[2] + d3 * e3[1] * e3[2];
    T[5] = d1 * e1[2] * e1[2] + d2 * e2[2] * e2[2] + d3 * e3[2] * e3[2];
}

SM_HD inline void sym3x3_mul_vec(const float T[6], float x, float y, float z,
                                 float& ox, float& oy, float& oz) {
    ox = T[0] * x + T[1] * y + T[2] * z;
    oy = T[1] * x + T[3] * y + T[4] * z;
    oz = T[2] * x + T[4] * y + T[5] * z;
}

// ---------------------------------------------------------------------------
// Phase 3B: SLAM Surfel <-> Particle Normal-Squished Disk Contact (S3LAM / WebGPU GI)
// Evaluates smooth penalty repulsion + Coulomb stiction/sliding friction against a
// static or moving kinematic surfel disk. Zero FP32 atomics (pure gather for thread i).
// ---------------------------------------------------------------------------
SM_HD inline bool evaluate_surfel_contact(
    const Float4& pi, const Float4& vi_m, float hi,
    const MaterialClass& mati, const SurfelDesc& s, const MaterialClass& mats_s,
    float safe_dt, float& fx, float& fy, float& fz, float& out_dist2) {
    if (!(s.meta.z & SFLAG_ACTIVE)) return false;

    const float dx = pi.x - s.pos_radius.x;
    const float dy = pi.y - s.pos_radius.y;
    const float dz = pi.z - s.pos_radius.z;

    const float nx = s.normal_minor.x;
    const float ny = s.normal_minor.y;
    const float nz = s.normal_minor.z;

    const float dn = dx * nx + dy * ny + dz * nz;
    const float d_contact = 0.55f * hi;
    // Front-side contact slab: particle within [-0.5*hi, d_contact) of the surfel plane
    if (dn >= d_contact || dn < -0.55f * hi) return false;

    const float tx = dx - dn * nx;
    const float ty = dy - dn * ny;
    const float tz = dz - dn * nz;
    const float dt2 = tx * tx + ty * ty + tz * tz;
    const float r_disk = sm_max(s.pos_radius.w, s.normal_minor.w) + 0.5f * hi;
    if (dt2 > r_disk * r_disk) return false;

    out_dist2 = dn * dn + dt2;
    const float mi  = vi_m.w;
    const float pen = d_contact - dn;

    // Relative velocity against moving kinematic surfel
    const float rvx = vi_m.x - s.vel_conf.x;
    const float rvy = vi_m.y - s.vel_conf.y;
    const float rvz = vi_m.z - s.vel_conf.z;
    const float vn  = rvx * nx + rvy * ny + rvz * nz;

    const float kc = 0.5f * (mati.contact_stiffness + mats_s.contact_stiffness);
    const float cc = sm_min(0.5f * (mati.contact_damping + mats_s.contact_damping), 0.45f * mi / safe_dt);
    const float fn = sm_max(0.0f, kc * pen - cc * vn);

    if (fn > 0.0f) {
        fx += fn * nx;
        fy += fn * ny;
        fz += fn * nz;

        const float vtx = rvx - vn * nx;
        const float vty = rvy - vn * ny;
        const float vtz = rvz - vn * nz;
        const float vt  = sqrtf(vtx * vtx + vty * vty + vtz * vtz);
        if (vt > 1e-12f) {
            const float mu_s = sqrtf(sm_max(mati.friction_static * mats_s.friction_static, 0.0f));
            const float mu_d = sqrtf(sm_max(mati.friction_dynamic * mats_s.friction_dynamic, 0.0f));
            const float max_arrest = 0.25f * (mi / safe_dt) * vt;
            const float ft = (vt < 2.0e-3f) ? sm_min(mu_s * fn, max_arrest)
                                            : sm_min(mu_d * fn, max_arrest);
            const float scale = -ft / vt;
            fx += scale * vtx;
            fy += scale * vty;
            fz += scale * vtz;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Phase 3C: Multi-Resolution Foveation Sizing Field (Winchenbach & Kolb 2020)
// Smooth linear-in-volume interpolation from h_min inside r_in to h_max outside r_out.
// ---------------------------------------------------------------------------
SM_HD inline void evaluate_foveation_target(
    float px, float py, float pz, float rho0,
    const FoveationDesc* rois, uint32_t num_rois,
    float default_h_min, float default_h_max,
    float& out_h, float& out_m, uint32_t& out_level) {
    float h_best = sm_max(default_h_max, default_h_min);
    const float h_lo = sm_max(default_h_min, 1e-5f);
    const float h_hi = sm_max(default_h_max, h_lo);

    if (rois != nullptr && num_rois > 0u) {
        const float v_hi_def = (0.5f * h_hi) * (0.5f * h_hi) * (0.5f * h_hi);
        float v_best = v_hi_def;
        for (uint32_t r = 0; r < num_rois; ++r) {
            if (rois[r].r_out_h_range.w < 0.5f) continue;
            const float dx = px - rois[r].center_r_in.x;
            const float dy = py - rois[r].center_r_in.y;
            const float dz = pz - rois[r].center_r_in.z;
            const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            const float r_in  = sm_max(rois[r].center_r_in.w, 0.0f);
            const float r_out = sm_max(rois[r].r_out_h_range.x, r_in + 1e-5f);
            const float t = sm_clamp((dist - r_in) / (r_out - r_in), 0.0f, 1.0f);
            const float r_hmin = sm_max(rois[r].r_out_h_range.y, 1e-5f);
            const float r_hmax = sm_max(rois[r].r_out_h_range.z, r_hmin);
            const float v_min = (0.5f * r_hmin) * (0.5f * r_hmin) * (0.5f * r_hmin);
            const float v_max = (0.5f * r_hmax) * (0.5f * r_hmax) * (0.5f * r_hmax);
            // Linear-in-volume interpolation (Winchenbach & Kolb 2020: 100x better stability than linear-in-h)
            const float v_roi = v_min + t * (v_max - v_min);
            if (v_roi < v_best) v_best = v_roi;
        }
        h_best = 2.0f * cbrtf(sm_max(v_best, 1e-18f));
    }

    h_best = sm_clamp(h_best, h_lo, h_hi);
    const float dx_t = 0.5f * h_best;
    out_h = h_best;
    out_m = rho0 * dx_t * dx_t * dx_t;

    // Quantize level 0..3 for diagnostics (0 = finest, 3 = coarsest)
    if (h_hi > h_lo * 1.01f) {
        const float u = sm_clamp((h_best - h_lo) / (h_hi - h_lo), 0.0f, 1.0f);
        out_level = static_cast<uint32_t>(floorf(u * 3.0f + 0.5f));
    } else {
        out_level = 0u;
    }
}

} // namespace sm
