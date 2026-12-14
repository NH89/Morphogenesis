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

} // namespace sm
