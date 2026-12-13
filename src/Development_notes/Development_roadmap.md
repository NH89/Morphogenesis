# Morphogenesis Development Roadmap

**Status:** Approved 2026-12-13 (base commit `0d6b934`, branch `benchmarking`).
**Cross-project hub:** `~/programming/0_Top_level_project/hub/` (`PROJECT_MAP.md`, `ROADMAP.md`, `GLOSSARY_AND_CONVENTIONS.md`, `INTERFACES/soft_matter_core_contract.md`, `DECISIONS/001_soft_matter_core_split_and_portability.md`).

**Confirmed Architectural Decisions (2026-12-13):**
1. **Priority order:** Execute **Phases 0 → 1 → 2 → 3 first** to deliver a portable, verified `SoftMatterCore` for SPMP (`Dynamic_slam_opencl` and `My_Test_app_C`).
2. **Primary GPU backend in `Morphogenesis`:** Keep **CUDA** (`sm_86`) inside `Morphogenesis`, enforcing strict fp32 SoA + `std140`/`std430` UBOs + atomic-free gather forces + deterministic C++17 CPU reference (`--parity`) for 1:1 OpenCL 3.0 and Vulkan Compute porting.
3. **Top-level hub populated:** Shared units, contract, ADR, and cross-project roadmap maintained in `~/programming/0_Top_level_project/hub/`.
4. **Literature integration:** Primary articles for surfel–particle coupling & ellipsoidal particles, multi-resolution SPH, and multi-GPU load balancing will be added to `hub/LITERATURE/` while Phases 0–2 are implemented; Phase 0 reserves non-blocking SoA/grid/halo hooks for them.

---

## 1. Strategic Architecture: Split Physics from Biology

Decouple the solver into two layers with a strict data boundary and per-scene opt-in multiphysics modules:

![Morphogenesis and SPMP Two-Layer Architecture](figures/architecture_diagram.png)

> **View enlarged diagram:** [Open full-size SVG](figures/architecture_diagram.svg) | [Open high-res PNG](figures/architecture_diagram.png)

### 1.1 Portability Design Rules for `SoftMatterCore`
1. **Strict `fp32` SoA buffers — no type-punned AoS structs** (maps 1:1 to CUDA arrays, OpenCL buffers, and Vulkan `std430` SSBOs).
2. **Explicit kernel parameter structs (UBO/push-constant friendly):** Single `std140`/`std430`-aligned `SimParams` POD struct; no CUDA `__constant__` pointer-table indirection.
3. **Zero global FP32 `atomicAdd` contention in force loops:** Store symmetric bond endpoints so `computeForce` writes exclusively to thread `i`'s own force slot (mobile Mali-G78 subgroup-16 friendly).
4. **Strict SI Units** (`m, kg, s, N, Pa, Pa·s, K, J, rad`).
5. **Deterministic C++17 CPU Reference + `--parity` Harness** verifying CUDA (and future OpenCL / Vulkan) ports.

### 1.2 Modular Opt-In Multiphysics Scene Capabilities (`FeatureFlags` Bitmask)
Disabled modules allocate **zero extra GPU buffers** and dispatch **zero extra kernels**:
1. **Sources & Sinks (`FEAT_SOURCES_SINKS`):** Geometric emitters (taps, nozzles, inlets) drawing from reserve pool; sinks/drains/outflows retiring particles, cleaning incident bonds, and logging boundary flux.
2. **Phase Changes (`FEAT_PHASE_CHANGE`):** Enthalpy-driven melting, freezing/setting/curing, boiling/evaporation, and condensation (covers everyday SPMP scenes + Thesis Ch. 7 PCL $60\,^\circ\mathrm{C}$ thermoplastic welding).
3. **Active Particle Behaviours (`FEAT_ACTIVE_BEHAVIOUR`):** Active contractile actuation (Hill-type muscle, DEMED/R-DEA) and chemical/thermochemical reactions (burning/combustion with exothermic heat & charring; cooking/denaturation with setting, moisture loss & optical browning).
4. **Hidden-State Diffusion (`FEAT_STATE_DIFFUSION`):** Multi-channel SPH scalar diffusion (temperature $T$, moisture/damp $w$, oil/solvent/chemical concentrations) with material-pair diffusivity and compartment permeability barriers — **reused directly by `MorphogenesisCore`** for morphogen diffusion.

---

## 2. Pending Literature Integration (Reserved Phase 0 Hooks)

| Pending Feature | Phase 0 Reserved Hooks | Target Phase |
|---|---|---|
| **A. Surfel–Particle Coupling & Ellipsoidal Particles** | Optional SoA slots (`orientation_quat`, `semi_axes`, `surfel_binding`) gated by `FEAT_ELLIPSOIDAL` / `FEAT_SURFEL_COUPLING` | **Phase 3** + **Phase 4** |
| **B. Multi-Resolution Smoothed Particles** | Per-particle `mass[]`, `h[]`, `resolution_level[]`; symmetric kernel signature `W(r, h_i, h_j)` | **Phase 3** |
| **C. Multi-GPU Models & Dynamic Load Balancing** | Partition-agnostic global particle IDs, explicit local-vs-halo buffer separation | **Phase 8** |

---

## 3. Phased Development Roadmap (Phases 0–8)

```mermaid
flowchart TD
    P0["P0: SoftMatterCore Split, SI Units, FeatureFlags & CPU Parity"]
    P1["P1: SPH Fluids, Friction, Non-Adhesion, Sources/Sinks & Diffusion"]
    P2["P2: Anisotropic Fibrous Solids, Permanent Deform, Phase Change & Active Reactions"]
    P3["P3: Multi-Res SPH, Ellipsoids/Surfel Coupling (Lit.) & SPMP Handoff"]
    P4["P4: Thesis Biomechanics Benchmarks (Joints, Tendons, Skin, Muscle)"]
    P5["P5: Signed GRN, 3-State Epigenetics & Hox Patterning Demos"]
    P6["P6: 6 Mechanical Remodelling Laws & Sensorimotor Loop"]
    P7["P7: Mutation of Mutability, Starter Bauplan & CADEM Export"]
    P8["P8: Multi-GPU Partitioning & Dynamic Load Balancing (Lit.)"]

    P0 --> P1
    P1 --> P2
    P2 --> P3
    P2 --> P4
    P3 -. "Thin structures / multi-res" .-> P4
    P3 --> P8
    P0 --> P5
    P4 --> P6
    P5 --> P6
    P6 --> P7
```

- **Phase 0:** `src/soft_matter/` library (`SoftMatterCore`), SI units, `MaterialClass` palette, `FeatureFlags`, typed fp32 SoA + bond buffers, non-blocking hooks for P3/P8, adaptive CFL estimator, deterministic CPU reference, CUDA backend, CTest CPU-vs-GPU parity suite.
- **Phase 1:** Wendland C2/C4 SPH, Tait EOS, variable mass/density/viscosity, Herschel-Bulkley/Cross shear-thinning, Akinci surface tension & wetting, adhesion/non-adhesion matrix, Coulomb stiction/sliding friction, opt-in `FEAT_SOURCES_SINKS` and `FEAT_STATE_DIFFUSION`.
- **Phase 2:** Flexible-valence anisotropic J-curve fibres, 1000%-strain SEBS hyper-elastic matrix, graduated interfaces, visco-plastic flow (von Mises / Drucker-Prager), brittle cracking (`FRACTURED_SURFACE`), ductile tearing (damage $D$), kinematic cutting tool, opt-in `FEAT_PHASE_CHANGE` (melt/freeze/set/boil/condense) and `FEAT_ACTIVE_BEHAVIOUR` (muscle actuation, burning, cooking).
- **Phase 3:** Literature-driven multi-resolution split/merge + foveation, oriented ellipsoidal particles & bidirectional surfel–particle coupling, SPMP energy/tactile observation hooks, batched rollouts, golden `--parity` handoff to `Dynamic_slam_opencl` & `My_Test_app_C`.
- **Phase 4:** Calibrated Hill-type muscle + virtual SA/FA/GTO/spindle somatosensors; 5 quantitative PhD thesis benchmarks (PIP/MCP synovial joint, flexor sheath & 6 extensor-hood rules, graded dermal pad & nail, SEBS solid lubrication, preflex grasp).
- **Phase 5:** Signed float cis-regulatory GRN (32–64+ genes), double-buffered 3-state epigenetic cell lines, compartment-confined morphogen diffusion (reusing `FEAT_STATE_DIFFUSION`), mitosis/sorting/migration, French-flag + Clock-Wavefront-Hox + limb-bud demos.
- **Phase 6:** Dual-timescale stress/strain integrators, all 6 biological remodelling laws (lengthen/shorten/strengthen/weaken/cavitation/chondrification-ossification), fibre self-alignment, developmental sensorimotor loop.
- **Phase 7:** Mutation of mutability outer loop, hand-authored articulated finger/limb starter *bauplan*, async VTP export, CADEM/CNC fibre-layup export.
- **Phase 8:** Literature-driven multi-GPU spatial partitioning, halo + cross-GPU bond exchange, dynamic load balancing, deterministic single-vs-multi-GPU parity.
