# Morphogenesis Codebase Analysis

**Date:** 2026-12-12  
**Branch:** `benchmarking` (`9fed462`)  
**Scope:** All repository files tracked or unignored by [.gitignore](../../.gitignore) (~17.3k LOC across C++, CUDA, CMake, shell/SLURM scripts, and development notes).

---

## 1. Repository Overview & Lineage

**Morphogenesis** is a GPU-accelerated particle-based multi-physics and biological development simulator written in C++17 and CUDA. It originated as a stripped-down variant of Rama Hoetzlein's *Fluids v3* / `gFluidSurface` SPH solver (removing `gvdb-voxels` and adding VTK/CSV I/O) and has been heavily extended to simulate soft living matter combining:

- **Smoothed Particle Hydrodynamics (SPH)** fluid dynamics
- **Anisotropic fibrous visco-elasticity** via dynamic inter-particle spring networks
- **Morphogen diffusion** and **epigenetic gene regulatory networks (GRNs)**
- **Mechanobiological tissue remodelling** (strain-driven bond adaptation, healing, particle insertion/removal)
- **Planned sensorimotor coupling** (nerves and muscle contraction)

### Git Branch Topology
- `master`: Minimal SPH fluid baseline cut down from `gFluidSurface`.
- `non-reciprocal`: Primary morphogenesis feature branch prior to performance rewrites (shifted away from reciprocal bond-lock mechanics).
- `benchmarking` *(active HEAD)*: Current working branch — updated for Ubuntu 26.04 / CUDA 13.1 / VTK 9.5 / C++17 / CMake 4.2, adding `Run3Simulation()`, Fluids v5-style SPH kernels, fused pressure+diffusion, and the in-progress `make_clock_wavefront_hox_demo`.
- Other historical/experimental branches: `morphogenesis`, `Linus_cuda`, `triangulated-cubic-freeze`, `bond-angle-freeze`, `parallel`, and OpenCL port branches (`morphogenesis_opencl`, `nick_morphogenesis_opencl`).

---

## 2. System Architecture & Simulation Pipeline

### Build & CUDA Execution Model
- **CMake + PTX Runtime Loading** ([CMakeLists.txt](../CMakeLists.txt#L91-L116)): Compiles [fluid_system_cuda.cu](../fluid_system_cuda.cu) to PTX (`CUDA_PTX_COMPILATION ON`, `CUDA_SEPARABLE_COMPILATION ON`, hardcoded to `CMAKE_CUDA_ARCHITECTURES 86` for RTX 3080).
- **CUDA Driver API** ([fluid_system.cpp](../fluid_system.cpp#L121-L240), [host_CUDA.cpp](../host_CUDA.cpp)): Uses low-level `cuInit`, `cuCtxCreate`, `cuModuleLoad`, `cuModuleGetGlobal`, and `cuLaunchKernel` rather than the CUDA Runtime `<<<...>>>` syntax. At runtime, `InitializeCuda()` locates `fluid_system_cuda.ptx` under `$MORPHOGENESIS_HOME/ptx/objects-<BuildType>/fluid_systemPTX/`. *(Note: a `bin2c` header-embedding command using [bin2c_wrapper.cmake](../bin2c_wrapper.cmake) is partially present in `CMakeLists.txt`, but `output_file` is commented out on line 94.)*

### Memory Layout (`FBufs`, `FParams`, `FGenome`)
All GPU metadata structs are bound to CUDA `__constant__` memory (`fparam`, `fbuf`, `ftemp`, `fgenome` in [fluid_system_cuda.cu](../fluid_system_cuda.cu#L39-L42)):

| Data Category | Buffer IDs ([fluid.h](../fluid.h#L121-L187)) | Layout | Notes |
|---|---|---|---|
| Core SPH state | `FPOS`, `FVEL`, `FVEVAL`, `FFORCE`, `FPRESS`, `FDENSITY`, `FAGE`, `FCLR`, `FGCELL`, `FGNDX` | Dual-buffered SoA (`fbuf` + `ftemp`) | Deep-copied during counting sort |
| Outgoing bonds | `FELASTIDX` | AoS per particle (`4 × 9 = 36` 32-bit words) | Overlaps `uint` & `float` fields via `Bonds` struct / pointer casts |
| Incoming bonds | `FPARTICLEIDX` | AoS (`4 × 2 = 8` `uint`s/particle) | Reciprocal `(particleIdx, bondIdx)` tracking (partially legacy) |
| Particle identity & misc | `FPARTICLE_ID`, `FMASS_RADIUS`, `FNERVEIDX`, `FCURAND_STATE`, `FCURAND_SEED` | SoA | `FMASS_RADIUS` packs two 16-bit values; `FPARTICLE_ID = UINT_MAX` marks reserve/null slots |
| Morphogens / TFs | `FCONC` | SoA `[tf * maxPoints + i]` | `NUM_TF = 16` floats (`0..7` intracellular TFs, `8..15` diffusible morphogens) |
| Epigenetic state | `FEPIGEN` | SoA `[gene * maxPoints + i]` | `NUM_GENES = 16` `uint`s (`0` = inactive, `INT_MAX` = permanently active, `1..INT_MAX-1` = countdown) |
| Spatial grid & scans | `FGRID`, `FGRIDCNT`, `FGRIDOFF`, `FAUXARRAY1/2`, `FAUXSCAN1/2` | Flat 1D grid | Prefix-sum workspace |
| Dense dispatch lists | `FGRIDCNT/OFF_ACTIVE_GENES`, `FDENSE_LISTS`, `FGRIDCNT/OFF_CHANGES`, `FDENSE_LISTS_CHANGES` | Array of GPU pointers | Dynamically quadrupled from 1024 entries when exceeded |

### Multi-Rate Simulation Loop (`Run3Simulation`)
The active simulation driver in [run3.cpp](../run3.cpp) and [fluid_system.cpp](../fluid_system.cpp#L1023-L1174) uses a two-timescale loop (fast inner physics without re-sorting; slower outer genetics, remodelling, and full spatial sort):

```mermaid
flowchart TD
    A["Init: Init_FCURAND_STATE_CUDA + Run2PhysicalSort"] --> B["setFreeze(true) + InitializeBondsCUDA"]
    B --> C["Freeze Phase (freeze_steps): zero velocity each outer step"]
    C --> D["setFreeze(false): Main Simulation Loop"]
    D --> E["Inner Physical Loop (k = 0..steps_per_InnerPhysicalLoop-1)"]
    E --> E1["ComputePressureCUDA (SPH Density + Morphogen Diffusion)"]
    E1 --> E2["ComputeForceCUDA (Elastic Bonds + SPH Pressure/Viscosity)"]
    E2 --> E3["AdvanceCUDA (Leapfrog) + SpecialParticlesCUDA (Fixed / Actuated)"]
    E3 --> E
    E3 --> F{"gene_activity == 'y'?"}
    F -- Yes --> F1["Run2GeneAction (ComputeGenesCUDA + tallyGeneAction)"]
    F -- No --> G
    F1 --> G{"remodelling == 'y'?"}
    G -- Yes --> G1["Run2Remodelling (AssembleFibres -> ComputeBondChanges -> PrefixSumChanges -> CountingSortChanges -> ComputeParticleChanges)"]
    G -- No --> H
    G1 --> H["Run2PhysicalSort (InsertParticles -> PrefixSumCells -> CountingSortFull + Dense Gene Lists)"]
    H --> I["Periodic Host Transfer & VTP / CSV Output"]
```

---

## 3. Computational & Biological Techniques Used

### 3.1 Spatial Hashing, Prefix Sum & Deep-Copy Counting Sort
- **Uniform 3D Grid** ([fluid_system.cpp](../fluid_system.cpp#L1204-L1239), [fluid_system_cuda.cu](../fluid_system_cuda.cu#L52-L268)): Maps particles to linearized 3D bins (`gridAdjCnt = 27` for 3×3×3 search). Out-of-bounds and reserve particles get `GRID_UNDEF` (`0xFFFFFFFF`).
- **3-Level Shared-Memory Prefix Sum** ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L102-L147), [host_CUDA.cpp](../host_CUDA.cpp#L305-L348)): Hierarchical Blelloch-style block scan (`SCAN_BLOCKSIZE = 512`, 1024 elements/block) with `prefixFixup`, reused across the main grid, all 16 gene lists, and all 9 remodelling change lists.
- **Bond-Preserving Counting Sort** ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L160-L268)): Copies all particle buffers from `ftemp` to spatially sorted slots in `fbuf`, and simultaneously remaps every bond's target index (`FELASTIDX[... + 0]`) and incoming link (`FPARTICLEIDX`) using the target particle's `(FGCELL, FGNDX)` and `FGRIDOFF`.
- **Neighbor-List Experiment Reverted**: Per-particle neighbor lists (`InRange[64]`) were implemented and benchmarked (`1da6fa8`), then removed (`e74e750`, `d5cb2ff`) after proving slower than direct 27-cell iteration (7.5 fps vs 27.7 fps at 5M particles on RTX 3080).

### 3.2 Dense Active-List Compaction (Warp-Coherent Sparse Dispatch)
- During `insertParticles`, every active gene (`FEPIGEN[i + gene*maxPoints] > 0`) atomically increments `FGRIDCNT_ACTIVE_GENES[gene*gridTot + bin]` ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L83-L92)).
- After prefix-summing per gene and tallying total list lengths (`tally_denselist_lengths`), `countingSortDenseLists` iterates per bin to pack active particle indices into dense per-gene arrays `FDENSE_LISTS[gene]` without extra atomics ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L301-L376)).
- The exact same bin-compaction pattern builds 2-column `(particleIdx, bondIdx)` dense lists (`FDENSE_LISTS_CHANGES[0..8]`) for the 9 mechanobiological remodelling kernels ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L378-L590)).
- **Special-purpose system genes** reuse this mechanism to partition particle subsets:
  - `0`: active (non-reserve), `1`: solid (bonded), `2`: living/telomere (runs genes & remodelling)
  - `3..10`: tissue/cell types (fat, nerves, fibrocyte, tendon, muscle, cartilage, bone, elastic ligament)
  - `11`: fixed boundary particles, `12`: externally actuated particles.

### 3.3 Multi-Physics SPH Fluid & Anisotropic Visco-Elastic Springs
- **SPH Formulation**:
  - Active `computePressure` ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L687-L800)) uses a Poly6 kernel for density summation and linear equation of state `(sum - prest_dens) * pintstiff`.
  - Active `computeForce` ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L3608-L3625)) uses the Spiky kernel gradient for pressure and Muller's Laplacian kernel for viscosity (ported from Fluids v5).
  - Earlier experiments with the **Wendland C2 quintic kernel** (Dehnen & Aly 2012, to avoid tensile pairing instability) and a custom combined pressure + surface-tension kernel remain in `contributePressure`/`contributeForce` and are analyzed symbolically in [SPH_kernels.ipynb](./SPH_kernels.ipynb) and [SPH_kernels_further_notes.ipynb](./SPH_kernels_further_notes.ipynb).
- **Elastic Bond Network** ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L3448-L3561)):
  - Each particle stores `BONDS_PER_PARTICLE = 4` outgoing bonds (loaded via `Bonds` struct). Forces are applied symmetrically (`force -= eterm` locally, `atomicAdd` to `FFORCE[j]` for the partner), yielding up to ~8 effective bonds per particle.
  - Tension-only Hookean spring with velocity damping: `spring_strain = max(0, (|d| - restlength)/restlength)`, broken when `|d| >= elastic_limit` (while `freeze == false`).
  - **Tetrahedral Bond Initialization** (`initialize_bonds` + `contribFindBonds`, [fluid_system_cuda.cu](../fluid_system_cuda.cu#L2036-L2142)): Greedily picks neighbors minimizing deviation from the ideal tetrahedral angle (`1.91 rad` ≈ 109.5°).
  - **Material Anisotropy**: Three structural materials (`0 = elastin`, `1 = collagen`, `2 = apatite`) parameterized in `FGenome::param[3][12]`. Bone assigns apatite to all 4 bonds; tendon/muscle/elastic-ligament assign collagen to principal bond `0` and elastin to bonds `1..3`.
- **Leapfrog Integration & Boundary Conditions** ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L3760-L3995)):
  - Half-step velocity (`FVEVAL`), penalty-spring/damper box walls (with optional sloped floor and corner shield around the reserve-particle store at `pboundmax`), gravity, and acceleration/velocity clamps.
  - `fixedParticles` (gene 11) restores pre-step positions/velocities; `externalActuation` (gene 12) prescribes sinusoidal Z-displacement `actuation_factor * sin(time / (actuation_period * dt))`.

### 3.4 Morphogen Diffusion & Epigenetic Gene Regulatory Networks (GRN)
- **Fused Morphogen Diffusion** ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L696-L750)): Directly embedded in the `computePressure` neighbor loop to avoid a second 27-cell traversal. Exchanges chemicals `j = NUM_TF/2 .. NUM_TF-1` with linear falloff `0.01 * (r2 - dsq) / r2` scaled by `fgenome.tf_diffusability[j]`, then multiplies by `fgenome.tf_breakdown_rate[j]`. *(A standalone `computeDiffusion` kernel exists at line 3168 but is commented out in `Run2GeneAction`.)*
- **Epigenetic Gene Execution** (`computeGeneAction` + `tallyGeneAction`, [fluid_system_cuda.cu](../fluid_system_cuda.cu#L803-L869)):
  - **Spontaneous Epigenetic Countdown**: If `0 < FEPIGEN[gene] < INT_MAX`, decrements each step; upon reaching 1, initiates countdown on `gene + 1` using `fgenome.delay[gene + 1]` (an `INT_MAX` entry acts as a barrier/insulator — intended for Hox collinearity and clock-and-wavefront patterning).
  - **Cis-Regulatory Sensitivity & Actions**: Computes `activity = sum_tf(sensitivity[gene][tf] * conc[tf])`, then executes sparse `secrete` lists (producing/degrading TFs) and thresholded `activate` lists ("long RNA" activating other genes) into `ftemp` via `atomicAdd`, which `tallyGeneAction` folds back into `fbuf`.

### 3.5 Mechanobiological Remodelling & Reserve-Particle Growth
- **Strain Integration & Shifted-`tanh` Adaptation** (`computeBondChanges`, [fluid_system_cuda.cu](../fluid_system_cuda.cu#L1162-L1428)):
  - Averages per-bond `strain_integrator` and `strain_sq_integrator` over `steps_per_InnerPhysicalLoop`, then multiplicatively scales `rest_length` and `modulus` via `a + b * tanh(c * strain - d)` using `FGenome::tanh_param[3][8]`.
  - Flags bonds into 9 change bitmasks (`0`: heal; `1–8`: lengthen/shorten/strengthen/weaken for tissue vs. muscle).
- **Structural Topology Kernels**:
  - `heal`: Uses per-particle `curand` jitter + tetrahedral angle search (`contribFindBonds`) to form new elastin bonds for broken slots ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L2145-L2203)).
  - `lengthen_tissue`: Claims a reserve particle (`addParticle` with `atomicCAS` on `FPARTICLE_ID`) and splits a stretched bond at its midpoint (`insertNewParticle`) ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L2304-L2374)).
  - `shorten_tissue`: Copies the partner particle's bonds onto the parent and banishes the partner out of bounds ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L2519-L2576)).
  - `assembleMuscleFibresOutGoing` / `InComing`: Swaps the highest-stress bond into bond slot `0` (currently commented out in `AssembleFibresCUDA`).
- **Reserve-Particle Pool** (`AddNullPoints`, [fluid_system.cpp](../fluid_system.cpp#L581-L627)): Pre-allocates surplus slots up to `mMaxPoints` parked at `PBOUNDMAX` so growth occurs on-GPU without reallocating particle buffers.

### 3.6 I/O, Visualization & HPC Tooling
- **Executables** ([CMakeLists.txt](../CMakeLists.txt#L118-L239)):
  - [make_demo2.cpp](../make_demo2.cpp): Primary test/benchmark runner — reads `SpecificationFile.txt`, either generates or loads a model, executes `Run3Simulation()`, and writes `results.csv`.
  - [make_demo.cpp](../make_demo.cpp): CPU-only generator producing `SimParams.txt`, `genome.csv`, `SpecificationFile.txt`, initial `.csv` and `.vtp` files.
  - [load_sim.cpp](../load_sim.cpp): Legacy CLI simulator using older `Run()` (marked `out of date` on line 9).
  - [check_demo.cpp](../check_demo.cpp): CPU round-trip I/O verifier (read → write CSV/VTP/SimParams/Genome/Spec).
  - [SpecfileBatchGenerator.cpp](../SpecfileBatchGenerator.cpp): Generates parameter-sweep directory trees varying `intstiff`, `visc`, `surface_tension`, `mass`, and elastin bond parameters.
  - [make_clock_wavefront_hox_demo.cpp](../make_clock_wavefront_hox_demo.cpp): Newly added CPU generator for a pre-somitic mesoderm / somite Hox demo (currently crashes at runtime).
  - [thread_demo.cpp](../thread_demo.cpp) + [thread_manager.cpp](../thread_manager.cpp): Standalone prototype for overlapping GPU kernel execution with asynchronous disk writing via `std::thread` and `condition_variable` (not wired into `FluidSystem`).
- **File Formats** ([file_IO.cpp](../file_IO.cpp)):
  - **VTK XML PolyData (`.vtp`)**: Exports active particles, bond `vtkLine` cells, bounding-box wireframe, cell-level bond properties, all `FCONC_0..15`, `FEPIGEN_0..15`, and derived `F_TISSUE_TYPE` for ParaView (currently ASCII mode).
  - **CSV / Text**: Full-state editable `particles_pos_vel_color*.csv`, `SimParams.txt`, `genome.csv`, `SpecificationFile.txt`, and `results.csv`.
- **Cluster & Automation Scripts**: SLURM batch/array scripts ([Morphogenesis_param_sweep.slurm](../slurm/Morphogenesis_param_sweep.slurm), [Morphogenesis_test1.slurm](../slurm/Morphogenesis_test1.slurm)), Environment Modulefiles ([src/modules/](../modules/morphogenesis/0.1.1)), install scripts ([src/install_scripts/](../install_scripts/install_morphogenesis.sh)), and ParaView/CSV post-processing ([src/run_scripts/](../run_scripts/collect_vtk_for_paraview.sh)).

---

## 4. Current State of Development

### Subsystem Maturity Matrix

| Subsystem | Status | Evidence & Notes |
|---|---|---|
| **Build & Platform Modernization** | **Working (modernized Aug–Oct 2026)** | Updated for Ubuntu 26.04, CUDA 13.1, VTK 9.5, C++17, CMake 4.2. `CMAKE_CUDA_ARCHITECTURES` hardcoded to `86`. PTX loader matches binary build type (`objects-Debug`/`objects-Release`) with newest-file fallback. |
| **Spatial Grid, Prefix Sum & Full Sort** | **Working & Benchmarked** | Scales up to ~8M particles on RTX 3080 (27.7 fps @ 5M, 17.1 fps @ 8M fluid/visco-elastic per commit `d5cb2ff`). Bond & `FCONC` sorting bugs fixed in `12b2859` & `4b7d45f`; dense-list resize allocation fixed. |
| **SPH Fluid + Elastic Bond Physics** | **Working (core bugs fixed)** | Pressure (`FPRESS`) and reciprocal density (`FDENSITY`), `psimscale`, per-step `FFORCE` zeroing + atomic accumulation, and `sqrt(bond_dsq)` bond initialization fixed and verified; parameter tuning for complex models remains ongoing. |
| **Morphogen Diffusion** | **Working & Verified (fused into `computePressure`)** | Race-free double-buffered writes via `ftemp(FCONC)`, `rd2`-consistent falloff using original `dsq`, `float` diffusability & breakdown rates, and `gene_activity` gating verified (exact mass conservation under decay). |
| **Epigenetics & GRN (`computeGeneAction`)** | **Working & Verified** | SoA `float` `FCONC` access, single living-cell `tallyGeneAction` pass, bounds checks, and `INT_MAX`-safe activation verified on GPU. |
| **Clock-Wavefront-Hox Demo** | **Working (end-to-end smoke tested)** | `make_clock_wavefront_hox_demo` allocates buffers properly, populates pre-somitic mesoderm (`FEPIGEN_3`) and initial somite (`FEPIGEN_4`), and runs cleanly through `make_demo2`. |
| **Mechanobiological Remodelling** | **Partially Implemented / Disabled** | `heal` is active and cartilage/strain-squared bugs are fixed; `lengthen`/`shorten`/`strengthen`/`weaken` triggers in `computeBondChanges` remain commented out (lines 1352–1384); `lengthen_muscle` has an early `return;`; `shorten_muscle`, `strengthen_*`, `weaken_*`, `assembleFasciaFibres` are empty stubs; `AssembleFibresCUDA` calls are commented out. |
| **Nerves & Muscle Contraction** | **Stubbed (Not Started)** | `computeNerveActivation` and `computeMuscleContraction` are empty kernels ([fluid_system_cuda.cu](../fluid_system_cuda.cu#L872-L880)). |
| **Async Disk I/O (`ThreadManager`)** | **Standalone Prototype** | Tested in `thread_demo`, not integrated into `FluidSystem`. |
| **Differentiable Simulation / Evolution** | **Conceptual Only** | Documented in [README.md](../../README.md#L35) and comments; no gradient or mutation code exists yet. |

---

## 5. Known Technical Debt & Recently Resolved Bugs

### Resolved on `benchmarking` (2026-12-12)
- **`make_clock_wavefront_hox_demo` crash & build** ([make_clock_wavefront_hox_demo.cpp](../make_clock_wavefront_hox_demo.cpp), [CMakeLists.txt](../CMakeLists.txt)): Added `argc` validation, `SetupSimulation(GPU_OFF, CPU_YES)` allocation, `vtk_module_autoinit` registration, and fixed uninitialized `spacing`/`pos`/`NerveIdx`.
- **PTX loader & `make_demo2` CLI** ([fluid_system.cpp](../fluid_system.cpp), [make_demo2.cpp](../make_demo2.cpp)): Fixed uninitialized `name`, missing null/`closedir` checks, stale-PTX selection across `objects-*` dirs, and `argc == 2` crash in `make_demo2`.
- **SPH pressure/density & force accumulation** ([fluid_system_cuda.cu](../fluid_system_cuda.cu), [host_CUDA.cpp](../host_CUDA.cpp)): Populated `FDENSITY` (`1/sum`), removed double pressure calculation and division by `FPRESS[i]*FPRESS[j]`, switched `fparam.sim_scale` (uninitialized `0`) to `fparam.psimscale`, atomically accumulated `FFORCE[i]`, and zeroed `FFORCE` before each `ComputeForceCUDA()` pass.
- **Fused diffusion** ([fluid_system_cuda.cu](../fluid_system_cuda.cu), [fluid.h](../fluid.h), [file_IO.cpp](../file_IO.cpp), [host_CUDA.cpp](../host_CUDA.cpp)): Fixed `dsq` overwrite and `rd2` cutoff, double-buffered `FCONC` through `ftemp`, converted `tf_diffusability`/`tf_breakdown_rate` to `float`, and passed `&mMaxPoints_` to gate diffusion on `gene_activity`.
- **GRN (`computeGeneAction` / `tallyGeneAction`)** ([fluid_system_cuda.cu](../fluid_system_cuda.cu), [host_CUDA.cpp](../host_CUDA.cpp)): Fixed `FCONC` `float`/SoA indexing, `(gene + 1) < NUM_GENES` bounds check, `INT_MAX`-safe gene activation, and launching `tallyGeneAction` once over living cells instead of 16×.
- **Host, bond & I/O fixes** ([fluid.h](../fluid.h), [fluid_system_cuda.cu](../fluid_system_cuda.cu), [host_CUDA.cpp](../host_CUDA.cpp), [file_IO.cpp](../file_IO.cpp)): Fixed cartilage gene check (`8`), `sqrtf(bond_dsq)` rest length, `Bond::strain_sq_integrator_` accumulation, `PrefixSumCellsCUDA` dense-buffer allocation size, `ZeroVelCUDA` `mMaxPoints * 3` count, `WriteExampleSpecificationFile` `motion` field, `SavePointsCSV2` file close on early return, and `ReadPointsCSV2` header bond loop count.

### Remaining Technical Debt
- **Deferred remodelling & sensorimotor kernels**: `lengthen_muscle` (early `return;`), `shorten_muscle`, `strengthen_*`, `weaken_*`, `assembleFasciaFibres`, `computeNerveActivation`, `computeMuscleContraction`, and commented-out remodelling triggers in `computeBondChanges`.
- **Legacy paths & scripts**: Hardcoded paths in modulefiles/SLURM scripts; [param_sweep.sh](../local_run_scripts/param_sweep.sh) has broken bash syntax.
- **Unused / legacy code**: `load_sim.cpp` (marked out of date), standalone `computeDiffusion` / `contributePressure` / `contributeForce` kernels, and unintegrated `ThreadManager`.
