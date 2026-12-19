---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# UMA Release Changelog

This page documents the release history of UMA models, including new features, improvements, and bug fixes.

---

## Library compatibility — UMA 1.0 deprecation

UMA 1.0 checkpoints are no longer supported (their MoE `include_self` behavior diverges from later releases); loading one raises a `RuntimeError`. To use a 1.0 checkpoint, `pip install 'fairchem-core<=2.21.0'`.

Loading now requires a `model_id` to be defined. UMA 1.1 (which ships without one) is auto-tagged `model_id = "UMA-1.1"` in memory; UMA 1.2+ already carry `model_id`; a checkpoint with neither `model_id` nor `backbone.model_version` is rejected. When training, set `model_id` on the model config (e.g. `model_id: UMA-1.2.1`).

---

## UMA Nitro: kernels for each GPU — December 2026

- **UMA Nitro** now runs kernels written and verified for each supported GPU, NVIDIA GB300, H200 and A100, for `uma-s-1p2p1`, `uma-s-1p2p1-ft-d4rev`, `uma-s-1p2p1-ft-r2scan` and `esen-sm-conserving-all-omol`. At 1,000 atoms, an MD step takes 6.5 ms on GB300, 8.0 ms on H200 and 25.9 ms on A100 in `md`, and 9.7, 14.5 and 53.5 ms in `md_high_precision`.
- **A100** runs Nitro at both precisions, including A100 SXM4 boards that report themselves by board number (`PG509-200`, `PG509-210`).
- **H100** (SXM and NVL, 132 SMs) runs the H200 kernels, which pass the regression suite on an H100 SXM at both precisions; H100 PCIe has no Nitro kernels.
- **GB200** (152 SMs) runs the GB300 kernels, which pass the regression suite on a GB200 at both precisions.
- **eSEN-sm** (`esen-sm-conserving-all-omol`) runs on UMA Nitro in `md` and `md_high_precision` on GB300, GB200, H200, H100 and A100. Its backbone is a merged UMA-S's with 64 radial Gaussians, no dataset embedding and no charge-balanced channels. On each of these GPUs both modes pass the regression suite against an eSEN-sm baseline (tasks mapped to omol). On a GB300, a 1,029-atom water cluster takes 4.8 ms a step in `md` and 9.7 ms in `md_high_precision`. An isolated atom takes its reference energy, as in the other modes, and `activation_checkpointing=True` runs Nitro's chunked-edge program for it too.
- **Your own fine-tunes of `uma-s-1p2p1`** run on UMA Nitro. Generate the checkpoint, verify it with the regression suite, then add its MD5 to the Nitro list. See [Run your own fine-tune with UMA Nitro](common_tasks/nitro_fine_tunes.md).
- **`inference_settings` is now required** for `get_predict_unit`, `load_predict_unit`, `MLIPPredictUnit` and `FAIRChemCalculator.from_model_checkpoint`: there is no default mode. Choose `md` (fixed-system MD with UMA Nitro, TF32), `md_high_precision` (UMA Nitro at FP32-level accuracy), `single_point` (FP32 for individual structures, mixed batches, or very large systems), `single_point_fp64` (FP64 for numerical checks) or `md_multigpu` (fixed-system MD with TF32 over multiple GPUs). Without one, the error lists the modes. See [Choosing inference_settings](common_tasks/ase_calculator.md#choosing-inference-settings).
- **No mode falls back to another.** A request the selected mode cannot serve (UMA Nitro on another GPU or checkpoint, a batch or a change in composition, task, charge or spin for an MD mode, a Nitro that cannot start or fails on its first call) raises with the actual error first, then the list of modes. When Nitro cannot start (a missing package, an old NVIDIA driver, no C compiler), the error includes a suggested fix.
- **Legacy names still work** and warn once with the mode they select: `nitro` and `nitro-tf32` select `md`, `nitro-fp32` and `high-precision` select `md_high_precision`, `batch` selects `single_point`, and `multigpu` selects `md_multigpu`. `default` and `turbo` are removed. `high-precision` used to run the merged, compiled FP32 model without Nitro; pass `inference_settings_high_precision()` for those settings. See [Legacy inference settings](common_tasks/ase_calculator.md#legacy-inference-settings).
- **GPUs without Nitro kernels** raise for `md` and `md_high_precision`: H100 PCIe, GH200, B200, B300, A30, A800, MIG slices of any GPU, and GPUs of compute capability 8.6, 8.9 and 12.x (such as A10, L4, L40S and RTX cards). Use `md_multigpu` (TF32) or `single_point` (FP32) there, and for checkpoints Nitro does not serve (`uma-s-1p1`, `uma-m-1p1`, `uma-s-1p2` and the other eSEN checkpoints). More GPUs will be added as Nitro is verified on them.
- The batch server's `ModelSpec` and the torch-sim interface use `single_point`.
- **TF32 modes (`md_multigpu` and custom settings with `tf32=True`) build the edge rotations at full FP32 precision.** Whether cuBLAS runs the small GEMMs that build the l=2 Wigner blocks and reorder the rotations on TF32 tensor cores depends on the GPU: H100 and H200 did, GB300 did not. TF32 rounding made the rotations, and the forces, jump as atoms moved, so finite-difference vibrational frequencies on H100 and H200 failed the regression suite (median error 4.7 cm⁻¹ against a 3.5 cm⁻¹ limit). They now run in FP32 on every GPU (1.1 cm⁻¹ on H200, 1.2 cm⁻¹ on GB300), with no measurable runtime cost.

---

## UMA-S-1.2.1-FT-D4rev and UMA-S-1.2.1-FT-r2SCAN — October 2026

:::{admonition} New models
:class: tip

**Two fine-tunes of UMA-S-1.2.1 at higher levels of theory, both served by UMA Nitro.**
:::

- `uma-s-1p2p1-ft-d4rev`: `omol` task at the ωB97M-D4rev level of theory, fine-tuned on approximately 4 million OMol25 structures recomputed with ωB97M-D4rev labels.
- `uma-s-1p2p1-ft-r2scan`: `omat` task at the r²SCAN level of theory, trained on [MAD-1.6](https://arxiv.org/abs/2603.02089).

See [the UMA models page](uma.md#uma-s-121-fine-tunes-d4rev-and-rscan) for usage, limitations and acknowledgements.

---

## UMA Nitro and D3 dispersion — October 2026

- **UMA Nitro** is the default inference mode and is much faster than turbo for single-GPU MD and relaxations. It runs `uma-s-1p2p1`, `uma-s-1p2p1-ft-d4rev` and `uma-s-1p2p1-ft-r2scan` on Ampere, Hopper and Blackwell GPUs. Special thanks to Emanuele Arcelli and Max Zhdanov (for their [FlashUMA work](https://github.com/ArcelliEmanuele/flash-uma)), Carole-Jean Wu, Christian Puhrsch, Zachary DeVito, Aditya Venkataraman, Michael Lazos, and Animesh Jain, all of whom contributed to and helped improve UMA Nitro.
  On a single NVIDIA H200, it reaches **~6 ns/day for 1,000 atoms** in ASE MD
  and raw inference throughput equivalent to **~33 ns/day for 150 atoms**,
  with support for systems up to **15,000 atoms**.
- **`DFTD3Calculator`** adds GPU DFT-D3(BJ) energies, forces and analytic stresses to any ASE calculator, with `pbe` and `r2scan` presets. See [Adding a DFT-D3(BJ) dispersion correction](common_tasks/ase_calculator.md#adding-a-dft-d3bj-dispersion-correction).

---

## Library change — the default inference mode is nitro, and turbo is no longer available

- `inference_settings="default"`, the default for `get_predict_unit`, `load_predict_unit` and `FAIRChemCalculator.from_model_checkpoint`, is now the `nitro` preset, which we recommend for MD and other standard workflows. It runs UMA Nitro for `uma-s-1p2p1` (and the fine-tunes of it on Nitro's checkpoint allowlist) on Ampere, Hopper and Blackwell GPUs, and `multigpu` otherwise, warning once that results are reduced precision.
- The previous default (full FP32 with `merge_mole + compile`) is now `inference_settings="high-precision"`.
- **Breaking:** `turbo` is no longer available; please use `nitro` (the default). Its former settings are `inference_settings="multigpu"`, which multi-worker inference (`workers > 1`) uses.
- The batch server's `ModelSpec` and the torch-sim interface default to `"batch"`.
- Fallback warnings name the settings that replace the requested ones.
- On Linux x86_64 and aarch64, `nvidia-cutlass-dsl` and `cuda-python` are now installed with `fairchem-core`.

---

## UMA 1.2

:::{admonition} Latest Release
:class: tip

**~50% faster, ~40% more accurate on Open Molecules test set, and expanded data coverage!**
:::

### Model Highlights

::::{grid} 2

:::{grid-item-card} 🔋 Better Charge Handling
Leading to improvements across molecular systems:
- **~50%** relative improvement on biomolecules vs UMA-S-1.1
- **~30%** relative improvement on electrolytes vs UMA-S-1.1
:::

:::{grid-item-card} 📊 Expanded Data Coverage
Now **~520M total DFT calculations** including:
- OC22 (oxide catalysts)
- OC25 (electrolyte/inorganic interfaces)
- Expanded OMol25 data including polymers (OPoly26)
:::

:::{grid-item-card} ⚡ Faster Inference
**~50% speedup** for UMA-S with turbo mode compared to previous releases
:::

:::{grid-item-card} 🔧 Bug Fixes & Stability
- Numerical and stability improvements for Hessians and phonons
- More accurate diatomics and ionization potentials
:::

::::

### Available Tasks (7 total)

| Task | Dataset | Domain | Status |
|------|---------|--------|--------|
| **oc20** | [OC20](https://arxiv.org/abs/2010.09990) | Heterogeneous Catalysis | No update |
| **omat** | [OMat24](https://arxiv.org/abs/2410.12771) | Inorganic Materials | 📊 **Updated** — dimer data |
| **omol** | [OMol-1.0](https://arxiv.org/abs/2505.08762) | Organic Molecules | 📊 **Updated** — polymers (OPoly26), ionization potentials, small molecule clusters, dimers |
| **odac** | [ODAC23](https://arxiv.org/abs/2311.00341) | MOFs for Direct Air Capture | No update |
| **omc** | [OMC25](https://arxiv.org/abs/2508.02651) | Molecular Crystals | No update |
| **oc25** | [OC25](https://arxiv.org/abs/2509.17862) | Electrolyte/Inorganic Interfaces | 🆕 **Added to UMA** |
| **oc22** | [OC22](https://arxiv.org/abs/2206.08917) | Oxide Catalysts | 🆕 **Added to UMA** |

### Large-Scale Inference & Molecular Dynamics

:::{note}
UMA is built to easily scale up to multi-node, multi-GPU parallel inference with [Ray](https://www.ray.io/) under the hood.
:::

::::{grid} 2

:::{grid-item-card} 🚀 Large-Scale MD Simulations
Run MD with ASE and LAMMPS on large-scale systems with ns/day speeds:
- Battle tested up to **hundreds of GPUs**
- Systems up to **1M atoms**
- UMA handles all parallelism—no need to manually configure LAMMPS, Kokkos, MPI, CUDA, etc.
:::

:::{grid-item-card} 📦 Batched Simulations
Client–server Ray framework enables batched simulations:
- Structural relaxations
- Molecular dynamics
- **Up to 4x speedup** over serial calculations for batches of small systems on a single H100 GPU
:::

::::

---

## UMA 1.1

:::{admonition} Bug Fix Release
:class: warning

Fixed bug with size extensivity.
:::

### Available Tasks (5 total)

| Task | Dataset | Domain | Status |
|------|---------|--------|--------|
| **oc20** | [OC20](https://arxiv.org/abs/2010.09990) | Heterogeneous Catalysis | No update |
| **omat** | [OMat24](https://arxiv.org/abs/2410.12771) | Inorganic Materials | No update |
| **omol** | [OMol25](https://arxiv.org/abs/2505.08762) | Organic Molecules | No update |
| **odac** | [ODAC23](https://arxiv.org/abs/2311.00341) | MOFs for Direct Air Capture | No update |
| **omc** | [OMC25](https://arxiv.org/abs/2508.02651) | Molecular Crystals | No update |

---

## UMA 1.0

:::{admonition} Initial Release — May 2025
:class: note

The first public release of UMA, introducing a unified model for atoms across multiple domains.
:::

### Available Tasks (5 total)

| Task | Dataset | Domain | Status |
|------|---------|--------|--------|
| **oc20** | [OC20](https://arxiv.org/abs/2010.09990) | Heterogeneous Catalysis | 🆕 **New** |
| **omat** | [OMat24](https://arxiv.org/abs/2410.12771) | Inorganic Materials | 🆕 **New** |
| **omol** | [OMol25](https://arxiv.org/abs/2505.08762) | Organic Molecules | 🆕 **New** |
| **odac** | [ODAC23](https://arxiv.org/abs/2311.00341) | MOFs for Direct Air Capture | 🆕 **New** |
| **omc** | [OMC25](https://arxiv.org/abs/2508.02651) | Molecular Crystals | 🆕 **New** |

### Key Features

- **Mixture-of-Linear-Experts (MoLE)** architecture for high parameter count with fast inference
- **Equivariant GNN** preserving energy conservation
- **Multi-domain training** on 500M+ DFT calculations
- **ASE Calculator integration** for seamless workflow adoption
