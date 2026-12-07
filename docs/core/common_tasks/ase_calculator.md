---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Inference using ASE and Predictor Interface

Inference is done using [MLIPPredictUnit](https://github.com/facebookresearch/fairchem/blob/main/src/fairchem/core/units/mlip_unit/mlip_unit.py#L867). The [FairchemCalculator](https://github.com/facebookresearch/fairchem/blob/main/src/fairchem/core/calculate/ase_calculator.py#L3) (an ASE calculator) is simply a convenience wrapper around the MLIPPredictUnit.

:::{tip}
For simple cases such as demos or education, the ASE calculator is very easy to
use. See [Molecular Dynamics with ASE](molecular_dynamics.md) for direct ASE and
Hydra-configured NVT/NPT examples. For batched inference, use the predictor
directly for better performance.
:::

```{code-cell} python3
from __future__ import annotations

from fairchem.core import FAIRChemCalculator, pretrained_mlip

predictor = pretrained_mlip.get_predict_unit("uma-s-1p2p1", device="cuda")
calc = FAIRChemCalculator(predictor, task_name="oc20")
```

## Adding a DFT-D3(BJ) dispersion correction

```{code-cell} python3
:tags: [skip-execution]

from fairchem.core import DFTD3Calculator, FAIRChemCalculator, pretrained_mlip

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="multigpu"
)
base_calc = FAIRChemCalculator(predictor, task_name="omat")

# Use "pbe" for PBE-trained models such as UMA's OMat head, or "r2scan"
# for models fine-tuned on r2SCAN data such as uma-s-1p2p1-ft-r2scan.
calc = DFTD3Calculator(base_calc, functional="pbe", device="cuda")
atoms.calc = calc
```

The wrapper adds the D3 energy, forces, and analytic stress to the base
calculator, computed on the GPU with the `nvalchemiops` DFT-D3 kernels, so it
adds little cost to UMA Nitro MD. Do not add D3 to models whose training labels
already include dispersion, such as the `omol` task (ωB97M-V) or
`uma-s-1p2p1-ft-d4rev`. The `pbe` and `r2scan` presets both use Becke-Johnson damping, a 15 Å
cutoff, and C5 smoothing over the outer 20% of the cutoff.
Pass `param_file` and `auto_download=False` to use a
local D3 parameter table without network access.

| `functional` | `a1` | `a2` (Bohr) | `s6` | `s8` |
| --- | ---: | ---: | ---: | ---: |
| `pbe` | 0.4289 | 4.4407 | 1.0 | 0.7875 |
| `r2scan` | 0.49484001 | 5.73083694 | 1.0 | 0.78981345 |

Both presets use `k1=16.0` and `k3=-4.0`.

The PBE-D3(BJ) parameters are from:

> S. Grimme, S. Ehrlich, and L. Goerigk, “Effect of the damping function in
> dispersion corrected density functional theory,” *J. Comput. Chem.* **32**,
> 1456–1465 (2011). [doi:10.1002/jcc.21759](https://doi.org/10.1002/jcc.21759)

The r2SCAN-D3(BJ) parameters were reported and benchmarked alongside D4 in:

> S. Ehlert, U. Huniar, J. Ning, J. W. Furness, J. Sun, A. D. Kaplan,
> J. P. Perdew, and J. G. Brandenburg, “r²SCAN-D4: Dispersion corrected
> meta-generalized gradient approximation for general chemical applications,”
> *J. Chem. Phys.* **154**, 061101 (2021).
> [doi:10.1063/5.0041008](https://doi.org/10.1063/5.0041008)

````{admonition} Need to install fairchem-core or get UMA access or getting permissions/401 errors?
:class: dropdown


1. Install the necessary packages using pip, uv etc
```{code-cell} ipython3
:tags: [skip-execution]

! pip install fairchem-core fairchem-data-oc fairchem-applications-cattsunami
```

2. Get access to any necessary huggingface gated models
    * Get and login to your Huggingface account
    * Request access to https://huggingface.co/facebook/UMA
    * Create a Huggingface token at https://huggingface.co/settings/tokens/ with the permission "Permissions: Read access to contents of all public gated repos you can access"
    * Add the token as an environment variable using `huggingface-cli login` or by setting the HF_TOKEN environment variable.

```{code-cell} ipython3
:tags: [skip-execution]

# Login using the huggingface-cli utility
! huggingface-cli login

# alternatively,
import os
os.environ['HF_TOKEN'] = 'MY_TOKEN'
```

````

## Default mode (nitro)

The default mode is `nitro`, and we recommend it for MD and other standard single-system workflows such as relaxations. For `uma-s-1p2p1`, `uma-s-1p2p1-ft-d4rev` and `uma-s-1p2p1-ft-r2scan` on an Ampere, Hopper or Blackwell GPU (compute capability 8.x-12.x), it runs UMA Nitro, a standalone model with fused Triton and CuTe kernels for single-system energy, force, and stress evaluation. Nitro is much faster than turbo (now `multigpu`) for single-GPU MD and relaxations. Anything Nitro cannot serve (another checkpoint, the CPU, an older GPU, multi-worker inference with `workers > 1`, a batch, a change in composition, task, charge, or spin, Hessians) falls back to different inference settings. Every fallback prints a warning naming the settings now in use.

```{code-cell} python3
:tags: [skip-execution]

predictor = pretrained_mlip.get_predict_unit("uma-s-1p2p1", device="cuda")
print(predictor.inference_settings.nitro)  # True when Nitro runs
```

Nitro also runs your own fine-tunes of `uma-s-1p2p1`. To run one, list its MD5 in `~/.fairchem/nitro_compatible_checkpoints.txt` (`$FAIRCHEM_CONFIG_DIR` replaces `~/.fairchem` if set). The file holds `md5sum` output:

```bash
mkdir -p ~/.fairchem
md5sum /runs/my_ft/inference_ckpt.pt >> ~/.fairchem/nitro_compatible_checkpoints.txt
```

Nitro compares every checkpoint's config with the architecture of `uma-s-1p2p1`. An unlisted fine-tune falls back to `multigpu`, and the warning prints the command above. A listed checkpoint whose config Nitro cannot compute fails to load with a `ValueError` that names the keys that differ. The check cannot see the weights themselves. So after listing a fine-tune, validate Nitro on it with the regression suite. Run this command from the root of a fairchem clone in which `fairchem-core` is installed in editable mode, as in [Install and log in](./regression_suite.md#install-and-log-in).

```bash
python -m regression_suite finetune /runs/my_ft/inference_ckpt.pt
```

The command builds an FP64 baseline on your checkpoint's head and then grades Nitro against it. A pass means Nitro matches FP64 within the calibrated TF32 tier on your own checkpoint. It measures numerical fidelity, not accuracy versus DFT. See [Check a fine-tune with one command](./regression_suite.md#check-a-fine-tune-with-one-command) for its options.

When you create the fine-tuning config, pass `--base-model uma-s-1p2p1` to `create_uma_finetune_dataset.py`, since its default is `uma-s-1p1`, and keep `max_neighbors: 300`. Nitro does not run fine-tunes of other base models or with another `max_neighbors`.

On Hopper and Blackwell GPUs, Nitro computes with TF32 matrix multiplies (multigpu does so on every GPU), so the predictor warns once that higher-order derivatives such as phonons are less accurate. Use `inference_settings="high-precision"` for standard FP32 precision.

Nitro sizes its graph buffers to the number of edges measured on the first evaluation times an edge margin, 1.3 by default (`UMA_NITRO_EDGE_MARGIN`). The margin leaves room for the graph to grow as atoms move; if it overflows, Nitro measures the graph again and retries, which is slow. A smaller margin is faster per step but overflows more often.

:::{admonition} Acknowledgement
:class: tip
Special thanks to Emanuele Arcelli and Max Zhdanov (for their [FlashUMA work](https://github.com/ArcelliEmanuele/flash-uma)), Carole-Jean Wu, Christian Puhrsch, Zachary DeVito, Aditya Venkataraman, Michael Lazos, and Animesh Jain, all of whom contributed to and helped improve UMA Nitro.
:::

:::{note}
The `turbo` mode is no longer available. Please use `nitro` (the default) instead; for multi-worker inference, use `multigpu`, which has turbo's former settings.
:::

## High-precision mode

High-precision mode uses the `merge_mole + compile` fast path with TF32 disabled. This fast path requires fixed composition, task, charge, and spin across repeated evaluations. If a later evaluation changes any of these, the calculator prints a warning and permanently falls back to the unmerged, uncompiled model. Batching is supported; a mixed batch across any of the same parameters triggers the same fallback.

```{code-cell} python3
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2", device="cuda", inference_settings="high-precision"
)
```

## Batch mode

Use batch mode for heterogeneous batches whose systems differ in composition, task, charge, or spin. It currently keeps MOLE unmerged and leaves compilation disabled. The named mode provides a stable entry point for future batch-specific optimizations, such as compilation without MOLE merging.

```{code-cell} python3
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="batch"
)
```

## Multigpu mode

Like Nitro, multigpu mode (formerly `turbo`) is a reduced-precision mode: merged MOLE weights and `torch.compile`, with TF32 matrix multiplies for speed. Use it with `workers > 1`: Nitro runs on a single GPU, so multi-worker inference uses these settings. It falls back to the slower path if composition, task, charge, or spin changes.

```{code-cell} python3
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="multigpu"
)
```

## Custom modes for advanced users

The advanced user might quickly see that **default**, **high-precision**, **batch**, and **multigpu** modes are special cases of our [inference settings api](https://github.com/facebookresearch/fairchem/blob/main/src/fairchem/core/units/mlip_unit/api/inference.py#L47). You can customize it for your application if you understand what you are doing. The following table provides more information.

| Setting Flag  | Description |
| ----- | ----- |
| tf32 | enables torch [tf32](https://docs.pytorch.org/docs/stable/notes/cuda.html) format for matrix multiplication. This will speed up inference at a slight trade-off for precision. In our tests, it makes minimal difference to most applications. It is able to preserve equivariance, energy conservation for long rollouts. However, if you are computing higher order derivatives such as Hessians or other calculations that requires strict numerical precision, we recommend turning this off |
| activation_checkpointing | this uses a custom chunked activation checkpointing algorithm and allows significant savings in memory for a small inference speed penalty. If you are predicting on systems >1000 atoms, we recommend keeping this on. However, if you want the absolute fastest inference possible for small systems, you can turn this off |
| merge_mole | This is useful in long rollout applications where the system composition stays constant. By pre-merge the MoLE weights, we can save both memory and compute. |
| compile | This uses torch.compile to significantly speed up computation. Due to the way pytorch traces the internal graph, it requires a long compile time during the first iteration and can even recompile anytime it detected a significant change in input dimensions. It is not recommended if you are computing frequently on very different atomic systems. |
| external_graph_gen | Only use this if you want to use an external graph generator. This should be rarely used except for development |
| internal_graph_gen_version | currently we support v2[default], an internal implementation that is better suited for parallelism and v3 the neighborlist from Nvidia Alchemi library which is faster for single gpu operations. |
| edge_chunk_size | Experimental. Used for padding edge sizes. This helps reduce re-compilations from torch compile, default to None |
| use_quaternion_wigner | enable quaternion-based Wigner D matrix computation. If false we fall back to euler-angle based rotations. default True. |
| base_precision_dtype | governs the main precision type of the computation, default to FP32, FP64 is also supported |
| execution_mode | This allows manually toggling custom backends to maximize speed ups. default to "None", when set to "None", the predictor will automatically determine the best backend. For example, "umas-fast-gpu" will introduce 30-40% speedup for uma-s line of models. |

For example, for an MD simulation use-case for a system of ~500 atoms, we can choose to use a custom mode like the following:

```{code-cell} python3
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

settings = InferenceSettings(
    tf32=True,
    activation_checkpointing=False,
    merge_mole=True,
    compile=True,
    external_graph_gen=False,
    internal_graph_gen_version=2,
)

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings=settings
)
```

## Enabling gradient stress or Hessian prediction

Some tasks, for example omol, odac, or oc20/25, were not trained using stress labels. Similarly, no tasks were supervised to predict Hessians. However, predictions of untrained derivatives of energy, such as stress and Hessians, can be enabled by using the following inference settings flags,

| Setting Flag  | Description |
| ----- | ----- |
| predict_untrained_forces | A set of task/dataset names (e.g., `{"omol", "oc20"}`) for which forces will be computed via autograd even though the checkpoint was not trained with a forces head for those tasks. |
| predict_untrained_stress | A set of task/dataset names for which stress tensors will be computed via autograd even though the checkpoint was not trained with a stress head for those tasks. The default empty set disables this. |
| predict_untrained_hessian | A set of task/dataset names for which the Hessian matrix will be computed via autograd. |

For example, to enable stress and Hessian predictions with `omol` level of theory, the following settings can be used,

```{code-cell} python3
settings = InferenceSettings(
    predict_untrained_stress={'omol'},
    predict_untrained_hessian={'omol'}
)

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings=settings
)
```

## Multi-GPU Inference

UMA supports Graph Parallel inference natively. The graph is chunked into each rank and both the forward and backwards communication is handled by the built-in graph parallel algorithm with torch distributed. Because Multi-GPU inference requires special setup of communication protocols within a node and across nodes, we leverage [ray](https://www.ray.io/) to launch Ray Actors for each GPU-rank under the hood. This allows us to seamlessly scale to any infrastructure that can run Ray.

To make things simple for the user that wants to run multi-gpu inference locally, we provide a drop-in replacement for MLIPPredictUnit, called [ParallelMLIPPredictUnit](https://github.com/facebookresearch/fairchem/blob/85bd83535fedbc1d99eee4c12e175603ccc44ef7/src/fairchem/core/units/mlip_unit/predict.py#L415)

:::{note}
Multi-GPU inference requires Ray. Install it with `pip install fairchem-core[ray]`.
:::

For example, we can create a predictor with 8 GPU workers in a very similar way to MLIPPredictUnit and perform an MD calculation with the ASE calculator. This mode of operation is also compatible with our LAMMPS integration.

```python
from ase import units
from ase.md.langevin import Langevin
from fairchem.core import pretrained_mlip, FAIRChemCalculator
import time

from fairchem.core.datasets.common_structures import get_fcc_crystal_by_num_atoms

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", inference_settings="multigpu", device="cuda", workers=1
)
calc = FAIRChemCalculator(predictor, task_name="omat")

atoms = get_fcc_crystal_by_num_atoms(8000)
atoms.calc = calc

dyn = Langevin(
    atoms,
    timestep=0.1 * units.fs,
    temperature_K=400,
    friction=0.001 / units.fs,
)
# warmup 10 steps
dyn.run(steps=10)
start_time = time.time()
dyn.attach(
    lambda: print(
        f"Step: {dyn.get_number_of_steps()}, E: {atoms.get_potential_energy():.3f} eV, "
        f"QPS: {dyn.get_number_of_steps()/(time.time()-start_time):.2f}"
    ),
    interval=1,
)
dyn.run(steps=1000)
```

:::{tip}
This will automatically create a Ray server on your local machine and use a local client to connect to it. If you have set up a Ray cluster, you can leverage it to run parallel inference on as many nodes as you like.
:::
