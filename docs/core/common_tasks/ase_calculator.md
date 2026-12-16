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

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="single_point"
)
calc = FAIRChemCalculator(predictor, task_name="oc20")
```

`inference_settings` is required: choose the mode for the job (see
[Choosing inference_settings](#choosing-inference-settings)).

## Adding a DFT-D3(BJ) dispersion correction

```{code-cell} python3
:tags: [skip-execution]

from fairchem.core import DFTD3Calculator, FAIRChemCalculator, pretrained_mlip

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="md"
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

(choosing-inference-settings)=
## Choosing inference_settings

`inference_settings` is required for `get_predict_unit`, `load_predict_unit`,
`MLIPPredictUnit` and `FAIRChemCalculator.from_model_checkpoint`: there is no
default mode, so a single point, a benchmark or an MD run never runs a mode it
did not ask for. Choose one of these modes:

| Mode | Use it for | Precision | What runs |
| --- | --- | --- | --- |
| `md` | Fixed-system MD (and relaxations) with UMA Nitro | TF32 | UMA Nitro |
| `md_high_precision` | Fixed-system MD with UMA Nitro at FP32-level accuracy | FP32 | UMA Nitro |
| `single_point` | Individual structures, mixed batches, or very large systems | FP32 | The general model: MOLE unmerged, not compiled, activation checkpointing to save GPU memory |
| `single_point_fp64` | Numerical checks | FP64 | The general model in float64, with activation checkpointing as in `single_point` |
| `md_multigpu` | Fixed-system MD over multiple GPUs (`workers=N`) | TF32 | Merged MOLE and `torch.compile` |

Without `inference_settings`, the predictor raises with the list of modes:

```text
inference_settings is required

Choose one:
  md                — Fixed-system MD with Nitro v2 TF32.
  md_high_precision — Fixed-system MD with Nitro v2 at FP32-level accuracy.
  single_point      — FP32 for individual structures, mixed batches, or very large systems.
  single_point_fp64 — FP64 for numerical checks.
  md_multigpu       — Fixed-system MD with TF32 over multiple GPUs.
For legacy inference_settings please see documentation.
```

No mode falls back to another. When the selected mode cannot serve a request
(UMA Nitro on a GPU or checkpoint it does not support, a batch, or a change in
composition, task, charge or spin for an MD mode), the predictor raises: the
actual error first, then the same list of modes. For example, a second molecule
given to an `md` predictor raises:

```text
Cannot run with inference_settings='md': UMA Nitro requires the same composition, charge, spin, and task as the first call

Choose one:
  ...
```

Create a predictor in the mode that fits the work instead, for example
`single_point` for structures that differ from one another.

(uma-nitro)=
### UMA Nitro: md and md_high_precision

`md` and `md_high_precision` run UMA Nitro: fused kernels written for each GPU,
for single-system energy, force, and stress evaluation. Nitro serves
`uma-s-1p2p1`, `uma-s-1p2p1-ft-d4rev`, `uma-s-1p2p1-ft-r2scan` and
`esen-sm-conserving-all-omol` on NVIDIA GB300, GB200, H200, H100 (SXM or NVL),
and A100 GPUs. It also runs [your own fine-tunes of `uma-s-1p2p1`](#nitro-fine-tunes).
GB200 runs the GB300
kernels and H100 runs the H200 kernels. `md` uses TF32 matrix multiplies, which
is faster; `md_high_precision` runs at FP32-level accuracy. We recommend them for
MD and other single-system workflows such as relaxations.

```{code-cell} python3
:tags: [skip-execution]

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="md"
)
```

A Nitro predictor serves the composition, task, charge, and spin of its first
call, one system per call. Anything Nitro cannot serve raises: another checkpoint
or GPU, the CPU, multi-worker inference with `workers > 1`, a batch or the batch
server (`InferenceBatcher`), a change in composition, task, charge, or spin,
Hessians, model `overrides`, or `assert_on_nans=True`. For fixed-system MD with a
checkpoint Nitro does not serve, use `md_multigpu`.

TF32 modes warn once that higher-order derivatives such as phonons are less
accurate. Nitro compiles its kernels when a process first uses it, which takes
about half a minute, so it pays off over runs of a few thousand steps or more.

:::{admonition} Acknowledgement
:class: tip
Special thanks to Emanuele Arcelli and Max Zhdanov (for their [FlashUMA work](https://github.com/ArcelliEmanuele/flash-uma)), Carole-Jean Wu, Christian Puhrsch, Zachary DeVito, Aditya Venkataraman, Michael Lazos, and Animesh Jain, all of whom contributed to and helped improve UMA Nitro.
:::

(nitro-fine-tunes)=
#### Run your own fine-tune with UMA Nitro

UMA Nitro runs a model that you [fine-tune on your own data](./fine_tuning.md)
if the model starts from `uma-s-1p2p1` and keeps its architecture. The released
`uma-s-1p2p1-ft-r2scan` is one such model. It is `uma-s-1p2p1` fine-tuned on
r2SCAN data, with the single task `omat`. Nitro serves the released fine-tunes
as they are. Your own fine-tune takes three steps:

1. **Generate the checkpoint.** Pass `--base-model uma-s-1p2p1` to
   `create_uma_finetune_dataset.py`, because Nitro does not run fine-tunes of
   the default, `uma-s-1p1`. Keep `max_neighbors: 300` in the generated config.
   Training writes the checkpoint to `checkpoints/final/inference_ckpt.pt` in
   its run directory.
2. **Verify the checkpoint with the regression suite.** From a fairchem clone,
   build a baseline for the checkpoint and grade both Nitro modes against it.
   The suite runs Nitro on the checkpoint before you add its MD5 in step 3.

   ```bash
   python -m regression_suite finetune /runs/my_ft/checkpoints/final/inference_ckpt.pt
   python -m regression_suite finetune /runs/my_ft/checkpoints/final/inference_ckpt.pt --profile nitro-fp32
   ```

   The first command builds the baseline and grades `md`. The second command
   reuses that baseline and grades `md_high_precision`. Each command exits 0
   when every suite passes. To try this step without a fine-tune of your own,
   pass `uma-s-1p2p1-ft-r2scan` instead of the path. To read the results, see
   [Check a fine-tune with one command](./regression_suite.md#check-a-fine-tune-with-one-command).
3. **Add the checkpoint's MD5 to the Nitro list,**
   `~/.fairchem/nitro_compatible_checkpoints.txt`. If `FAIRCHEM_CONFIG_DIR` is
   set, the list is in that directory instead. A retrained checkpoint has a new
   MD5, so verify it and add it again.

   ```bash
   mkdir -p ~/.fairchem
   md5sum /runs/my_ft/checkpoints/final/inference_ckpt.pt >> ~/.fairchem/nitro_compatible_checkpoints.txt
   ```

Then load the checkpoint in `md` or `md_high_precision`, with the task you
fine-tuned:

```python
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit

predictor = load_predict_unit(
    "/runs/my_ft/checkpoints/final/inference_ckpt.pt",
    device="cuda",
    inference_settings="md",
)
calc = FAIRChemCalculator(predictor, task_name="omat")
```

When Nitro cannot run the checkpoint, `load_predict_unit` raises an error that
names the fix. An unlisted checkpoint gets the `md5sum` command of step 3. A
checkpoint whose config differs from the architecture of `uma-s-1p2p1` gets the
list of differences. A fine-tune of another UMA model gets a message to use UMA
1.2.1.

### single_point

`single_point` runs the general model in FP32: MOLE unmerged, not compiled, and
activation checkpointing to save GPU memory. It serves any structure, mixed
batches whose systems differ in composition, task, charge, or spin, and very
large systems. The named mode provides a stable entry point for future
optimizations of heterogeneous inputs, such as compilation without MOLE merging.

```{code-cell} python3
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="single_point"
)
```

### single_point_fp64

`single_point_fp64` runs the general model in float64, for numerical checks such
as finite-difference comparisons. Like `single_point` it uses activation
checkpointing to save GPU memory. It is slower than FP32: for an 8,000-atom
system about 1.5x on H200 and H100, but about 25x on GB300, whose FP64
throughput is low.

```{code-cell} python3
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="single_point_fp64"
)
```

### md_multigpu

`md_multigpu` (formerly `multigpu` and `turbo`) is a reduced-precision mode:
merged MOLE weights and `torch.compile`, with TF32 matrix multiplies for speed.
Use it with `workers > 1` (UMA Nitro runs on a single GPU; see
[Multi-GPU Inference](#multi-gpu-inference)) or for fixed-system MD with a
checkpoint Nitro does not serve. Like the Nitro modes, it serves the composition,
task, charge, and spin of its first call and raises for another one.

```{code-cell} python3
predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="md_multigpu"
)
```

(legacy-inference-settings)=
### Legacy inference settings

The names used before these modes still work: each selects a mode and logs a
one-time warning naming it.

| Legacy name | Mode |
| --- | --- |
| `nitro`, `nitro-tf32` | `md` |
| `nitro-fp32` | `md_high_precision` |
| `high-precision` | `md_high_precision` |
| `batch` | `single_point` |
| `multigpu` | `md_multigpu` |
| `default` | removed: choose a mode |
| `turbo` | removed: use `md`, or `md_multigpu` for multi-worker inference |

`high-precision` used to run the merged, compiled FP32 model without Nitro. It
now selects `md_high_precision`, which needs a GPU and checkpoint UMA Nitro
supports. For the former behavior, pass the settings themselves:
`inference_settings=inference_settings_high_precision()` (from
`fairchem.core.units.mlip_unit.api.inference`). Previously, the default
(`nitro-fp32`) and the Nitro modes fell back to another mode when they could not
serve a request; they now raise instead.

## Custom modes for advanced users

The advanced user might quickly see that the modes above are special cases of our [inference settings api](https://github.com/facebookresearch/fairchem/blob/main/src/fairchem/core/units/mlip_unit/api/inference.py#L47). You can customize it for your application if you understand what you are doing. The following table provides more information.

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
    "uma-s-1p2p1", inference_settings="md_multigpu", device="cuda", workers=1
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
