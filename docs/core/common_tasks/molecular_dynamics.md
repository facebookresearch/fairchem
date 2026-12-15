# Molecular Dynamics with ASE

FAIRChem models implement the standard
[ASE calculator interface](https://docs.ase-lib.org/ase/calculators/calculators.html).
You can therefore use them with ASE molecular dynamics directly, or use
FAIRChem's Hydra-configured `MDRunner` when you need reproducible configuration,
structured output, checkpointing, or cluster submission.

This guide uses a 32-atom periodic FCC Cu crystal for both NVT and NPT. The
system is small enough to run as an example, while still exercising periodic
boundaries and stress prediction. The checked-in examples use UMA's `omat`
task; their configuration and MD behavior are also tested in CI with ASE's EMT
calculator, without downloading a model.

:::{danger} Security warning
FAIRChem uses Hydra to instantiate Python objects named by `_target_` in YAML.
Only run configurations that you wrote yourself or obtained from a trusted
source.
:::

## Prerequisites

The Hydra runner writes Parquet trajectories with PyArrow, which is included in
the `extras` installation:

```bash
pip install "fairchem-core[extras]"
```

Request access to the gated [UMA model repository](https://huggingface.co/facebook/UMA)
and authenticate with `huggingface-cli login` before the first model download.
See the [installation guide](../install.md) for complete environment and access
instructions.

The checked-in configurations target a CUDA GPU. To run one on CPU, override
the launcher device, the calculator device, and the inference mode (UMA Nitro
needs a GPU; CPU inference is much slower):

```bash
fairchem -c packages/fairchem-core/configs/uma/md/nvt.yaml \
  job.device_type=CPU runner.calculator.device=cpu \
  runner.calculator.inference_settings=single_point
```

The examples select `inference_settings: md`, UMA Nitro with TF32 matrix
multiplies, which runs on the GPUs Nitro supports (GB300, GB200, H200, H100,
and A100). On other GPUs use `md_multigpu`; hardware-accelerated TF32 requires
an NVIDIA GPU with compute capability 8.0 or newer (Ampere or a later
architecture). For FP32 use `md_high_precision` on a GPU Nitro supports, or
`single_point` elsewhere, in Python or with the Hydra override
`runner.calculator.inference_settings=<mode>`. See
[Choosing inference_settings](ase_calculator.md#choosing-inference-settings).

## Run NVT directly with ASE

An MD calculator must provide energy and forces. Initialize momenta before
using a deterministic thermostat; doing so is also preferable for stochastic
thermostats because it avoids an artificial heating transient.

```python
import numpy as np
from ase import units
from ase.build import bulk
from ase.constraints import FixCom
from ase.io import Trajectory
from ase.md import MDLogger
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from fairchem.core import FAIRChemCalculator, pretrained_mlip

# A 2 x 2 x 2 conventional FCC cell: 32 atoms with periodic boundaries.
atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
atoms.set_constraint(FixCom())

predictor = pretrained_mlip.get_predict_unit(
    "uma-s-1p2p1", device="cuda", inference_settings="md"
)
atoms.calc = FAIRChemCalculator(predictor, task_name="omat")

rng = np.random.RandomState(42)
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=rng)

dyn = Langevin(
    atoms,
    timestep=1.0 * units.fs,
    temperature_K=300,
    friction=0.01 / units.fs,
    fixcm=False,
)
trajectory = Trajectory("cu-nvt.traj", "w", atoms)
logger = MDLogger(dyn, atoms, "cu-nvt.log", header=True, mode="w")
dyn.attach(trajectory.write, interval=10)
dyn.attach(logger, interval=10)
dyn.run(1000)
trajectory.close()
```

`md` inference is a good fit for MD because composition, task, charge, and
spin normally remain fixed throughout a trajectory. It runs UMA Nitro with TF32;
the GPUs it needs and the alternatives are described in
[Prerequisites](#prerequisites).

The explicit `FixCom` constraint with `fixcm=False` follows ASE's recommended
Langevin behavior. ASE's legacy internal `fixcm=True` correction does not
strictly sample the correct NVT position and momentum distributions, with a
larger effect for small systems. The Hydra NVT example selects the same
constraint-based behavior through `use_fix_com_constraint: true`.

## Run with Hydra

MD can also by run through a CLI which utilizes a Hydra configuration file.  The repository contains two example configurations:

- [`packages/fairchem-core/configs/uma/md/nvt.yaml`](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-core/configs/uma/md/nvt.yaml)
  uses Langevin NVT at 300 K.
- [`packages/fairchem-core/configs/uma/md/npt.yaml`](https://github.com/facebookresearch/fairchem/blob/main/packages/fairchem-core/configs/uma/md/npt.yaml)
  uses Berendsen NPT at 300 K and 1 bar.

Either configuration from the repository root:

```bash
fairchem -c packages/fairchem-core/configs/uma/md/nvt.yaml
fairchem -c packages/fairchem-core/configs/uma/md/npt.yaml
```

### Choose an ensemble

The Hydra configurations instantiate `MDRunner`, which provides the following
ASE dynamics adapters:

| Ensemble | Adapter | Important parameters |
| --- | --- | --- |
| NVE | `VelocityVerletThermostat` | Initial velocities and `timestep_fs` |
| NVT | `NoseHooverNVT` | `temperature_K`, `tdamp_fs` |
| NVT | `BussiThermostat` | `temperature_K`, `taut_fs` |
| NVT | `LangevinThermostat` | `temperature_K`, `friction_per_fs`, `use_fix_com_constraint` |
| NPT | `BerendsenNPT` | Temperature, pressure, damping, and compressibility |

NPT additionally requires a fully periodic system with a nonzero cell and a
calculator that implements stress. UMA's `omat` task supplies stress. Do not
assume that every UMA task or third-party ASE calculator does so.

Berendsen coupling is useful for bringing a system toward a target temperature
and pressure, but it does not generate the exact NPT ensemble. Use an integrator
appropriate to the property being measured for production sampling.

The NPT example's `compressibility_bar: 7.14e-7` is an approximate Cu
isothermal compressibility in reciprocal bar. It is calculated from an
illustrative Cu bulk modulus of 140 GPa using
`1 / (140 GPa * 10,000 bar/GPa)`. This is a material-specific physical input,
not a value inferred by the calculator. Replace it with an appropriate
isothermal compressibility whenever you replace the example system.

Hydra overrides let you reuse the configuration without editing it:

```bash
fairchem -c packages/fairchem-core/configs/uma/md/nvt.yaml \
  temperature_K=500 runner.steps=10000 runner.trajectory_interval=100
```

The important pieces of each configuration are:

```yaml
runner:
  _target_: fairchem.core.components.calculate.MDRunner
  calculator:
    _target_: fairchem.core.FAIRChemCalculator.from_model_checkpoint
    name_or_path: uma-s-1p2p1
    task_name: omat
    inference_settings: md
    device: cuda
    workers: 1
  atoms:
    _target_: fairchem.core.datasets.common_structures.get_fcc_crystal_by_num_cells
    n_cells: 2
  velocity_seed: 42
  initialization_temperature_K: 300.0
```

`velocity_seed` and `initialization_temperature_K` must be specified together.
They initialize Maxwell-Boltzmann momenta for a new run and remove net linear
momentum by default. A resumed run restores its saved momenta and does not
initialize them again.

For your own structure, replace the `atoms` block with any Hydra-instantiable
ASE structure factory. For example:

```yaml
atoms:
  _target_: ase.io.read
  filename: /path/to/structure.extxyz
```

For molecular tasks, set `task_name: omol` and ensure total charge and spin
multiplicity are present as `atoms.info["charge"]` and `atoms.info["spin"]`.

## Outputs, checkpoints, and resume

Each CLI invocation creates a timestamped directory below `job.run_dir`. Its
`results` directory contains:

- `init_atoms.extxyz`: the structure and initialized velocities at step zero;
- `trajectory.parquet`: trajectory frames written at `trajectory_interval`;
- `thermo.log`: thermodynamic output written at `log_interval`; and
- `metadata.json`: run and output metadata.

The Parquet trajectory uses the following units and conventions:

| Field | Unit or convention |
| --- | --- |
| `step`, `natoms`, `atomic_numbers` | Unitless integers |
| `time` | Femtoseconds |
| `positions`, `cell` | Å |
| `pbc`, `fixed` | Boolean arrays |
| `velocities` | Raw `Atoms.get_velocities()` values in ASE internal velocity units; multiply by `ase.units.fs` for Å/fs |
| `energy`, `kinetic_energy` | eV |
| `forces` | eV/Å |
| `stress` | eV/Å³ in ASE Voigt order `(xx, yy, zz, yz, xz, xy)` |
| `pressure` | Bar, computed as `-trace(stress) / 3`; this is configurational pressure and excludes kinetic stress |
| `temperature` | K |
| `tags`, `charge`, `spin`, `sid` | Unmodified ASE metadata |

`checkpoint_interval` writes a rolling checkpoint containing atoms, velocities,
thermostat state, step count, and generated `resume_config.yaml` and
`portable_config.yaml` files. Full restart output handling is under active
development. Currently, resuming into the same results directory recreates
`trajectory.parquet`, replacing its pre-checkpoint frames, while appending to
`thermo.log`. Preserve the trajectory before using a generated resume
configuration.

When `heartbeat_interval` is enabled, creating a file named `STOPFAIR` alongside
the run's `checkpoints` directory requests a checkpoint and graceful stop.

## Adapt the configuration to a cluster

SLURM clusters differ in scheduler policies, hardware, and filesystem layout,
so the repository does not provide a default cluster YAML. Start with either
local example configuration and supply values appropriate to your site. For a
single-GPU SLURM job, the required overrides typically look like:

```bash
fairchem -c packages/fairchem-core/configs/uma/md/nvt.yaml \
  job.run_dir=/shared/path/md-runs \
  job.scheduler.mode=SLURM \
  job.scheduler.num_nodes=1 \
  job.scheduler.ranks_per_node=1 \
  job.scheduler.slurm.account=my-account \
  job.scheduler.slurm.partition=gpu \
  job.scheduler.slurm.qos=normal \
  job.scheduler.slurm.mem_gb=80 \
  job.scheduler.slurm.cpus_per_task=8 \
  job.scheduler.slurm.timeout_hr=24
```

Account, partition, QoS, filesystem paths, memory, CPU count, and wall time are
site-specific. Omit optional scheduler values such as QoS when your cluster
does not use them. The submission host must have access to the environment and
Hugging Face credentials; multi-node runs also need a shared `run_dir` and
model cache.

To split one large atomic graph across multiple GPUs, install
`fairchem-core[ray]`, request a Ray-backed allocation, and make the calculator
worker count equal the total allocated GPUs. For example, on one eight-GPU
node, add these overrides:

```bash
job.scheduler.use_ray=true \
job.scheduler.num_nodes=1 \
job.scheduler.ranks_per_node=8 \
runner.calculator.workers=8
```

Do not set `ranks_per_node` greater than one without the Ray-backed runner for a
single trajectory: the regular SPMD launcher would start an independent copy of
`MDRunner` on every rank. To run many independent small simulations, use
[InferenceBatcher](inference_batcher.md). For very large or established MD
workflows, consider the [LAMMPS integration](lammps.md).

## Validate a simulation

The short examples demonstrate the interface; they are not converged
production calculations. Before using a trajectory scientifically:

- choose a timestep appropriate to the fastest motion in the system;
- equilibrate before collecting observables;
- monitor energy drift, temperature, pressure, and cell volume;
- verify that the structure remains within the model's training domain; and
- test system-size, timestep, thermostat, and sampling convergence.
