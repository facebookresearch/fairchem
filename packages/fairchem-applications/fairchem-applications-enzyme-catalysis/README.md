<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# Enzyme catalysis with FAIRChem

This package is the simulation companion to Meng Gao, Armin Shayesteh Zadeh,
et al., **[Quantum-accurate atomistic modeling of enzyme catalysis using a
machine learned potential](https://arxiv.org/abs/2609.09293)** (arXiv:2609.09293,
2026). See the [paper and supplementary methods](https://arxiv.org/html/2609.09293v2)
for the model, collective variables, and simulation protocols.

The package provides YAML recipes and a single `run-sim` command for
FAIRChem/ASE minimization and molecular dynamics, PLUMED enhanced sampling,
PETase replica-exchange umbrella sampling (REUS), and classical OpenMM
baselines. Recipes are included for chorismate mutase, PETase, NDPK, and the
water, salt, and peptide reference systems. The package ships code and
recipes, not the simulation data or model weights.

## Simulation and analysis tools

- **FAIRChem + [ASE](https://ase-lib.org/):** FAIRChem supplies machine-learned
  energies and forces; ASE handles minimization, MD integration, and trajectory
  I/O.
- **[PLUMED](https://www.plumed.org/):** The MLIP enhanced-sampling recipes use
  ASE's PLUMED calculator to evaluate collective variables and apply biases
  for well-tempered metadynamics, OPES MetaD, OPES flooding, and harmonic
  umbrella restraints in both standard umbrella sampling and REUS. ASE still
  integrates the dynamics. The separate classical baselines run in
  [OpenMM](https://openmm.org/).
- **Custom REUS scheduling:** Workers advance umbrella windows asynchronously,
  but the coordinator pairs predetermined neighbors at the same logical round,
  not whichever workers finish first. In the supplied equal-temperature,
  fixed-cell recipes, it uses the standard Metropolis–Hastings acceptance rule
  based on the change in the two harmonic umbrella energies. Accepted exchanges
  swap positions and momenta; PLUMED provides the endpoint collective variable
  used in the decision.
- **Free-energy analysis:** The study uses upstream
  [BayesWHAM](https://github.com/Ferg-Lab/BayesWHAM) to reconstruct free-energy
  profiles from **umbrella windows**, including independent umbrella sampling
  and PETase REUS. The study's OPES MetaD and well-tempered metadynamics
  profiles instead use reweighting from their recorded biases. OPES flooding
  uses reweighted first-passage times to estimate rates. BayesWHAM is not a
  runtime dependency; the optional free-energy tests call it directly rather
  than implementing a solver.

## Install

From the root of a FAIRChem checkout, in an activated Python 3.11–3.13
environment with `uv`:

```bash
PKG=packages/fairchem-applications/fairchem-applications-enzyme-catalysis
uv pip install -e packages/fairchem-core -e "$PKG"
APP="$PWD/$PKG/src/fairchem/applications/enzyme_catalysis"
run-sim --help
```

Install only the extras needed for your recipes:

- `uv pip install -e "$PKG[plumed]"` for biased MD. Install a compatible
  compiled PLUMED kernel separately and set `PLUMED_KERNEL` to its library
  path. OPES recipes require a kernel built with the OPES module.
- `uv pip install -e "$PKG[cluster]"` for Slurm/Ray launches, including managed
  REUS campaigns. Pass the resource and account settings for your cluster.
- `uv pip install -e "$PKG[openmm]"` for the classical baselines. These recipes
  use OpenMM's CUDA platform and load force-field definitions from OpenMM.

The MLIP recipes select the registered `esen-sm-conserving-all-omol` checkpoint
through FAIRChem. Configure access to the model through FAIRChem before running;
model weights are not part of the simulation supplement.

## Get the simulation data

The release location is the [simulation supplement (`.tar.gz`)](https://dl.fbaipublicfiles.com/opencatalystproject/data/enzyme_catalysis/enzyme-simulation-supplement-v1.tar.gz).
Once published, download it over HTTPS, or use a local copy if you already have
one. The archive includes reference structures, selected production starting
frames and REUS seed banks, recorded outputs, sampled trajectories and their
indices, and cluster-model geometries and energies. Its `README.md` describes
those files; `manifest.json` records their sizes and checksums.

```bash
archive=enzyme-simulation-supplement-v1.tar.gz
curl -fL 'https://dl.fbaipublicfiles.com/opencatalystproject/data/enzyme_catalysis/enzyme-simulation-supplement-v1.tar.gz' -o "$archive"
mkdir -p ./enzyme-data
tar -xzf "$archive" -C ./enzyme-data
export FAIRCHEM_ENZYME_DATA_ROOT="$PWD/enzyme-data"
```

Set `FAIRCHEM_ENZYME_DATA_ROOT` to the **extraction root**, not to one system's
`starting_structures/` folder. Some recipes require explicit local inputs;
consult the system guide before launching. Sample trajectories are for
inspection and are not substitutes for launch states. To inspect members from
Python without extracting them, see the [supplement reader](src/fairchem/applications/enzyme_catalysis/README.md#supplementary-simulation-data).

## Run a simulation

For a small first run, minimize the packaged 512-water box using the eSEN
model. From the shell where `APP` and the data root are set:

```bash
# Inspect the resolved YAML without starting a simulation.
run-sim --config-path "$APP/systems/water/configs" --config-name water512_em \
  --cfg job --resolve

# Minimize on a local CUDA device, then start NVT from the last EM frame.
em_run="$PWD/results/water-em-example"
run-sim --config-path "$APP/systems/water/configs" --config-name water512_em \
  "+checkpoint_path=$em_run"
run-sim --config-path "$APP/systems/water/configs" --config-name water512_nvt \
  "traj_input_path=$em_run/water_em.traj"
```

Ordinary runs write a resolved configuration and simulation outputs beneath
`./results` by default. Use a new output directory for a fresh run. To run one
classical NaCl umbrella, install the OpenMM extra and specify the restraint
center in Å:

```bash
run-sim --config-path "$APP/systems/water_nacl/configs" --config-name jc_tip3p_us \
  function.center=5.0
```

A managed PETase REUS campaign uses one YAML per reaction. For example, on a
configured Slurm/Ray system with PLUMED available:

```bash
run-sim --config-path "$APP/systems/petase/acylation/configs/reus" \
  --config-name reus campaign_id=acylation-example campaign.worker_count=2
```

Here `campaign.worker_count` counts independent worker jobs, **not GPUs**.
Set the Slurm account, partition, QoS, and resources for your site as needed.
See the [PETase guide](src/fairchem/applications/enzyme_catalysis/systems/petase/README.md)
for role overrides, restart, and how to read committed samples. See the
[application guide](src/fairchem/applications/enzyme_catalysis/README.md) for
output files and ordinary restart behavior, and the
[system guides](src/fairchem/applications/enzyme_catalysis/systems/README.md)
for inputs and recipes for every system.
