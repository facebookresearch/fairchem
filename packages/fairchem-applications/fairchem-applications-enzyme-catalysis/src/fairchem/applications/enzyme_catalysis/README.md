# Enzyme catalysis with FAIRChem

Draft companion application for [Quantum-accurate atomistic modeling of enzyme
catalysis using a machine learned potential](https://arxiv.org/abs/2609.09293).

Use this application to run the supplied FAIRChem, ASE, PLUMED, and OpenMM recipes.

## Layout

```text
enzyme_catalysis/
├── cli/             # Hydra local/Slurm/Ray submission and REUS operations
├── common/          # FAIRChem/ASE/PLUMED drivers, PDB atom mapping, REUS protocol
└── systems/         # simulation recipes and system guides
    ├── ch_mutase/   # 3ZO8, solution and supplementary controls
    ├── petase/      # WT acylation and deacylation
    ├── ndpk/        # 1KDN-derived half-reaction
    ├── 1fme/        # 1FME/FSD-EY
    ├── water/       # 512-water minimization and NVT
    ├── water_nacl/    # NaCl in water
    ├── hexane_nacl/ # NaCl in hexane
    └── ala15/       # capped Ala15 minimization and NVT
```

## Install

From a FAIRChem checkout, in your Python 3.12/3.13 environment:

```bash
uv pip install -e packages/fairchem-core
uv pip install -e packages/fairchem-applications/fairchem-applications-enzyme-catalysis
```

Additional runtime dependencies are explicit extras:

```bash
uv pip install -e 'packages/fairchem-applications/fairchem-applications-enzyme-catalysis[cluster,plumed]'
# For the classical ion/hexane baseline runs:
uv pip install -e 'packages/fairchem-applications/fairchem-applications-enzyme-catalysis[openmm]'
```

PLUMED's Python interface alone is insufficient: install a compatible compiled
kernel with the OPES module enabled and set `PLUMED_KERNEL` for the compute
allocation. Supply the simulation inputs locally before launching a run.

Model names/checkpoint paths are passed to FAIRChem. The eSEN recipes select
`esen-sm-conserving-all-omol` and set the inference options in YAML. Classical
recipes select the force fields documented in their system guides.

## Supplementary simulation data

Recorded outputs, representative trajectories, and production starting frames
are in a single gzip-compressed release archive:

```text
s3://dl.fbaipublicfiles.com/opencatalystproject/data/enzyme_catalysis/enzyme-simulation-supplement-v1.tar.gz
```

Once published, open the S3-backed HTTPS object without AWS credentials, or
pass a local `.tar.gz` or `.tar` copy. The `README.md` and `manifest.json` are
at the archive root, alongside the system folders.

```python
from fairchem.applications.enzyme_catalysis.common.supplement import open_supplement

with open_supplement() as data:  # Or pass a local archive path.
    print(data.names())
    pdb = data.read_bytes("1FME/starting_structures/reference_1fme.pdb")
    index = data.read_bytes("ndpk/umbrella_sampling/sampled_10_per_window_index.csv")
```

The helper downloads the archive once per context, uncompresses gzip input
once to a temporary TAR, and verifies the size and SHA-256 of requested members.
It does not extract individual files. Allow temporary disk space for the
download and uncompressed TAR, and memory for the member being read.

## Prepared simulation inputs

Point `FAIRCHEM_ENZYME_DATA_ROOT` at the directory where you unpacked the
supplement, or at a local directory with the same layout. The
[system guides](systems/README.md) and YAMLs identify the required topology,
atom order, charge and multiplicity, cell/PBC, and seed files.

```bash
mkdir -p /absolute/path/to/prepared-inputs
tar -xzf enzyme-simulation-supplement-v1.tar.gz -C /absolute/path/to/prepared-inputs
export FAIRCHEM_ENZYME_DATA_ROOT=/absolute/path/to/prepared-inputs
```

Each sub-task has a `starting_structures/` directory with its
`reference_<system>.pdb` and packaged production starting states. Recipes
that use a one-frame `.traj` select frame `0`. NVT and NPT recipes that
need a prepared state take a local `traj_input_path`. To start from your own
NVT or NPT output instead, set `traj_input_path=/path/to/local.traj` and
`function.starting_traj_index=-1` for its last frame, or provide the exact
frame index. For biased MD, use a frame with momenta or initialize velocities
in an unbiased stage. Keep the atom-named topology PDB for CV serial mapping
and final PDB output.

## Launch interface

The single installed command is **`run-sim`**. Ordinary configs use **`reus: false`**
(the default if omitted); campaign wrappers use **`reus: true`** to route through
the REUS launcher instead of instantiating an ordinary simulation function.
It retains Hydra's `--config-path`/`--config-name` form. Use a config directory
from this checkout and the names documented in the system README:

```bash
APP=packages/fairchem-applications/fairchem-applications-enzyme-catalysis/src/fairchem/applications/enzyme_catalysis
run-sim --config-path "$APP/systems/ch_mutase/3ZO8/configs" --config-name CONFIG_NAME
```

`CONFIG_NAME` is a placeholder for a retained config, not a runnable preset. Run
locally by default; choose cluster resources explicitly, for example:

```bash
run-sim --config-path "$APP/systems/ch_mutase/3ZO8/configs" --config-name CONFIG_NAME \
  cluster=true workers=8 +gpus_per_node=8 +cpus_per_node=64 \
  +account=YOUR_ACCOUNT +partition=YOUR_PARTITION +qos=YOUR_QOS
```

Use Hydra's add syntax (`+key=value`) only for keys absent from the chosen config.
Set the account, partition and QoS for your cluster. Match the cluster GPU count
to the model graph-parallel group and use placement settings supported by your
FAIRChem core version.

FAIRChem runs write a resolved `config.yaml`, `run_metadata.json`, raw ASE
`.traj`, thermodynamic `.log` and final topology-preserving `.pdb`; PLUMED writes
its configured COLVAR/bias/state outputs. OpenMM adapters instead write their
DCD/XML/checkpoint/COLVAR and thermodynamic files beneath `<run-root>/openmm/`.

### Restart

Reuse the original run directory via `+checkpoint_path=/absolute/run-directory`
(if that key is absent in the config). For MD, `function.steps` is the **absolute
target** including checkpointed MD steps, not extra steps. New stages reset the
source trajectory counter; resumed output retains it. Coordinates/momenta,
constraints, cell/PBC, charge/spin and PLUMED state are restored. ASE `.traj`
checkpoints do not preserve Langevin RNG or all NPT extended variables, so
stochastic/NPT continuation is not guaranteed bit-identical. Record the actual
continuation plan when binding a paper recipe.

REUS campaign launch uses the same `run-sim` command with one unified YAML
per reaction. Its shared fields, `campaign`, `coordinator`, and `worker` sections
are maintained together; only the coordinator owns seed paths and window indices.
For example `--config-path <petase>/acylation/configs/reus --config-name reus`
and `reus: true` in that file.
`cluster: true` is required because this route submits independent coordinator
and worker allocations. The number of worker jobs is explicit in
`campaign.worker_count`, separate from GPUs per worker; the complete interface
and role-resource overrides are in the [PETase README](systems/petase/README.md).
`run-sim status`, `run-sim resume` and `run-sim stop ... --yes` manage the
recorded campaign. Retain the window IDs, seed mapping, activation offsets and
transactional state when resuming.

## REUS implementation boundaries

The runtime follows a one-way dependency structure:

- `common/reus/reus_core.py`: pure exchange mathematics, seed/window validation
  and logical scheduling rules.
- `common/reus/replica_worker.py`: molecular initialization, PLUMED/ASE MD chunks
  and the persistent worker service.
- `common/reus/reus_state.py`: storage, locks, mailboxes, provenance and recovery.
- `common/reus/reus_coordinator.py`: coordinator scheduling and ordered commits.

The worker and coordinator import core/state, not each other. See the
[boundary guide](common/reus/README.md) for responsibilities and compatibility.
Resume with software compatible with the campaign’s recorded configuration.

## Tests

Package tests use tiny synthetic systems and mocks; they do not touch production
inputs, download models, launch GPUs/Slurm jobs or write shared data.

```bash
pytest packages/fairchem-applications/fairchem-applications-enzyme-catalysis/tests \
  -c packages/fairchem-applications/fairchem-applications-enzyme-catalysis/pyproject.toml
```
