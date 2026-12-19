<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# WT PETase: acylation and deacylation

Each reaction has preparation, well-tempered metadynamics, and replica exchange
umbrella sampling (REUS) recipes. See [paper Appendix C](https://arxiv.org/html/2609.09293v2).

## Reaction/configs layout

```text
petase/
├── acylation/configs/
│   ├── {em,nvt,npt}.yaml
│   ├── reus/reus.yaml
│   └── metad/acylation_wt_metad.yaml
└── deacylation/configs/
    ├── {em,nvt,npt}.yaml
    ├── reus/reus.yaml
    └── metad/deacylation_wt_metad.yaml
```

## Canonical v2 REUS pair

`acylation/configs/reus/reus.yaml` and
`deacylation/configs/reus/reus.yaml` define an append-only
registry **including activation/deactivation rounds and seed indices**. There
are 85 acylation registry entries (version 36) and 62 deacylation entries
(version 20); the final active sets have 74 and 52 entries, respectively.
Do not replace the registry with a uniform grid, activate all future windows at
round zero, discard retired IDs, or remap seeds by the sorted center order.
Every trajectory window records its explicit `seed_index` in the coordinator
registry. Use the explicit `seed_index` assigned to each window.

Both use 310 K, 0.5 fs Langevin, friction 0.001/fs, exchange every 1000 steps
(0.5 ps), `n_rounds=2000` and base seed 20260828. The coordinator preserves the
source's terminal-round rule: latest activation plus `n_rounds`, giving absolute
terminal rounds 3225 for acylation and 3550 for deacylation. This gives the
latest-added windows a full 1 ns; earlier windows can accumulate more sampling.
It is not a uniform 1 ns per window or a stop at absolute round 2000.
Umbrella energies are kJ/mol. PLUMED samples COLVAR every 10 steps and ASE
samples trajectories every 1000 steps. Analyze only the committed
`samples/round-*/` segments in each window; the hidden `.sample_attempts/`
directory is not scientific output. See the [REUS runtime guide](../../common/reus/README.md#sampling-and-resume)
for how to join segments at exchange boundaries. Exchange, state/momenta
transfer, heartbeat/recovery and registry polling are runtime operations.

The worker PLUMED expressions remain source-specific:

- Acylation: distances use atoms 1912/3848, 1911/1912, 1911/3862 and
  3862/3848; angle 1912/3848/3833 (radians).
  `RC = 4.18 - 2.32*CV1 - 2.59*CV2 - 0.0119*CV3`.
- Deacylation: atoms 1911/16094, 16094/16092, 16094/2990, 1911/3845 and
  3845/16092. `RC = 1.55 - 1.42*CV1 + 1.39*CV2 - 0.590*CV3`.
  Retain the attacking-water upper wall 0.35 nm/K2000.
- Distance differences are converted from nm to Å using coefficients 10/-10.
  `__CENTER__`, `__KAPPA__` and `OUTPUT_DIR` are deliberate runtime tokens.
  Converted PDB ligand serials may include a TER offset; the REUS definitions
  use the source ASE/AMBER ordering, not blindly copied PDB serials.

## RC definition: PLUMED YAML is the single source

The worker's PLUMED input defines the CVs, atom indices, coefficients and RC
formula. The unique static `RESTRAINT` line containing `__CENTER__` and
`__KAPPA__` identifies the scalar RC to read. Python registers a live PLUMED
value buffer through `getDataRank`, `getDataShape` and `setMemoryForData`, then
reads that value at the MD endpoint. It does not reimplement PETase geometry
or maintain a second `rc_spec` formula.

Changing that PLUMED definition changes both MD biasing and the endpoint RC used
for exchange. Vector/multiple marked umbrellas are rejected: this REUS path
expects one scalar harmonic window bias. The supplied RCs are nonperiodic, so
the coordinator uses `rc_period: null`; a periodic RC requires a matching
exchange period in the same units as its PLUMED value.

Use a PLUMED kernel with support for the data-memory API.

## One REUS YAML, separate processes

Use `acylation/configs/reus/reus.yaml` or `deacylation/configs/reus/reus.yaml`.
There is no separately maintained campaign, coordinator or worker YAML.
The file has the following sections:

- Shared `temperature_K`, `time_step`, `base_seed`, `label`, data/output roots.
- `campaign`: campaign root and independent worker-job count.
- `coordinator.function`: seed source, window registry with explicit seed indices,
  exchange timing, activation/retirement and stopping policy.
- `worker`: GPU allocation settings, PLUMED input, predictor and MD settings.
  The worker requires an explicit model, task, inference settings, charge, spin
  multiplicity, trajectory stride and RNG seed. The supplied recipes specify
  these values in YAML; the worker does not infer them from the seed structure.

`run-sim` uses FAIRChem's existing `RayCluster` adapter to launch each role.
The REUS manager records those independent Slurm jobs under one campaign ID and
reconciles their scheduler state before resubmitting a role.

```yaml
reus: true
cluster: true
campaign_id: my-new-campaign
campaign:
  worker_count: 2
coordinator:
  function:
    seed_spec:
      kind: traj
      traj_path: /absolute/prepared/seeds.traj
    window_registry:
      windows:
        - {id: 0, center: -10, kappa: 20, active_from: 0, seed_index: 0}
worker:
  # The complete file contains the PLUMED input, model, and integrator here.
  ranks_per_worker: 1
```

This excerpt only illustrates structure, not a replacement for the complete file.

```bash
run-sim --config-path /absolute/path/to/petase/acylation/configs/reus \
  --config-name reus campaign_id=my-new-campaign campaign.worker_count=2
```

`campaign.worker_count` counts independent persistent worker jobs, NOT GPUs.
`worker.ranks_per_worker` sets the launcher rank count per MD worker allocation;
`coordinator.ranks_per_worker` sets the same resource field for the coordinator.
The launcher translates this name to its internal `workers` argument, without
changing placement. Predictor `group_size` is configured separately and must not
exceed the worker's rank count.
The explicit example of two workers is not a paper-throughput recommendation.
Each worker can serve different logical windows over time. Configure GPU shape
inside `worker`: for example `worker.ranks_per_worker=8`, `worker.function.group_size=8`,
`+worker.gpus_per_node=8` and
`worker.function.gp_config={group_size:8,mode:all_to_all,partition:spatial}`.
The coordinator's own resource settings belong under `coordinator`. Account,
partition and QoS can be supplied at the shared top level or inside each role.

Before submitting either job role, the launcher validates both payloads and
freezes fully resolved internal copies under `<campaign-root>/launch_configs/`.
The complete resolved input is saved as `campaign_config.yaml`. These are runtime
records, not extra recipe files for a user to edit. Resume uses those snapshots,
not subsequently changed source YAMLs. New campaigns are required to change the
scientific setup; legacy split-file/old-seed-protocol campaigns require their
original software and cannot be automatically migrated.

### Coordinator-owned seeds

The coordinator sends a concrete seed descriptor (trajectory path/frame index,
or PDB path) with every assignment. Workers contain no window-to-frame list.
On initial assignment it supplies the molecular template/state. On later chunks,
the committed checkpoint supplies positions, momenta and counters; the original
seed identity is still sent to recover the unchanged topology/cell/constraints.
A changed seed identity for an existing window is rejected rather than silently
changing its molecular template. Seed input files must remain available and
unchanged; a recorded path is not a content hash or a self-contained checkpoint.

The seed mapping is keyed by stable window ID, independent of worker count and
center sort order. Live additions require an explicit seed_index; centers,
indices and activation histories are not replaced with a new uniform ladder.

### Management and local role testing

```bash
run-sim status /absolute/campaign/root
run-sim resume /absolute/campaign/root
run-sim stop /absolute/campaign/root --yes
```

Resume does not duplicate active/unknown jobs. Stop requires `--yes` and cancels
only recorded active allocations. Missing or invalid seed/role configuration
fails before the initial submissions.

For local testing, choose a role from the SAME YAML in separate processes:

```bash
run-sim --config-path /absolute/path/to/petase/acylation/configs/reus \
  --config-name reus campaign_id=local-test campaign.worker_count=1 \
  reus_role=coordinator cluster=false
run-sim --config-path /absolute/path/to/petase/acylation/configs/reus \
  --config-name reus campaign_id=local-test campaign.worker_count=1 \
  reus_role=worker worker_id=0 cluster=false
```

Both use the same shared campaign root and explicit campaign ID. These do not
create managed-job records; GPU defaults remain portability settings and may
not fit a full protein. Normal campaign launch leaves `reus_role=null` and requires
`cluster=true`. Local role execution is not independent US or a no-exchange mode.

## Preparation and metadynamics

Both reactions supply EM, NVT, NPT, and well-tempered metadynamics YAMLs.
EM and MetaD select their prepared inputs from the archive. For NVT and NPT,
set `traj_input_path` to a verified local output of the preceding stage.
The packaged acylation MetaD seed is source NPT frame 198, packaged as frame 0.
The recipe uses a 2.5 ns step cap. Deacylation MetaD uses a 5 ns cap and
Ser–C30 and water–C30 upper walls at 0.35 nm with K=2000. See each YAML for
its topology, CVs and integrator.

## Required local inputs

Relative to `data_root` / `FAIRCHEM_ENZYME_DATA_ROOT`:

```text
petase/acylation/starting_structures/reference_petase_acylation.pdb
petase/deacylation/starting_structures/reference_petase_deacylation.pdb
petase/acylation/starting_structures/reus_seeds.traj
petase/deacylation/starting_structures/reus_seeds.traj
petase/acylation/starting_structures/wt_metad_starting_frame.traj
petase/deacylation/starting_structures/wt_metad_starting_frame.traj
```

Seeds must preserve source atom order, momenta, cell, electronic state and frame
indices. Acylation seeds need at least indices 0–67; deacylation needs 0–43.
Use the corresponding reaction topology for each seed bank.
