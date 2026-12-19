<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# 3ZO8 enzyme, solution comparison and cluster evaluations

Use the prepared 3ZO8 homotrimer topology for enzyme runs and the prepared
neutral chorismate solution topology for solvent runs. The configs cover EM,
NVT and NPT; enzyme and solution OPES MetaD and flooding; and capped-cluster
single-point energy and force evaluations. The enzyme OPES MetaD recipe uses
eSEN-OMol, a 75 kJ/mol barrier, and a 0.5 fs step. See the YAML for the
thermostat, CV walls and seed selection for each workflow.

## Downloaded input layout

Place the prepared inputs under `${data_root}/ch_mutase/3ZO8/`:

```text
starting_structures/reference_ch_mutase_3zo8.pdb
starting_structures/opes_starting_frame.traj
```

Both solution OPES recipes use the topology and starting frame under
`${data_root}/ch_mutase/solvent/`:

```text
starting_structures/reference_ch_mutase_solvent.pdb
starting_structures/opes_starting_frame.traj
```

This topology is shared by the neutral solvent OPES MetaD and archived aqueous
flooding series. The archive's run settings describe historical runs; this
folder's YAMLs are runnable recipes and do not necessarily reproduce those
settings exactly.

The enzyme MetaD and flooding recipes share the OPES starting frame.
Set `traj_input_path` to a local minimized state for NVT, or a local NVT
trajectory for NPT. Keep the cell, atom order, and momenta of the selected state.
Cluster single points require a user-supplied file of 343-atom capped-cluster
frames. Set `cluster_file` to its path relative to `data_root`. The smaller
chorismate XYZs under the archive's `cluster_models/` are not inputs for this
recipe.

```bash
run-sim --config-path /absolute/path/to/ch_mutase/3ZO8/configs \
  --config-name enzyme_opes_metad
run-sim --config-path /absolute/path/to/ch_mutase/3ZO8/configs \
  --config-name cluster_single_points cluster_file=local-inputs/chorismate_343atom_clusters.traj
```

Set `FAIRCHEM_ENZYME_DATA_ROOT` to your prepared-input directory before launching.
