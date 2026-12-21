<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# 2CHT starting structure

The EM, NVT, NPT and OPES recipes use eSEN-OMol with charge 0 and spin
multiplicity 1. NVT runs for 100 ps at 1 fs; NPT runs for 100 ps at 0.5 fs
with tdamp 100 fs and pdamp 5000 fs. The OPES recipe uses a 250 kJ/mol barrier,
0.5 fs timestep, ±0.27 nm CV walls and a minimum-distance restraint. Use the
prepared 2CHT topology for the configured PLUMED atom mapping.

## Prepared inputs

Supply your own verified local files. For EM, set `structure_input_path` to
its starting coordinates. For OPES, set `mole_input_path` to a PDB with the
recipe's PLUMED atom order and `traj_input_path` to your local NPT trajectory.
For NVT, set `traj_input_path` to locally minimized coordinates; for NPT, set
it to your local NVT trajectory. These trajectory-based recipes select the
last frame by default (`function.starting_traj_index=-1`).

Preserve the atom-order mapping and any required constraints. An atom-named
PDB for PLUMED is not a substitute for a trajectory seed with momenta.

```bash
run-sim --config-path /absolute/path/to/ch_mutase/2CHT/configs --config-name em \
  structure_input_path=/absolute/path/to/verified_2cht.xyz
run-sim --config-path /absolute/path/to/ch_mutase/2CHT/configs --config-name opes_metad \
  mole_input_path=/absolute/path/to/verified_2cht.pdb \
  traj_input_path=/absolute/path/to/local_npt.traj
```
