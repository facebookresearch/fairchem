<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# NDPK: ATP/Mg/histidine half-reaction

The configurations cover minimization, NVT, NPT, two-CV well-tempered
metadynamics, CV1/CV2 umbrella sampling, and CV1 OPES flooding.

## Local inputs and launch

Set `FAIRCHEM_ENZYME_DATA_ROOT` to the directory containing these exact prepared
files (or override `data_root` directly):

```text
ndpk/starting_structures/reference_ndpk.pdb
ndpk/starting_structures/cv1_starting_frame.traj
ndpk/starting_structures/wt_metad_starting_frame.traj
ndpk/starting_structures/opes_flooding_starting_frame.traj
```

Preserve atom order, cell/PBC, constraints, momenta and electronic state. Supply
the prepared ATP/Mg/histidine structure with the atom ordering used by PLUMED.

Use an absolute config directory, with local execution by default:

```bash
run-sim --config-path /absolute/path/to/ndpk/configs --config-name em
run-sim --config-path /absolute/path/to/ndpk/configs --config-name nvt
run-sim --config-path /absolute/path/to/ndpk/configs --config-name npt
run-sim --config-path /absolute/path/to/ndpk/configs --config-name 2d_metad
run-sim --config-path /absolute/path/to/ndpk/configs --config-name us_cv1
run-sim --config-path /absolute/path/to/ndpk/configs --config-name us_cv2 window=w01
run-sim --config-path /absolute/path/to/ndpk/configs --config-name opes_flooding_cv1
```

One recipe launches one window by default. Add Hydra `--multirun` (or `-m`)
to launch every window in that recipe's sweep list with a single command:

```bash
run-sim --config-path /absolute/path/to/ndpk/configs --config-name us_cv1 --multirun
run-sim --config-path /absolute/path/to/ndpk/configs --config-name us_cv2 --multirun
```

These commands execute windows sequentially with the local defaults. With
`cluster=true` and your site-specific allocation overrides, they submit one
independent Slurm job per window, not a replica-exchange job. Do not set a
shared `checkpoint_path` for a sweep; each window needs its own run directory.
For a subset, add `window=w01,w02` to the multirun command; for a single
window, omit `--multirun` and use `window=w01`.

All configs have `reus=false`, `cluster=false`, `workers=1` and `output=./results`.
Local does not imply CPU simulation; large-system inference requires suitable
CUDA resources. Cluster resources/account/partition/QoS are explicit user overrides.

CV1 umbrellas use the selected 1KDN equilibration endpoint, packaged as a
single frame shared by the 14 verified archived windows. Table S7 row 04
(center −0.35, K=2000) has no verified archived run and is not in the sweep.
NVT and NPT take local input via `traj_input_path`.
WTMetaD uses the last NVT frame. The default CV1 flooding recipe uses the
third-to-last frame of that same NVT run (source index `-3`). Each packaged
starting state is read at index `0`. For a different flooding start, override
`traj_input_path` and `function.starting_traj_index` together.

## Physical settings

All recipes select eSEN-OMol, task `omol`, total charge **0** and spin
**multiplicity 1**. No charge, spin, atom list or physical restraint is inferred
from a filename or silently corrected.

- **EM:** full-system LBFGS, fmax 0.05 eV/Å,
  maximum **5000 steps**, **70 Å cubic PBC**, scalar reporting every 10 steps.
- **NVT:** 1M × 0.5 fs = **0.5 ns**, Langevin at 300 K,
  friction **0.001/fs**, trajectory/log stride 1000 (0.5 ps).
- **NPT:** 200k × 0.5 fs = **100 ps**, isotropic MTK at 300 K and
  **1 bar**, tdamp 100 fs and pdamp 1000 fs, trajectory/log stride 1000.
  Set `traj_input_path` to the chosen local NDPK starting state.
- **2D WTMetaD:** 20M × 0.5 fs = **10 ns** cap, Langevin 300 K,
  friction 0.001/fs. Bias on `cv1,cv2`, pace 500, sigma 0.05/0.05,
  height 5 kJ/mol, bias factor 40, grid -1.5/-1.5 to 1.5/1.5 with
  1000/1000 bins. HILLS/GRID write stride 500; COLVAR stride 10 (5 fs).
  Source per-distance H upper walls at 0.6 nm and all docking/coordination/
  OH-bond restraints are defined in the YAML.
  `OPES_BARRIER=200` is retained source metadata, not used by this METAD action.
- **CV1 US:** 2M × 0.5 fs = **1 ns** cap, same thermostat/friction.
  Select `window` to set the center and spring constant. With no override,
  `w15` preserves the previous default (CV1=0.6, K=1000). The orthogonal
  `cv2` restraint is **0.75/K150**. The derived `s` coordinate is recorded,
  but the applied umbrella is on `cv1`.
- **CV2 US:** 16 standalone 1 ns windows from the data archive, not the
  campaign underlying the paper's CV2 PMF. Select `window` to resolve the
  center, spring constant and one of six archived starting frames in
  `ndpk/starting_structures/`. The perpendicular CV1 restraint is
  **−0.65/K150**. The three proton-distance upper walls are at 0.5 nm.
- **CV1 OPES flooding:** 10M × 0.5 fs = **5 ns** cap, same thermostat/friction,
  pace 500, sigma 0.05, barrier 60 kJ/mol. Preserve
  `cv_exc = step(x - BIAS_EXCLUSION)` with `BIAS_EXCLUSION=-0.32` and
  `EXCLUDED_REGION=cv_exc` exactly as selected; do not reverse the expression.
  Preserve the orthogonal cv2=0.75/K150 restraint and state filename
  `State_opes.dat`, stride 500 and `STORE_STATES`.

The source PLUMED atom groups/CVs remain intact: ATP 2320–2362, PRO
1787/1789/1790/1792/1794, forming P–N coordination 2320/1792,
P–O coordination 2320/(2325,2326,2327), and proton 1793 coordinated to
2321/2322 or 1792. `cv1=CP1-CP2`, `cv2=CH1-CH2`; coordination CVs are
dimensionless, source distances are nm and PLUMED bias energies are kJ/mol.
`MOLINFO`, `WHOLEMOLECULES`, ATP/PRO centers, docking wall, water-coordination
and P–O/O–H restraints, atom-range syntax, output columns and `FLUSH` are
preserved, not replaced by an analysis mask.

## Resume

Use the launcher's checkpoint option with the matching trajectory and PLUMED
state. `function.steps` sets the absolute MD step target.
