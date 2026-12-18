<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# NaCl in water: Figure 1E simulation runtime

The `em`, `nvt`, `npt`, and `us` YAMLs run eSEN-OMol simulations. The
`jc_tip3p_us`, `amoeba2018_us`, and `charmm_drude_us` YAMLs run single-window
classical umbrellas.

## MLIP stages

Supply `FAIRCHEM_ENZYME_DATA_ROOT` and the original local input:
`water_nacl/starting_structures/reference_water_nacl.pdb`. The system has one Na+, one
Cl-, 900 waters / 2702 atoms, 30 Å cubic/PBC, 300 K, eSEN/task `omol`,
Q=0 and **spin multiplicity=1**. Original ions are atoms 1/2, followed by
O/H/H waters. These stages use the FAIRChem `multigpu` inference preset. No
D4rev, dispersion or extra electrostatic term was added.

With the installed app and `config_dir` pointing to this `configs/` directory:

```bash
run-sim --config-path "$config_dir" --config-name em
run-sim --config-path "$config_dir" --config-name nvt function.input_struct_path="$em_output_pdb"
run-sim --config-path "$config_dir" --config-name npt function.input_struct_path="$nvt_output_traj"
run-sim --config-path "$config_dir" --config-name us window=r5p00 traj_input_path="$window_seed_traj"
```

The default prepared paths select the archived EM and NVT endpoints. The US
recipe requires a local starting trajectory for the selected window; the
archived `umbrella_starting_frame.traj` is the 5 Å example only. A US seed
must carry positions, momenta, PBC, full cell and atom order; a PDB alone is
insufficient. Keep outputs in a new
local root; configs default to `./results`, `cluster: false`, `workers: 1`,
`reus: false`. Cluster allocation is caller-owned through the app launcher.

Source EM uses fmax=0.05 eV/Å; NVT is 100 ps / 1 fs Langevin, NPT is
200 ps / 1 fs / 1 bar. **NPT changes the box**; use the prepared fixed-volume seed directly when
keeping the cell fixed. US inherits
the prepared cell, uses 0.5 fs Langevin/friction 0.001/fs, and prints every
5 fs. PLUMED native nm distance is multiplied by 10 to give Å; spring constants
are kJ mol^-1 Å^-2. Figure 1E used 16 centers: 2.0–9.0 Å in 0.5 Å increments
plus 3.75 Å, all at K=20. The 3.0, 3.5, 3.75, 4.0, 4.5, and 5.0 Å windows
used 750 ps each including continuations; the other windows used 300 ps.
`us.yaml` sets these total durations by window. The analysis keeps the later
records at restart overlaps and discards the first 40% per window.

## Classical runtimes

`openmm/run.py` is JC/TIP3P; `run_amoeba.py` is AMOEBA2018;
`run_drude.py` is CHARMM-Drude/SWM4-NDP. They preserve actual source
minimization, seed preparation, umbrella sampling, reports and immutable
continuation behavior, using shared `common/openmm_utils.py`. Imports work
without OpenMM; execution requires **OpenMM >=8.5.2 with CUDA**. Install the
app's optional OpenMM dependencies separately; no automatic installation or
parameter download occurs. CLI help is available without OpenMM:

```bash
python -m fairchem.applications.enzyme_catalysis.systems.water_nacl.openmm.run --help
python -m fairchem.applications.enzyme_catalysis.systems.water_nacl.openmm.run_amoeba --help
python -m fairchem.applications.enzyme_catalysis.systems.water_nacl.openmm.run_drude --help
```

For one umbrella, use `run-sim` with the corresponding YAML. Mandatory fields:
`function.center` and, for AMOEBA/Drude, `function.seed`. The prepared PDB and
serialized states in the archive correspond to the 5.0 Å window. Override the
seed file when choosing a different prepared state. Model-specific seed
preparation remains available via each source CLI's `prepare` command.
The adapter writes source outputs under `<run-root>/openmm/`, leaving the
launcher's recorded config untouched. One source CUDA context is allowed
(`workers=0/1`). Supply a center and seed for each window you run.

- JC: `amber14/tip3p.xml`, rigid/H-bond constraints, PME 10 Å cutoff,
  Ewald tolerance 5e-4, 2 fs LangevinMiddle, 300 K / 1 ps^-1. YAML explicitly
  uses 100 ps equilibration + 2 ns production; source CLI default is 1 ns.
  Source sampling is 20 fs.
- AMOEBA: `amoeba2018.xml`, flexible water, PME/mutual polarization,
  12 Å cutoff, Ewald/polarization tolerances 1e-6, max 200 iterations,
  double precision, 1 fs Nosé–Hoover. YAML uses 100 ps + 1 ns (CLI 0.5 ns),
  5 fs sampling.
- Drude: `charmm_polar_2023.xml`, SWM4/SOD/CLA with 4504 particles after
  sites/Drudes, PME cutoff/switch 12/10 Å, Ewald tolerance 5e-4,
  0.25 fs dual Nosé–Hoover, 300/1 K, frequencies 5/20 ps^-1,
  0.02 nm hard wall. YAML selects the retained branch, 100 ps + 500 ps,
  and samples every 5 fs. Below 3.25 Å, interpret the Drude profile in light of
  its hard-wall restraint.

Keep the prepared topology, serialized state and all force-field parameters
matched to the selected model. For fixed-volume production, use a seed with
the intended cell.
