<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# NaCl in n-hexane: Figure 1F simulation runtime

The `em`, `nvt`, and `npt` YAMLs configure the 43.625 Å eSEN-OMol box.
The single eSEN umbrella recipe, `us`, is for the 53.246 Å Figure 1F box.
`charmm_drude_us` is the separate classical model for the same large box.

## Source MLIP stages and explicit Figure 1F override

Source configs retain **43.625 Å / 0.02 M** and the original known filename
`hexane_nacl/starting_structures/reference_hexane_nacl.pdb` beneath
`FAIRCHEM_ENZYME_DATA_ROOT`. They use eSEN/task `omol`, Q=0,
spin **multiplicity=1**, and the FAIRChem `multigpu` inference preset.
EM fmax is 0.05 eV/Å; NVT is 100 ps / 1 fs at 300 K, NPT is
200 ps / 1 fs at 1 bar. Set `traj_input_path` to the local EM output for
NVT and to the local NVT output for NPT. The supplement does not include
these endpoints. Preserve momenta, cell/PBC and atom order in trajectory seeds.
Defaults are local `./results`, `reus: false`, `cluster: false`, `workers: 1`.

**Figure 1F used a different system:** one NaCl pair and **691 hexanes
(13,822 physical atoms)** in a fixed **53.246 Å** periodic cube at 300 K
(0.011 M). `us.yaml` contains the 34 verified eSEN-OMol windows.
`window` selects one of the named entries (for example, `r2p50` for 2.50 Å).
Supply the large-box physical PDB and a prepared trajectory in the same box.
The same trajectory can seed multiple windows; equilibrate each window under
its own restraint before collecting samples. The recipe uses the last frame.
Do not use the archived 43.625 Å small-box seed for this recipe.

```bash
run-sim --config-path "$config_dir" --config-name us \
  window=r2p50 traj_input_path="$prepared_big_box_traj" mole_input_path="$big_box_pdb"
```

The eSEN settings were 300 K Langevin, friction 1 ps⁻¹, 0.5 fs timestep,
300,000 steps (150 ps) per analyzed continuation, and 5 fs COLVAR sampling.
Na and Cl are atoms 1 and 2; PLUMED converts the distance from nm to Å before
applying the restraint. The 34 centers are 2.50–6.00 Å every 0.25 Å (K=200),
6.50–10.50 Å every 0.50 Å (K=50), and 11.00–20.00 Å every 1.00 Å (K=15).
K is in kJ mol⁻¹ Å⁻². US inherits its seed's cell; do not run NPT to change the
matched large-box volume.

For PMF replay, use the retained window distances (or exact solver histograms),
ordered center/K pairs, and 354 nonperiodic bins from 2.4 to 20.1 Å. The
publication analysis discards the first 40% of rows per window and uses
BayesWHAM at 300 K. Add `2 RT ln(r)` to correct for the radial Jacobian,
then set the mean over 19–20 Å to zero. Fit the tail over 8–18 Å; the quoted
spread is the sample standard deviation of five eSEN block fits.

## CHARMM-Drude runtime

`openmm/run.py` preserves source model-specific HEXA/SOD/CLA topology,
C–C/C–H bond construction and extra-particle mapping, with shared
`common/openmm_utils.py` for minimization/NVT/US/continuation/reporting.
Physical residues must have Na/Cl first, then C1–C6 followed by the source's
14-H ordering. Use the original PDB and retain its exact names/order/bonds.

Imports are safe without OpenMM; execution requires **OpenMM >=8.5.2 with
CUDA**. The installed distribution provides `charmm_polar_2023.xml` and
included parameter files; no downloads or bundled replacements occur.
Keep all transitive XMLs/version/hashes, topology/site/Drude mapping,
serialized system/state/checkpoints, seed and precision for reproduction.

```bash
python -m fairchem.applications.enzyme_catalysis.systems.hexane_nacl.openmm.run --help
```

The source CLI exposes `equilibrate`, `umbrella`, `continue-umbrella`.
For a matched fixed-volume seed, explicitly set **`--npt-steps 0`**:
source defaults perform NPT. `charmm_drude_us.yaml` takes the known original
big-box PDB and fixed-volume NVT state from the local data root. Set
`function.center` and `function.kappa` for the chosen window; the archived
state is the 5.0 Å example.
A thin `run` adapter uses the same argparse/stage implementation for run-sim
and writes to `<run-root>/openmm/`, without overwriting the launch config.
Set `workers` to 0 or 1 for one OpenMM CUDA context.

Physics: CHARMM-Drude2023 all-atom HEXA + matching SOD/CLA, PME,
cutoff/switch 12/10 Å, Ewald tolerance 5e-4, H-bond constraints,
mixed precision; 0.5 fs dual Langevin, 300/1 K, frictions 5/20 ps^-1,
Drude hard wall 0.02 nm. Classical YAML explicitly selects paper lengths:
**25 ps restrained equilibration + 300 ps production**, sampled every 5 fs.
The published analysis used 35 fixed-volume windows: the same center/K grid
as eSEN, plus **6.25 Å at K=50 kJ mol⁻¹ Å⁻²**. Each analyzed distance series
was assembled from archived continuation segments, rather than produced by
one invocation of this recipe.
