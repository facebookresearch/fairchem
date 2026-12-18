<!-- Copyright (c) Meta Platforms, Inc. and affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree. -->

# REUS code boundaries

The YAML defines the scientific recipe. The runtime is split into four layers:

| Module | Owns | Does not own |
| --- | --- | --- |
| `reus_core.py` | Pure harmonic-bias/exchange calculations, position/momentum remapping, seed/window validation, active-neighbor pairing and logical activation/stopping policy. | Molecular input reads, model/PLUMED execution, file writes or service loops. |
| `replica_worker.py` | Seed loading and immutable template cache; `ReplicaWorker` executes one PLUMED/ASE chunk; `run_reus_worker` serves coordinator assignments. | Exchange decisions, window scheduling or launching Slurm allocations. |
| `reus_state.py` | Atomic storage, locks, mailbox/seed provenance, heartbeats, committed endpoints, persisted registry edits and two-window transaction replay. | MD, model construction or exchange physics. |
| `reus_coordinator.py` | `run_reus_coordinator`: schedules logical windows, ingests results, retries expired assignments, waits for same-round neighbors, calls core exchange logic and orders durable commits. | MD or predictor/PLUMED construction. |

Dependency direction is acyclic: state depends on core; worker and coordinator
both depend on core/state. Neither service imports the other. Imports of ASE,
model construction and PLUMED execution are inside worker execution paths.
`cli/reus_manager.py` remains responsible for unified YAML role construction,
validation, frozen launch snapshots/hash checks and allocation management.

## One exchange

The coordinator selects a ready pair at the same logical round and supplies a
deterministic uniform variate to `reus_core.exchange_pair`. That pure function
computes bias-before minus bias-after and swaps positions/momenta on acceptance.
Window IDs, centers/springs and MD clocks stay with their windows. A rejected swap
still commits both completed MD endpoints. The coordinator writes a recoverable
two-state transaction; `reus_state` publishes/replays both chosen checkpoints.

## Sampling and resume

The PLUMED `PRINT` stride sets COLVAR sampling cadence. The shared `time_step`
configures PLUMED and the ASE integrator. The worker writes each attempt into
that window's private `.sample_attempts/` directory. The coordinator publishes
only the selected attempt, after journaling its commit and saving the restart
state(s), as `samples/round-<logical-round>/` under the same window. Each segment
contains its `COLVAR` and ASE trajectory when the configured strides produced
samples, plus a receipt tying the segment to its attempt and endpoint MD step.
Cancelled or interrupted attempts are never inputs to analysis; ignore everything
in `.sample_attempts/`. If publication is interrupted, resume replays it without
publishing duplicates.

Read segments in logical-round order. COLVAR time is window-local; an outgoing
endpoint and the next chunk's incoming state can share a time at an exchange.
For a single time series, keep the earlier chunk's boundary row if both are
present. The segment's samples belong to the umbrella that propagated them, not
to the window that receives the exchanged endpoint. Read each `.traj` as its own
ASE trajectory; do not concatenate their bytes.

Campaigns predating commit-gated samples must use their original software or a
new campaign ID. This protocol does not infer committed attempts from old logs.

## CPU regression checks

`test_reus_runtime.py` compares REUS and independent umbrella samples with the
analytic biased distributions of a harmonic oscillator. If
[upstream BayesWHAM 1.1.0](https://github.com/Ferg-Lab/BayesWHAM/tree/f6252e02781ea4bf5039ae2770e100cd18e05ed7)
is installed in the test environment, it also compares the two MAP free-energy
profiles against the analytic profile. BayesWHAM is optional for the tests and
is not a simulation runtime dependency.
