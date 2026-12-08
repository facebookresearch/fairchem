"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

UMA inference on NVIDIA's ALCHEMI Models FastF32 UMA (nvalchemi-models), served
in place of UMA Nitro's kernels so the two can be compared through
FAIRChemCalculator and the regression suite.

Select it with ``inference_settings="nvalchemi-fp32"``. ``nitro_module``
returns this module for ``nitro_backend="nvalchemi"``, and ``MLIPPredictUnit``
serves its calls through ``build_fast``'s predictor as it does UMA Nitro's: a
request this backend cannot serve raises ``UMANitroNotSupportedError`` and runs
the same settings without nitro.

It needs three things fairchem-core does not declare:

- nvalchemi-models (github.com/NVIDIA/nvalchemi-models) with its FastF32
  runtime, which needs torch>=2.14 and nvidia-cutlass-dsl>=4.9;
- a CUDA GPU with compute capability 8.0 or 9.0 (A100, H100, H200);
- the checkpoint converted to NVIDIA's native format by nvalchemi-models' ``uma``
  recipe, at ``$FAIRCHEM_NVALCHEMI_DIR/<checkpoint md5>/model.safetensors``
  (default ``~/.cache/fairchem/nvalchemi``).

The predictor builds the HydraModel's own radius graph (version 2, with the
checkpoint's cutoff and neighbor cap), so both implementations see the same
edges and only the model's arithmetic differs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import torch

from fairchem.core.common.checksums import cached_file_md5
from fairchem.core.graph.compute import generate_graph
from fairchem.core.models.base import _get_dataset_to_tasks_map
from fairchem.core.units.mlip_unit.api.inference import (
    UMANitroNotSupportedError,
    validate_uma_atoms_data,
)
from fairchem.core.units.mlip_unit.utils import tf32_context_manager

if TYPE_CHECKING:
    from fairchem.core.datasets.atomic_data import AtomicData
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

# The CUDA capabilities FastF32 has native kernels for (SM80, SM90).
CAPABILITIES = ((8, 0), (9, 0))


def native_checkpoint(path: str) -> Path:
    """
    Where the nvalchemi-models conversion of the checkpoint at ``path`` lives.
    """
    root = os.environ.get("FAIRCHEM_NVALCHEMI_DIR")
    root = Path(root) if root else Path.home() / ".cache" / "fairchem" / "nvalchemi"
    return root / cached_file_md5(path) / "model.safetensors"


def check_request(settings: InferenceSettings, path: str, device) -> None:
    """
    Check that this backend can serve the request, before building it.

    Raises:
        UMANitroNotSupportedError: For a request this backend cannot serve.
    """
    if settings.tf32:
        raise UMANitroNotSupportedError(
            "nvalchemi FastF32 runs at FP32 only (tf32=False)"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability not in CAPABILITIES:
        raise UMANitroNotSupportedError(
            f"nvalchemi FastF32 runs on CUDA capability 8.0 and 9.0, not "
            f"{capability[0]}.{capability[1]} ({torch.cuda.get_device_name(device)})"
        )
    native = native_checkpoint(path)
    if not native.is_file():
        raise UMANitroNotSupportedError(
            f"no nvalchemi-models conversion of {path} at {native}; convert it "
            "with nvalchemi-models' uma recipe (python -m tools.convert --model "
            "uma-s-1p2p1-omat) and copy the result there"
        )


def build_fast(checkpoint: str, device: str) -> NVAlchemiPredictor:
    return NVAlchemiPredictor(checkpoint, device)


class NVAlchemiPredictor:
    """
    One UMA system per call on nvalchemi-models' optimized UMA. The first call
    binds the system's composition, charge, spin, and task; MLIPPredictUnit
    sends only that system afterwards.
    """

    def __init__(self, checkpoint: str, device: str):
        from nvalchemi_models.models.uma import UMAModel

        source = torch.load(checkpoint, map_location="cpu", weights_only=False)
        tasks = [hydra.utils.instantiate(config) for config in source.tasks_config]
        self._tasks = {task.name: task for task in tasks}
        self._dataset_to_tasks = _get_dataset_to_tasks_map(tasks)
        backbone = source.model_config["backbone"]
        self._cutoff = float(backbone["cutoff"])
        self._max_neighbors = int(backbone["max_neighbors"])

        self._device = torch.device(device)
        if self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self.native_checkpoint = native_checkpoint(checkpoint)
        self._model = UMAModel.from_checkpoint(
            self.native_checkpoint, device=self._device
        ).eval()
        self._model.requires_grad_(False)
        self._predictor = None

    @property
    def tasks(self) -> dict:
        return self._tasks

    @property
    def dataset_to_tasks(self) -> dict[str, list]:
        return self._dataset_to_tasks

    def validate_atoms_data(self, atoms, task_name: str) -> None:
        validate_uma_atoms_data(atoms, task_name)

    def predict(
        self, data: AtomicData, undo_element_references: bool = True
    ) -> dict[str, torch.Tensor]:
        if not undo_element_references:
            raise UMANitroNotSupportedError(
                "nvalchemi returns total energies only (undo_element_references=False)"
            )
        if data.natoms.numel() != 1:
            raise UMANitroNotSupportedError(
                f"nvalchemi serves one system per call, got {data.natoms.numel()}"
            )
        data = data.to(self._device)
        tasks = self._dataset_to_tasks[data.dataset[0]]
        batch = self._batch(data)
        # FastF32 refuses TF32 matmuls; precision is the caller's outside this call.
        with tf32_context_manager(False):
            if self._predictor is None:
                self._predictor = self._bind(batch, tasks)
            outputs = self._predictor(batch)
        shapes = {"energy": (1,), "forces": (-1, 3), "stress": (1, 9)}
        return {
            task.property: outputs[task.property].reshape(shapes[task.property])
            for task in tasks
        }

    def _batch(self, data: AtomicData) -> dict[str, torch.Tensor]:
        """
        One system in nvalchemi-models' COO contract, on fairchem's graph.
        """
        graph = generate_graph(
            data,
            cutoff=self._cutoff,
            max_neighbors=self._max_neighbors,
            enforce_max_neighbors_strictly=False,
            radius_pbc_version=2,
            pbc=data.pbc,
        )
        natoms = data.pos.shape[0]
        int32 = {"dtype": torch.int32, "device": self._device}
        # fairchem's edge (row 0, row 1) sends a message from neighbor to center
        # along neighbor minus center. nvalchemi's (sender, receiver) sends one
        # from sender to receiver along receiver minus sender, with senders
        # sorted. So the same edge is (neighbor, center) with the image shifts
        # negated. Flipping the rows agrees only on symmetric graphs; the
        # neighbor cap leaves one-way edges.
        edge_index, offsets = graph["edge_index"], graph["cell_offsets"]
        order = torch.argsort(edge_index[0], stable=True)
        return {
            "atomic_numbers": data.atomic_numbers.to(torch.int32),
            "positions": data.pos.to(torch.float32),
            # No "pbc": the graph already carries the periodic images, and
            # nvalchemi would only use it to zero the stress of a system with
            # no periodic axis, which fairchem reports.
            "cell": data.cell.to(torch.float32),
            "edge_index": edge_index[:, order].to(torch.int32),
            "edge_shifts": (-offsets[order]).to(torch.int32),
            "batch_idx": torch.zeros(natoms, **int32),
            "batch_ptr": torch.tensor((0, natoms), **int32),
            "charge": data.charge.reshape(1).to(torch.int32),
            # fairchem's spin is the multiplicity 2S+1 (0 when unset);
            # nvalchemi's is 2S (-1 when unset).
            "spin": (data.spin.reshape(1) - 1).to(torch.int32),
            "task_index": torch.tensor(
                self._model.config.task_index(data.dataset[0]), **int32
            ),
        }

    def _bind(self, batch: dict[str, torch.Tensor], tasks: list):
        from nvalchemi_models.execution import prepare_execution
        from nvalchemi_models.potentials import PotentialRequest
        from nvalchemi_models.runners import make_predictor

        request = PotentialRequest(tuple(sorted({task.property for task in tasks})))
        execution = prepare_execution(
            self._model, mode="optimized", state="specialized"
        )
        predictor = make_predictor(execution, batch, request, compile_derivatives=True)
        report = predictor.report
        selected = tuple((item.path, item.selected) for item in report.operations)
        # Optimized preparation may still select the canonical route; time
        # only the FastF32 one.
        if report.mode != "optimized" or selected != (("uma", "uma.fastf32"),):
            raise UMANitroNotSupportedError(
                f"nvalchemi did not select FastF32 (mode={report.mode}, {selected})"
            )
        return predictor
