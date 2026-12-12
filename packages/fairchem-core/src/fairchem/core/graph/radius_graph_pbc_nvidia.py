"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
import os
import sys
from importlib.util import find_spec

import numpy as np
import torch
from monty.dev import requires

from fairchem.core.graph.radius_graph_pbc import get_max_neighbors_mask


def nvalchemiops_installed() -> bool:
    # Importing nvalchemiops initializes warp and defines hundreds of kernels, which
    # takes over a second, so only check that it is installed and import it lazily.
    return find_spec("nvalchemiops") is not None


# Fork safety. Observed on H200 nodes with torch 2.13.0+cu130, the fork start
# method, and nvalchemi-toolkit-ops/warp-lang 0.4.1/1.17.0, 0.5.0/1.19.0 and
# 0.6.0/1.20.1; recheck these notes when the versions change.
#
# Importing nvalchemiops initializes Warp, which initializes the CUDA driver.
# torch initializes it at its first CUDA query (torch.cuda.is_available()). CUDA
# is not fork-safe. In a process forked from a parent with no visible GPU
# (CUDA_VISIBLE_DEVICES="", as for CPU DataLoader workers) after torch
# initialized CUDA there, importing nvalchemiops segfaults in warp.init, with
# every version above. The reverse order (Warp initialized in the parent, torch's
# first CUDA query in the child) segfaulted in dynamo only with warp-lang 1.17.0.
# With both initialized in the parent, or neither, the child works. With a GPU
# visible to the parent, torch instead raises "Cannot re-initialize CUDA in
# forked subprocess" in the child once it initialized CUDA in the parent.
#
# Since nvalchemiops became a lazy import (#2286, fairchem-core 2.26), Warp
# initializes in whichever process builds the first neighbor list, often a
# forked DataLoader worker. A process that forks workers should therefore call
# load_nvalchemiops() first; every import of nvalchemiops in fairchem goes through
# check_nvalchemiops_fork_safety(), which raises instead of segfaulting.
_FORK_AFTER_TORCH_CUDA = (
    "Refusing to import nvalchemiops in a process forked after torch initialized "
    "CUDA in its parent. Importing it initializes Warp's CUDA runtime, which "
    "segfaults here when the parent had no visible GPU (CUDA is not fork-safe); "
    "with a visible GPU, torch refuses CUDA in this process instead. Call "
    "fairchem.core.graph.radius_graph_pbc_nvidia.load_nvalchemiops() in the parent, "
    "with no GPU visible to it, before it forks workers (for example from a "
    "forkserver preload), or start workers with the 'spawn' method. Observed with "
    "torch 2.13 and nvalchemi-toolkit-ops 0.4.1 to 0.6.0 (warp-lang 1.17.0 to 1.20.1)."
)
# Processes (by pid) where check_nvalchemiops_fork_safety already passed.
_FORK_SAFE_PIDS: set[int] = set()


def _cuda_driver_loaded() -> bool:
    """
    Whether the CUDA driver library is mapped into this process.

    Importing a CUDA build of torch maps it on a machine with an NVIDIA driver.
    Without a driver nothing can initialize CUDA, so forked processes are safe.

    Returns:
        True if libcuda is loaded; False otherwise, or when not on Linux.
    """
    try:
        with open("/proc/self/maps") as maps:
            return any("libcuda.so" in line for line in maps)
    except OSError:
        return False


def check_nvalchemiops_fork_safety() -> None:
    """
    Raise instead of segfaulting when importing nvalchemiops here is unsafe.

    Call it before every import of nvalchemiops (``get_neighbors_nvidia`` and the
    DFT-D3 calculator do). Nothing is checked once nvalchemiops is imported, and
    the check runs once per process. See the fork-safety notes above
    ``load_nvalchemiops``.

    Raises:
        RuntimeError: This process was forked after torch initialized CUDA in its
            parent, on a machine with a CUDA driver, and has not imported
            nvalchemiops (Warp) yet.
    """
    pid = os.getpid()
    if pid in _FORK_SAFE_PIDS or "nvalchemiops" in sys.modules:
        return
    # torch marks a process forked after it initialized CUDA in the parent.
    if torch.cuda._is_in_bad_fork() and _cuda_driver_loaded():
        raise RuntimeError(_FORK_AFTER_TORCH_CUDA)
    _FORK_SAFE_PIDS.add(pid)


@requires(nvalchemiops_installed(), message="Requires `nvalchemiops` to be installed")
def load_nvalchemiops():
    """
    Initialize CUDA in torch, then import nvalchemiops, initializing Warp.

    ``get_neighbors_nvidia`` imports nvalchemiops lazily, at the first neighbor
    list, because the import is slow. Call this instead in a process with no
    visible GPU before it forks workers that build neighbor lists, such as a
    forkserver for CPU DataLoader workers (preload a module that calls it): the
    workers then inherit both libraries initialized, and neither initializes CUDA
    in them, which segfaults (see the fork-safety notes in this module).
    ``PYTORCH_NVML_BASED_CUDA_CHECK`` is ignored here: with it torch answers from
    NVML without initializing CUDA, which left the workers to initialize it first,
    and with warp-lang 1.17.0 they segfaulted in torch's first CUDA query
    (not with 1.19.0 or 1.20.1; torch 2.13).

    Returns:
        ``(neighbor_list, estimate_max_neighbors)`` from nvalchemiops.
    """
    nvml_check = os.environ.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
    try:
        torch.cuda.is_available()
    finally:
        if nvml_check is not None:
            os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = nvml_check
    return _import_neighbor_list()


def _import_neighbor_list():
    # Every nvalchemiops import must pass the fork-safety check first: importing
    # it initializes Warp's CUDA runtime (see the notes above).
    check_nvalchemiops_fork_safety()
    from nvalchemiops.torch.neighbors import neighbor_list
    from nvalchemiops.torch.neighbors.neighbor_utils import estimate_max_neighbors

    return neighbor_list, estimate_max_neighbors


@requires(nvalchemiops_installed(), message="Requires `nvalchemiops` to be installed")
@torch.no_grad()
def get_neighbors_nvidia(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    max_neigh: int,
    method: str = "cell_list",
    enforce_max_neighbors_strictly: bool = False,
    batch: torch.Tensor | None = None,
    natoms: torch.Tensor | None = None,
    return_distances_sq: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Performs nearest neighbor search using NVIDIA nvalchemiops and returns edge index, distances,
    and cell offsets as tensors. Supports both single structure and batched inputs.

    Args:
        positions: Atomic positions tensor (N, 3) - device and dtype determine computation
        cell: Unit cell tensor (B, 3, 3) or (3, 3) - must be on same device as positions
        pbc: Periodic boundary conditions (B, 3) or (3,) boolean tensor - must be on same device as positions
        cutoff: Cutoff radius in Angstroms
        max_neigh: Maximum number of neighbors per atom
        method: NVIDIA method to use ("naive" or "cell_list")
        enforce_max_neighbors_strictly: If True, strictly limit to max neighbors;
            if False, include additional neighbors within degeneracy tolerance
        batch: Optional batch tensor (N,) indicating which structure each atom belongs to
        natoms: Optional tensor (B,) with number of atoms per structure. If not provided,
            inferred as single structure with all atoms.
        return_distances_sq: If True, compute and return pairwise distances squared; if False, return None for distances

    Returns:
        c_index: Center atom indices (tensor, int32) - global indices if batched
        n_index: Neighbor atom indices (tensor, int32) - global indices if batched
        offsets: Cell offsets (tensor, int32, shape [num_edges, 3])
        distances_sq: Pairwise distances squared (tensor) accounting for PBC if distances_sq is True, otherwise None

    Note:
        The first call in a process imports nvalchemiops, which initializes Warp's
        CUDA runtime. In processes forked from a parent that initialized CUDA, such
        as DataLoader workers, this segfaults unless the parent called
        ``load_nvalchemiops()`` first; the call raises a RuntimeError instead.
    """
    # Lazy import (#2286), behind the fork-safety check: see load_nvalchemiops.
    neighbor_list, estimate_max_neighbors = _import_neighbor_list()

    # Validate input shapes
    assert (
        positions.ndim == 2
    ), f"positions must have shape (N, 3), got {positions.shape}"
    assert (
        positions.shape[1] == 3
    ), f"positions must have shape (N, 3), got {positions.shape}"
    assert cell.ndim in (
        2,
        3,
    ), f"cell must have shape (3, 3) or (B, 3, 3), got {cell.shape}"
    if cell.ndim == 2:
        assert cell.shape == (3, 3), f"cell must have shape (3, 3), got {cell.shape}"
    else:
        assert cell.shape[1:] == (
            3,
            3,
        ), f"cell must have shape (B, 3, 3), got {cell.shape}"
    assert pbc.ndim in (1, 2), f"pbc must have shape (3,) or (B, 3), got {pbc.shape}"
    if pbc.ndim == 1:
        assert pbc.shape == (3,), f"pbc must have shape (3,), got {pbc.shape}"
    else:
        assert pbc.shape[1] == 3, f"pbc must have shape (B, 3), got {pbc.shape}"
    if batch is not None:
        assert (
            batch.ndim == 1
        ), f"batch must have shape (N,) where N={positions.shape[0]}, got {batch.shape}"
        assert (
            batch.shape[0] == positions.shape[0]
        ), f"batch must have shape (N,) where N={positions.shape[0]}, got {batch.shape}"
    if natoms is not None:
        assert natoms.ndim == 1, f"natoms must have shape (B,), got {natoms.shape}"
    assert max_neigh > 0, f"max_neigh must be a positive integer, got {max_neigh}"

    device = positions.device
    total_atoms = positions.shape[0]

    # Normalize inputs to batched format
    if cell.ndim == 2:
        cell = cell.unsqueeze(0)
    if pbc.ndim == 1:
        pbc = pbc.unsqueeze(0)
    if batch is None:
        batch = torch.zeros(total_atoms, dtype=torch.long, device=device)
    if natoms is None:
        natoms = torch.tensor([total_atoms], dtype=torch.long, device=device)

    # Request more neighbors to handle degeneracy to allow our max neighbors filter to work properly
    # The NVIDIA neighbor list doesn't prioritize closest neighbors, so we need
    # a large buffer to ensure we capture all neighbors within the cutoff.
    # This allows the mask to correctly include degenerate edges.
    # note estimate_max_neighbors(cutoff=6.0, safety_factor=2.0) = 640 which should be overly safe.
    buffer_max_neigh = estimate_max_neighbors(cutoff=cutoff, safety_factor=2.0)
    if max_neigh > buffer_max_neigh:
        logging.warning(
            f"max_neigh={max_neigh} is greater than the NVIDIA neighbor list buffer size of {buffer_max_neigh}. The returned neighbors will be limited to buffer_max_neigh"
        )

    # Small epsilon to ensure atoms at exactly cutoff distance are included
    nvidia_cutoff = cutoff + 1e-6

    neighbor_matrix = torch.full(
        (total_atoms, buffer_max_neigh),
        total_atoms,
        dtype=torch.int32,
        device=device,
    )
    neighbor_matrix_shifts = torch.zeros(
        (total_atoms, buffer_max_neigh, 3),
        dtype=torch.int32,
        device=device,
    )
    num_neighbors = torch.zeros(total_atoms, dtype=torch.int32, device=device)

    # nvalchemi wants cell=None and pbc=None for non-periodic systems and only
    # accepts right-handed cells. A reflected basis represents the same lattice
    # after negating the corresponding integer cell-offset component.
    cell_basis_signs = None
    neighbor_cell = None
    if bool(pbc.any().item()):
        cell_basis_signs = torch.ones(
            (cell.shape[0], 3), dtype=torch.int32, device=device
        )
        cell_basis_signs[:, 0] = torch.where(
            torch.linalg.det(cell) < 0,
            -1,
            1,
        )
        neighbor_cell = cell * cell_basis_signs.unsqueeze(-1)
    neighbor_pbc = None if neighbor_cell is None else pbc

    neighbor_list(
        positions=positions,
        cutoff=nvidia_cutoff,
        cell=neighbor_cell,
        pbc=neighbor_pbc,
        batch_idx=batch.int(),
        method=f"batch_{method}",
        neighbor_matrix=neighbor_matrix,
        neighbor_matrix_shifts=neighbor_matrix_shifts,
        num_neighbors=num_neighbors,
        half_fill=False,
    )

    # Conversion from neighbor matrix to edge list
    atom_indices = torch.arange(total_atoms, device=device).unsqueeze(1)
    neigh_indices = torch.arange(buffer_max_neigh, device=device).unsqueeze(0)
    valid_mask = neigh_indices < num_neighbors.unsqueeze(1)

    c_index = atom_indices.expand(-1, buffer_max_neigh)[valid_mask]
    n_index = neighbor_matrix[valid_mask]
    offsets = neighbor_matrix_shifts[valid_mask]
    if cell_basis_signs is not None:
        offsets = offsets * cell_basis_signs[batch[c_index]]

    # We used to sort the edges here but the ordering of the edges is no longer required, leaving this comment here for reference

    # if max number of neighbors is less than max_neigh, we can skip the masking steps all together
    # if we don't need the distances either, then we can skip both of these steps
    filter_max_neighbors = torch.any(num_neighbors > max_neigh)
    distances_sq = None
    if return_distances_sq or filter_max_neighbors:
        # This could be added in the future so we skip this computation step here: NVIDIA/nvalchemi-toolkit-ops#14.
        # Compute squared distances with PBC corrections
        distance_vectors = positions[n_index] - positions[c_index]
        edge_cells = cell[batch[c_index]]
        offsets_cartesian = torch.bmm(
            offsets.float().unsqueeze(1),
            edge_cells.float(),
        ).squeeze(1)
        distance_vectors.add_(offsets_cartesian)
        distances_sq = (distance_vectors**2).sum(dim=-1)

    if filter_max_neighbors and c_index.shape[0] > 0:
        # Apply max neighbors mask to handle degeneracy properly
        mask_num_neighbors, _ = get_max_neighbors_mask(
            natoms=natoms,
            index=c_index,
            atom_distance=distances_sq,
            max_num_neighbors_threshold=max_neigh,
            enforce_max_strictly=enforce_max_neighbors_strictly,
        )

        c_index = c_index[mask_num_neighbors]
        n_index = n_index[mask_num_neighbors]
        distances_sq = distances_sq[mask_num_neighbors]
        offsets = offsets[mask_num_neighbors]

    return c_index, n_index, offsets, distances_sq


@requires(nvalchemiops_installed(), message="Requires `nvalchemiops` to be installed")
@torch.no_grad()
def radius_graph_pbc_nvidia(
    data,
    radius: float,
    max_num_neighbors_threshold: int,
    enforce_max_neighbors_strictly: bool = False,
    pbc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NVIDIA-accelerated radius graph generation with PBC support.

    This function has the same interface as radius_graph_pbc and radius_graph_pbc_v2,
    allowing it to be used as a drop-in replacement in generate_graph. Like
    ``get_neighbors_nvidia``, the first call in a process imports nvalchemiops; in
    forked workers, see ``load_nvalchemiops``.

    Args:
        data: Data object with pos, cell, natoms, pbc, and optionally batch attributes
        radius: Cutoff radius for neighbor search
        max_num_neighbors_threshold: Maximum number of neighbors per atom
        enforce_max_neighbors_strictly: If True, strictly limit to max neighbors;
            if False, include additional neighbors within degeneracy tolerance
        pbc: Periodic boundary conditions tensor (optional, uses data.pbc if not provided)

    Returns:
        edge_index: (2, num_edges) tensor with [source, target] indices
        cell_offsets: (num_edges, 3) tensor with integer cell offsets
        neighbors: (batch_size,) tensor with number of edges per structure
    """
    pos = data.pos
    natoms = data.natoms
    cell = data.cell
    device = pos.device
    batch_size = len(natoms)

    # Get batch tensor
    if hasattr(data, "batch") and data.batch is not None:
        batch = data.batch
    else:
        batch = torch.repeat_interleave(torch.arange(batch_size, device=device), natoms)

    # Get PBC tensor
    if pbc is None:
        pbc_tensor = (
            data.pbc
            if hasattr(data, "pbc")
            else torch.tensor([True, True, True], device=device)
        )
    else:
        pbc_tensor = pbc

    c_index, n_index, offsets, _ = get_neighbors_nvidia(
        positions=pos,
        cell=cell,
        pbc=pbc_tensor,
        cutoff=radius,
        max_neigh=max_num_neighbors_threshold,
        method="cell_list",
        enforce_max_neighbors_strictly=enforce_max_neighbors_strictly,
        batch=batch,
        natoms=natoms,
    )

    edge_batch = batch[c_index]
    num_neighbors_image = torch.zeros(batch_size, dtype=torch.long, device=device)
    num_neighbors_image.scatter_add_(0, edge_batch, torch.ones_like(edge_batch))

    edge_index = torch.stack([n_index, c_index], dim=0)

    return edge_index, offsets, num_neighbors_image


@requires(nvalchemiops_installed(), message="Requires `nvalchemiops` to be installed")
@torch.inference_mode()
def get_neighbors_nvidia_atoms(
    atoms, cutoff: float, max_neigh: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Performs nearest neighbor search using NVIDIA nvalchemiops and returns edge index, distances,
    and cell offsets.

    ``AtomicData.from_ase(..., external_graph_method="nvidia")`` calls this, often in
    DataLoader workers. The first call in a process imports nvalchemiops; in forked
    workers, see ``load_nvalchemiops``.

    Args:
        atoms: ASE Atoms object
        cutoff: Cutoff radius in Angstroms
        max_neigh: Maximum number of neighbors per atom

    Returns:
        c_index: Center atom indices (numpy array)
        n_index: Neighbor atom indices (numpy array)
        distances: Pairwise distances (numpy array) accounting for PBC
        offsets: Cell offsets (numpy array)
    """
    positions = torch.from_numpy(atoms.get_positions()).float()
    cell = torch.from_numpy(np.array(atoms.get_cell(complete=True))).float()
    pbc = torch.from_numpy(np.array(atoms.pbc)).bool()

    c_index, n_index, offsets, distances_sq = get_neighbors_nvidia(
        positions=positions,
        cell=cell,
        pbc=pbc,
        cutoff=cutoff,
        max_neigh=max_neigh,
        method="cell_list",
        enforce_max_neighbors_strictly=True,
        return_distances_sq=True,
    )

    return (
        c_index.numpy(),
        n_index.numpy(),
        np.sqrt(distances_sq.numpy()),
        offsets.numpy(),
    )
