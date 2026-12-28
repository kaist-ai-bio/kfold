# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Interchain van der Waals overlap for particle reweighting."""

from collections.abc import Callable
from functools import lru_cache
from itertools import combinations

import torch
from torch import Tensor

from kfold.data.types.structure import RefStructure
from kfold.data.utils.rdkit_utils import get_periodic_table

_OVERLAP_SCALE = 0.775
_ATOM_CHUNK = 512


def make_vdw_overlap(structure: RefStructure) -> Callable[[Tensor], Tensor]:
    """Score nonbonded interchain heavy pairs using RDKit VDW radii."""
    indices = {}
    radii = {}
    table = get_periodic_table()
    offset = 0
    for chain in structure.chains:
        heavy = [(offset + i, int(z)) for i, z in enumerate(chain.atom.element) if z > 1]
        if chain.num_atoms > 1 and heavy:
            atom_indices, elements = zip(*heavy, strict=True)
            indices[chain.asym_id] = atom_indices
            radii[chain.asym_id] = [table.GetRvdw(z) * _OVERLAP_SCALE for z in elements]
        offset += chain.num_atoms
    bonded = {frozenset(connection.asym_id) for connection in structure.connections}
    pairs = tuple(
        pair for pair in combinations(indices, 2) if frozenset(pair) not in bonded
    )

    @lru_cache(maxsize=1)
    def chain_buffers(
        device: torch.device,
    ) -> dict[int, tuple[Tensor, tuple[Tensor, ...], Tensor]]:
        buffers = {}
        for chain, atoms in indices.items():
            bounds = torch.tensor(radii[chain], dtype=torch.float32, device=device)
            chunks = bounds.split(_ATOM_CHUNK)
            max_radii = torch.stack([chunk.max() for chunk in chunks])
            buffers[chain] = (
                torch.tensor(atoms, dtype=torch.long, device=device),
                chunks,
                max_radii,
            )
        return buffers

    @torch.no_grad()
    def energy(coords: Tensor) -> Tensor:
        total = coords.new_zeros(coords.shape[:-2], dtype=torch.float32)
        if not pairs:
            return total
        xyz = coords.float()
        blocks = {}
        boxes = {}
        for chain, (atoms, radii_chunks, max_radii) in chain_buffers(xyz.device).items():
            xyz_chunks = xyz.index_select(-2, atoms).split(_ATOM_CHUNK, dim=-2)
            blocks[chain] = (xyz_chunks, radii_chunks)
            lo = torch.stack([chunk.amin(dim=-2) for chunk in xyz_chunks], dim=-2)
            hi = torch.stack([chunk.amax(dim=-2) for chunk in xyz_chunks], dim=-2)
            boxes[chain] = (lo, hi, max_radii)
        reduce_dims = tuple(range(xyz.ndim - 2))
        for left, right in pairs:
            lo1, hi1, r1 = boxes[left]
            lo2, hi2, r2 = boxes[right]
            gap = (lo1.unsqueeze(-2) - hi2.unsqueeze(-3)).clamp_min(0) + (
                lo2.unsqueeze(-3) - hi1.unsqueeze(-2)
            ).clamp_min(0)
            max_cut = r1[:, None] + r2[None, :] + 1e-4
            active = gap.square().sum(dim=-1) < max_cut.square()
            if reduce_dims:
                active = active.any(dim=reduce_dims)
            left_xyz_chunks, left_radii_chunks = blocks[left]
            right_xyz_chunks, right_radii_chunks = blocks[right]
            for i, j in active.nonzero(as_tuple=False).tolist():
                distances = torch.cdist(
                    left_xyz_chunks[i],
                    right_xyz_chunks[j],
                    compute_mode="donot_use_mm_for_euclid_dist",
                )
                cutoffs = left_radii_chunks[i][:, None] + right_radii_chunks[j]
                total += (cutoffs - distances).clamp_min_(0).sum(dim=(-2, -1))
        return total

    return energy
