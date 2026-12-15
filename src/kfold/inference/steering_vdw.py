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
    def chain_buffers(device: torch.device) -> dict[int, tuple[Tensor, Tensor]]:
        return {
            chain: (
                torch.tensor(atoms, dtype=torch.long, device=device),
                torch.tensor(radii[chain], dtype=torch.float32, device=device),
            )
            for chain, atoms in indices.items()
        }

    @torch.no_grad()
    def energy(coords: Tensor) -> Tensor:
        total = coords.new_zeros(coords.shape[:-2], dtype=torch.float32)
        if not pairs:
            return total
        xyz = coords.float()
        blocks = {}
        for chain, (atoms, bounds) in chain_buffers(xyz.device).items():
            chain_xyz = xyz.index_select(-2, atoms)
            blocks[chain] = tuple(
                zip(
                    chain_xyz.split(_ATOM_CHUNK, dim=-2),
                    bounds.split(_ATOM_CHUNK),
                    strict=True,
                )
            )
        for left, right in pairs:
            for left_xyz, left_radii in blocks[left]:
                for right_xyz, right_radii in blocks[right]:
                    distances = torch.cdist(
                        left_xyz, right_xyz, compute_mode="donot_use_mm_for_euclid_dist"
                    )
                    cutoffs = left_radii[:, None] + right_radii
                    total += (cutoffs - distances).clamp_min_(0).sum(dim=(-2, -1))
        return total

    return energy
