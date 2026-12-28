# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bind steering terms to the validated sampler atom order."""

import torch

from kfold.inference.data_pipeline import InferenceInput
from kfold.inference.query import ContactConstraint, TokenSelector
from kfold.inference.steering_terminal import make_terminal_correction
from kfold.inference.steering_vdw import make_vdw_overlap
from kfold.model.modules.particle_guidance import DistanceBound, ParticleGuidance
from kfold.steering_config import DEFAULT_STEERING, SteeringConfig


def bind_steering(
    item: InferenceInput, config: SteeringConfig = DEFAULT_STEERING
) -> ParticleGuidance:
    """Resolve restraints and physical terms against the reference atom order."""
    struct, features = item.ref_struct, item.f_input
    atom_mask = features.atom.pad_mask.cpu()
    if atom_mask.ndim != 1 or not torch.equal(
        atom_mask, torch.arange(len(atom_mask)) < struct.num_atoms
    ):
        raise ValueError("Steering requires sampler atoms in padded reference order.")

    token_ids = features.atom.token_index.cpu()[atom_mask]
    token_mask = features.token.pad_mask.cpu()
    if (
        (token_ids < 0).any()
        or (token_ids >= len(token_mask)).any()
        or not token_mask[token_ids].all()
    ):
        raise ValueError("A restraint atom maps to an invalid sampler token.")

    asym_ids = features.token.asym_id.cpu()[token_ids]
    local_atom_ids = features.atom.atom_index.cpu()[atom_mask]
    names = {entry.asym_id: entry.name for entry in struct.metadata.chains}
    chains = {}
    offset = 0
    for chain in struct.chains:
        name = names[chain.asym_id]
        end = offset + chain.num_atoms
        if (
            name in chains
            or not (asym_ids[offset:end] == chain.asym_id).all()
            or not torch.equal(local_atom_ids[offset:end], torch.arange(chain.num_atoms))
        ):
            raise ValueError(f"Ambiguous sampler atom order for chain {name!r}.")
        chains[name] = (chain, offset)
        offset = end

    def token_atoms(selector: TokenSelector) -> tuple[int, ...]:
        chain, first = chains[selector[0]]
        position = selector[1]
        if isinstance(position, str):
            try:
                atoms = (chain.find_atom_index(1, position),)
            except KeyError as error:
                raise ValueError(
                    f"Cannot resolve constraint atom {selector!r}."
                ) from error
        else:
            atoms = chain.iter_residue_atoms(position)
        selected = tuple(first + i for i in atoms if chain.atom.element[i] > 1)
        if not selected:
            raise ValueError(f"No heavy atoms for constraint token {selector!r}.")
        return selected

    contact_bounds, pocket_bounds = [], []
    for constraint in item.query.constraints:
        if isinstance(constraint, ContactConstraint):
            left, right = (
                token_atoms(token) for token in (constraint.token1, constraint.token2)
            )
            contact_bounds.append(DistanceBound(left, right, constraint.max_distance))
        else:
            chain, first = chains[constraint.binder]
            binder = tuple(
                first + i for i, element in enumerate(chain.atom.element) if element > 1
            )
            if not binder:
                raise ValueError(f"No heavy atoms on binder {constraint.binder!r}.")
            for site in dict.fromkeys(token_atoms(site) for site in constraint.sites):
                pocket_bounds.append(DistanceBound(binder, site, constraint.max_distance))

    return ParticleGuidance(
        pocket_bounds=tuple(pocket_bounds),
        contact_bounds=tuple(contact_bounds),
        config=config,
        physical_energy=(make_vdw_overlap(struct) if config.physical_enabled else None),
        terminal_correction=make_terminal_correction(
            struct, contact_bounds, pocket_bounds
        ),
    )
