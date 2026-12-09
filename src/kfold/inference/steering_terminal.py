"""Local rigid-body correction for Contact restraints after ECSI sampling."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn.functional import normalize

if TYPE_CHECKING:
    from kfold.data.types.structure import RefStructure
    from kfold.model.modules.particle_guidance import DistanceBound

_TOLERANCE = 0.1  # Å
_POCKET_ROUNDING_MARGIN = 0.002  # Å
_SHORT_DISTANCE = 2.0  # Å
_MAX_RMS_MOVE = 1.5  # Å, measured on the mobile heavy atoms


def make_terminal_correction(
    structure: RefStructure,
    contact_bounds: Sequence[DistanceBound],
    pocket_bounds: Sequence[DistanceBound],
) -> Callable[[Tensor, Tensor], Tensor] | None:
    """Build a correction for restraints spanning two covalent components."""
    if not contact_bounds:
        return None

    components = {chain.asym_id: {chain.asym_id} for chain in structure.chains}
    for connection in structure.connections:
        left, right = connection.asym_id
        joined = components[left] | components[right]
        for asym_id in joined:
            components[asym_id] = joined

    atom_components = []
    heavy = set()
    for chain in structure.chains:
        offset = len(atom_components)
        component = frozenset(components[chain.asym_id])
        atom_components.extend([component] * chain.num_atoms)
        heavy.update(
            offset + i for i, element in enumerate(chain.atom.element) if int(element) > 1
        )

    groups = {
        atom_components[index]
        for bound in contact_bounds
        for side in (bound.left, bound.right)
        for index in side
    }
    if len(groups) != 2:
        return None

    first, second = sorted(groups, key=min)
    atom_groups = [
        [i for i, group in enumerate(atom_components) if group == component]
        for component in (first, second)
    ]
    # Preserve the reference ordering when selecting the smaller component.
    mobile, fixed = sorted(atom_groups, key=len)
    mobile_set, fixed_set = set(mobile), set(fixed)
    spans = []
    for bound in contact_bounds:
        left, right = bound.left, bound.right
        if mobile_set.issuperset(left) and fixed_set.issuperset(right):
            left, right = right, left
        if not (fixed_set.issuperset(left) and mobile_set.issuperset(right)):
            return None
        spans.append((left, right, bound.max_distance))
    mobile_heavy = sorted(heavy & mobile_set)
    fixed_heavy = sorted(heavy - mobile_set)
    if not mobile_heavy or not fixed_heavy:
        return None

    pockets = [
        (
            sorted(heavy.intersection(bound.left)),
            sorted(heavy.intersection(bound.right)),
            bound.max_distance,
        )
        for bound in pocket_bounds
    ]
    if any(not left or not right for left, right, _ in pockets):
        raise ValueError(
            "Pocket correction protection requires heavy atoms on both sides."
        )

    def correction(coords: Tensor, mask: Tensor) -> Tensor:
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            torch.autocast(coords.device.type, enabled=False),
        ):
            return _correct(
                coords, mask, mobile, mobile_heavy, fixed_heavy, spans, pockets
            )

    return correction


def _rotation_matrix(quaternion: Tensor) -> Tensor:
    w, x, y, z = normalize(quaternion, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def _seed_poses(translation: Tensor) -> tuple[Tensor, Tensor]:
    starts = 12
    generator = torch.Generator(device=translation.device).manual_seed(20261206)
    # Keep the local-search draws used by the original bounded endpoint solver.
    torch.randn(
        (len(translation), starts - 9, 4), device=translation.device, generator=generator
    )
    jitter = torch.randn(
        (len(translation), starts - 1, 3), device=translation.device, generator=generator
    )
    identity = torch.zeros((len(translation), 1, 4), device=translation.device)
    identity[..., 0] = 1
    rotations = torch.cat((torch.ones_like(jitter[..., :1]), 0.12 * jitter), dim=-1)
    shifts = translation + (_MAX_RMS_MOVE / 3) * jitter.roll(1, dims=-1)
    return torch.cat((identity, rotations), dim=1), torch.cat(
        (translation, shifts), dim=1
    )


def _apply(points: Tensor, rotation: Tensor, shift: Tensor) -> Tensor:
    return torch.matmul(points[:, None], rotation.transpose(-1, -2)) + shift[..., None, :]


def _short_pairs(mobile: Tensor, fixed: Tensor) -> Tensor:
    counts = torch.zeros(mobile.shape[:2], dtype=torch.long, device=mobile.device)
    for chunk in mobile.split(64, dim=-2):
        counts += (torch.cdist(chunk, fixed[:, None]) < _SHORT_DISTANCE).sum((-2, -1))
    return counts


def _crop(points: Tensor) -> Tensor:
    nearest = points.square().sum(-1).argsort(dim=1)[:, :96]
    return points.gather(1, nearest[..., None].expand(-1, -1, 3))


def _pocket_violations(
    coords: Tensor, pockets: list[tuple[Tensor, Tensor, float]]
) -> Tensor:
    values = []
    for left, right, high in pockets:
        site = coords.index_select(-2, right)
        nearest = coords.new_full(coords.shape[:-2], float("inf"))
        block = max(1, min(128, 524_288 // (len(coords) * len(right))))
        for indices in left.split(block):
            binder = coords.index_select(-2, indices)
            distances = torch.cdist(
                binder, site, compute_mode="donot_use_mm_for_euclid_dist"
            )
            nearest = torch.minimum(nearest, distances.amin((-2, -1)))
        values.append((nearest - high).clamp_min(0))
    return torch.stack(values, dim=-1)


def _correct(coords, mask, mobile, mobile_heavy, fixed_heavy, spans, pockets) -> Tensor:
    original = coords.detach().clone().float().reshape(-1, coords.shape[-2], 3)
    valid = torch.broadcast_to(mask, coords.shape[:-1]).reshape(original.shape[:-1])

    def indices(values):
        return torch.as_tensor(values, dtype=torch.long, device=coords.device)

    fixed_anchors = indices(sorted({index for left, _, _ in spans for index in left}))
    mobile_anchors = indices(sorted({index for _, right, _ in spans for index in right}))
    moving, mobile_idx, fixed_idx = map(indices, (mobile, mobile_heavy, fixed_heavy))
    atom_indices = torch.cat((fixed_anchors, mobile_anchors, moving, fixed_idx))
    if not valid.index_select(-1, atom_indices).all():
        raise ValueError("Terminal Contact correction selected a padded atom.")

    origin = original[:, fixed_anchors].mean(dim=1, keepdim=True)
    source = original[:, mobile_anchors].mean(dim=1, keepdim=True)
    fixed = original - origin
    ligand = original - source
    fixed_heavy_coords = fixed[:, fixed_idx]
    mobile_heavy_coords = ligand[:, mobile_idx]
    fixed_local, mobile_local = _crop(fixed_heavy_coords), _crop(mobile_heavy_coords)
    restraints = [
        (fixed[:, indices(left)], ligand[:, indices(right)], high)
        for left, right, high in spans
    ]

    def violations(rotation: Tensor, shift: Tensor) -> Tensor:
        values = []
        for left, right, high in restraints:
            distances = torch.cdist(
                left[:, None],
                _apply(right, rotation, shift),
                compute_mode="donot_use_mm_for_euclid_dist",
            ).amin((-2, -1))
            values.append((distances - high).clamp_min(0))
        return torch.stack(values, dim=-1)

    quaternion, translation = _seed_poses(source - origin)
    initial_translation = translation[:, :1].clone()
    before = (
        violations(_rotation_matrix(quaternion[:, :1]), initial_translation)
        .amax(-1)
        .squeeze(1)
    )
    needs_move = before > _TOLERANCE
    if not needs_move.any():
        return coords

    old_mobile = mobile_heavy_coords[:, None] + initial_translation[..., None, :]
    before_short = _short_pairs(old_mobile, fixed_heavy_coords)
    best_quaternion, best_translation = quaternion.clone(), translation.clone()
    best_loss = torch.full_like(quaternion[..., 0], float("inf"))
    move_limit = _MAX_RMS_MOVE**2
    with torch.enable_grad():
        quaternion = quaternion.detach().requires_grad_(True)
        translation = translation.detach().requires_grad_(True)
        optimizer = torch.optim.Adam(
            [
                {"params": [quaternion], "lr": 0.035},
                {"params": [translation], "lr": 0.22},
            ]
        )
        for _ in range(75):
            rotation = _rotation_matrix(quaternion)
            violation = violations(rotation, translation)
            moved_local = _apply(mobile_local, rotation, translation)
            distance = torch.cdist(moved_local, fixed_local[:, None])
            overlap = (2.25 - distance.amin(-1)).clamp_min(0)
            motion = moved_local - (
                mobile_local[:, None] + initial_translation[..., None, :]
            )
            mean_square = motion.square().sum(-1).mean(-1)
            loss = violation.square().mean(-1) + violation.amax(-1).square()
            loss = loss + 0.25 * overlap.square().sum(-1)
            loss = loss + 0.015 * mean_square + (mean_square - move_limit).clamp_min(0)
            with torch.no_grad():
                full_motion = (
                    _apply(mobile_heavy_coords, rotation, translation) - old_mobile
                )
                improve = (loss < best_loss) & (
                    full_motion.square().sum(-1).mean(-1) <= move_limit
                )
                best_quaternion = torch.where(
                    improve[..., None], quaternion, best_quaternion
                )
                best_translation = torch.where(
                    improve[..., None], translation, best_translation
                )
                best_loss = torch.where(improve, loss, best_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            optimizer.step()

    # Check full geometry and keep the search loss order for tie breaks.
    order = best_loss.argsort(dim=-1)
    rotation = _rotation_matrix(
        best_quaternion.gather(1, order[..., None].expand(-1, -1, 4))
    )
    shift = best_translation.gather(1, order[..., None].expand(-1, -1, 3))
    maximum = violations(rotation, shift).amax(-1)
    proposed = _apply(mobile_heavy_coords, rotation, shift)
    short = _short_pairs(proposed, fixed_heavy_coords)
    displacement = (proposed - old_mobile).square().sum(-1).mean(-1)
    usable = needs_move[:, None] & (short <= before_short) & (displacement <= move_limit)
    feasible = usable & (maximum <= _TOLERANCE)
    improves = usable & (maximum < before[:, None] - 0.01)
    candidates = _apply(ligand[:, moving], rotation, shift) + origin[:, None]

    if pockets:
        pocket_indices = [
            (indices(left), indices(right), high) for left, right, high in pockets
        ]
        old_pocket = _pocket_violations(original, pocket_indices)
        protected = old_pocket <= _TOLERANCE
        rows, trials = ((feasible | improves) & protected.any(-1, keepdim=True)).nonzero(
            as_tuple=True
        )
        if len(rows):
            proposed_trial = original[rows].clone()
            proposed_trial[:, moving] = candidates[rows, trials]
            new_pocket = _pocket_violations(proposed_trial, pocket_indices)
            limit = old_pocket[rows].clamp_min(_TOLERANCE - _POCKET_ROUNDING_MARGIN)
            reject = (protected[rows] & ~(new_pocket <= limit)).any(-1)
            feasible[rows[reject], trials[reject]] = False
            improves[rows[reject], trials[reject]] = False

    use_full = feasible.any(-1)
    best_full = displacement.masked_fill(~feasible, torch.inf).argmin(-1)
    best_partial = maximum.masked_fill(~improves, torch.inf).argmin(-1)
    chosen = torch.where(use_full, best_full, best_partial)
    use_move = use_full | improves.any(-1)
    moved = candidates[torch.arange(len(original), device=coords.device), chosen]
    adjusted = original.clone()
    adjusted[:, moving] = torch.where(use_move[:, None, None], moved, original[:, moving])

    # Recenter the complex without changing its internal geometry.
    movement = (
        (adjusted - original).masked_fill(~valid[..., None], 0).sum(dim=1, keepdim=True)
    )
    movement /= valid.sum(dim=-1)[:, None, None].clamp_min(1)
    adjusted = torch.where(valid[..., None], adjusted - movement, original).to(
        coords.dtype
    )
    if pockets:
        after = _pocket_violations(adjusted.float(), pocket_indices)
        rejected = (protected & ~(after <= _TOLERANCE)).any(-1)
        adjusted = torch.where(
            rejected[:, None, None], original.to(coords.dtype), adjusted
        )
    return adjusted.reshape_as(coords)
