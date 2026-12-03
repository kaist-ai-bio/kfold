"""Score apo combinations using pre-trunk evidence, before expensive generation."""

from typing import TypedDict

import torch

from kfold.data.types.model_input import FoldingInput
from kfold.model.modules.apo_features import (
    ApoEvidence,
    make_apo_branches,
    select_apo_structure_features,
)


class ScoredApoCombinations(TypedDict):
    """Utility scores and corresponding combinations for a single input (B=1)."""

    scores: torch.Tensor  # (1, K), invalid combinations have score -inf
    branches: list[FoldingInput]
    valid: torch.Tensor  # (1, K)
    assignments: list[list[dict[int, int]]]
    context: ApoEvidence
    s_inputs: torch.Tensor  # (1, N, C)


@torch.no_grad()
def score_apo_combinations(
    model,
    f: FoldingInput,
    structure_features: dict[str, torch.Tensor],
) -> ScoredApoCombinations:
    """Score B=1 apo combinations using already encoded structure features.

    This inference-only helper reads molecular inputs and available apo features.
    It does not run encoders, folding trunk, diffusion, or confidence head,
    and never reads native structures or generated candidates. Scores are utility
    logits, not calibrated probabilities. Invalid combinations have score -inf.
    """
    if f.batch_size != 1:
        raise ValueError("Apo combination scoring currently requires batch_size=1")
    selector = model.apo_repr_mix.apo_selector

    devices = (
        [f.device.index if f.device.index is not None else torch.cuda.current_device()]
        if f.device.type == "cuda"
        else []
    )
    # Pool sampling and any feature-module dropout must not consume the caller's
    # generation RNG stream. No training-time routing is performed here.
    with torch.random.fork_rng(devices=devices):
        branches, valid, assignments = make_apo_branches(f, 3)
        s_inputs, _ = model.input_embedder(f)
        s_inputs = s_inputs.detach()
        taps = [
            model.collect_apo_features(
                branch,
                s_inputs,
                select_apo_structure_features(f, structure_features, assignments, index),
            )
            for index, branch in enumerate(branches)
        ]

        features = {
            name: torch.cat([tap[name] for tap in taps], dim=1).detach()
            for name in ("apo_single", "apo_single_mask", "apo_pair", "apo_pair_mask")
        }
        observed = features["apo_single_mask"].any(-1)
        observed |= features["apo_pair_mask"].any(-1).any(-1)
        valid = valid & observed
        context = ApoEvidence(
            apo_single=features["apo_single"],
            apo_single_mask=features["apo_single_mask"],
            apo_pair=features["apo_pair"],
            apo_pair_mask=features["apo_pair_mask"],
            valid=valid,
        )
        scores = selector(f, context, s_inputs).masked_fill(~valid, -torch.inf)
    return {
        "scores": scores,
        "branches": branches,
        "valid": valid,
        "assignments": assignments,
        "context": context,
        "s_inputs": s_inputs,
    }
