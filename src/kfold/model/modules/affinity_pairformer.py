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

"""Shared cross-pair affinity encoder and the two Ratio745 readouts."""

import math
from copy import deepcopy

import torch
from torch import Tensor, nn

from kfold.constants import ChainType
from kfold.data.types.model_input import FoldingInput
from kfold.model.modules.confidence_head import ConfidencePairSingleStack
from kfold.model.primitives import LayerNorm, LinearNoBias


def _feature_precision(tensor: Tensor) -> Tensor:
    # Match the BF16 storage and FP32 feature construction used during training.
    return tensor.to(device="cpu", dtype=torch.bfloat16).float()


def _query_positions(protein: Tensor, ligand: Tensor, distances: Tensor) -> Tensor:
    """Select the query_200 view by adding complete 10-token neighborhoods."""
    window = 10
    budget = min(200, 256 - len(ligand))
    if len(protein) < window or budget < window:
        raise ValueError("A complete protein neighborhood does not fit in query_200.")
    if not torch.isfinite(distances).all():
        raise ValueError("Nonfinite distogram distances.")

    selected = set()
    for center in torch.argsort(distances, stable=True).tolist():
        start = min(max(0, center - window // 2), len(protein) - window)
        added = set(range(start, start + window)) - selected
        if len(selected) + len(added) > budget:
            break
        selected.update(added)
    protein_crop = protein[sorted(selected)]
    return torch.cat((protein_crop, ligand)).sort().values


def construct_head_input(
    s_inputs: Tensor,
    s_lm: Tensor,
    z: Tensor,
    distogram: dict[str, Tensor],
    *,
    protein: Tensor,
    ligand: Tensor,
) -> dict[str, Tensor]:
    """Construct the inputs used by the head from one unbatched dense trunk."""
    if not len(protein) or not len(ligand):
        raise ValueError("Affinity prediction requires protein and ligand tokens.")

    logits = distogram["logits"]
    edges = distogram["bin_boundaries"].float().cpu()
    bins = logits.shape[-1]
    if bins < 2:
        raise ValueError("Affinity prediction needs at least two distance bins.")
    step = 20.0 / bins
    expected_edges = torch.linspace(2.0 + step, 22.0 - step, bins - 1)
    if edges.shape != expected_edges.shape or not torch.allclose(
        edges, expected_edges, atol=1e-5, rtol=0
    ):
        raise ValueError("Distogram bins do not match the affinity head.")
    centers = torch.linspace(2.0 + step / 2, 22.0 - step / 2, bins)
    protein, ligand = protein.to(z.device), ligand.to(z.device)
    cross = _feature_precision(logits[protein[:, None], ligand[None, :]])
    distances = (cross.softmax(-1) * centers).sum(-1).amin(-1)
    crop = _query_positions(protein.cpu(), ligand.cpu(), distances)
    ligand_mask = torch.isin(crop, ligand.cpu())
    active = ligand_mask[:, None] | ligand_mask[None, :]
    crop_device = crop.to(z.device)

    rows, cols = active.nonzero(as_tuple=True)
    pair_values = _feature_precision(
        z[crop_device[rows.to(z.device)], crop_device[cols.to(z.device)]]
    )
    crop_z = pair_values.new_zeros((len(crop), len(crop), z.shape[-1]))
    crop_z[rows, cols] = pair_values

    rows, cols = active.triu().nonzero(as_tuple=True)
    probs = _feature_precision(
        logits[crop_device[rows.to(z.device)], crop_device[cols.to(z.device)]]
    ).softmax(-1)
    summaries = torch.stack(
        (
            probs[:, centers <= 8.0].sum(-1),
            (probs * centers).sum(-1),
            -(probs * probs.clamp_min(1e-8).log()).sum(-1) / math.log(bins),
        ),
        dim=-1,
    )
    crop_distogram = summaries.new_zeros((len(crop), len(crop), 3))
    crop_distogram[rows, cols] = summaries
    crop_distogram[cols, rows] = summaries
    features = {
        "s_inputs": _feature_precision(s_inputs[crop_device])[None],
        "s_lm": _feature_precision(s_lm[crop_device])[None],
        "z": crop_z[None],
        "distogram_features": crop_distogram[None],
        "token_mask": torch.ones(1, len(crop), dtype=torch.bool),
        "protein_mask": (~ligand_mask)[None],
        "ligand_mask": ligand_mask[None],
    }
    if any(not torch.isfinite(value).all() for value in features.values()):
        raise ValueError("Nonfinite affinity head input.")
    return features


class AffinityPairformer(nn.Module):
    """Pool ligand-related pair and single representations for affinity."""

    def __init__(
        self, *, channel_s: int, channel_z: int, blocks: int, heads: int, dropout: float
    ) -> None:
        super().__init__()
        self.s_lm_to_s = nn.Sequential(
            LayerNorm(channel_s), LinearNoBias(channel_s, channel_s)
        )
        self.s_to_z_left = LinearNoBias(channel_s, channel_z)
        self.s_to_z_right = LinearNoBias(channel_s, channel_z)
        self.distogram_to_z = LinearNoBias(3, channel_z)
        self.stack = ConfidencePairSingleStack(
            channel_s=channel_s,
            channel_z=channel_z,
            num_heads=heads,
            num_blocks=blocks,
            dropout=dropout,
            kernel_backend="torch",
        )
        self.single_to_pair = LinearNoBias(channel_s, channel_z)

    def forward(
        self,
        *,
        s_inputs: Tensor,
        s_lm: Tensor,
        z: Tensor,
        distogram_features: Tensor,
        token_mask: Tensor,
        protein_mask: Tensor,
        ligand_mask: Tensor,
    ) -> Tensor:
        dtype = z.dtype
        s = self.s_lm_to_s(s_lm.to(dtype))
        z = (
            z
            + self.s_to_z_left(s_inputs.to(dtype))[:, :, None, :]
            + self.s_to_z_right(s_inputs.to(dtype))[:, None, :, :]
            + self.distogram_to_z(distogram_features.to(dtype))
        )
        protein_ligand = (protein_mask[:, :, None] & ligand_mask[:, None, :]) | (
            ligand_mask[:, :, None] & protein_mask[:, None, :]
        )
        ligand_ligand = ligand_mask[:, :, None] & ligand_mask[:, None, :]
        all_pairs = token_mask[:, :, None] & token_mask[:, None, :]
        pair_mask = all_pairs & (protein_ligand | ligand_ligand)
        z = z * pair_mask[..., None]

        for block in self.stack.blocks:
            z = block.pair_block(z, pair_mask) * pair_mask[..., None]
            pair_bias = block.linear_pair_bias(block.layernorm_z(z)).movedim(-1, -3)
            pair_bias = pair_bias.masked_fill(~pair_mask[:, None], -1e9)
            s = s + block.attention(s, None, pair_bias, token_mask)
            s = s + block.transition(s)

        diagonal = torch.eye(z.shape[1], device=z.device, dtype=torch.bool)[None]
        pool_mask = pair_mask & (protein_ligand | (ligand_ligand & ~diagonal))
        if not pool_mask.any():
            raise ValueError("An affinity input must include a protein–ligand pair.")
        pair_weight = pool_mask.to(z.dtype)
        pooled_z = (z * pair_weight[..., None]).sum(dim=(-3, -2))
        pooled_z = pooled_z / pair_weight.sum(dim=(-2, -1)).clamp_min(1)[..., None]
        single_weight = token_mask.to(s.dtype)
        pooled_s = (s * single_weight[..., None]).sum(dim=-2)
        pooled_s = pooled_s / single_weight.sum(dim=-1, keepdim=True).clamp_min(1)
        return pooled_z + self.single_to_pair(pooled_s)


class JointAffinityHead(nn.Module):
    """Predict pActivity and a binary binding logit from a shared encoder."""

    def __init__(
        self, *, channel_s: int, channel_z: int, blocks: int, heads: int, dropout: float
    ) -> None:
        super().__init__()
        # Keep the shared.base.* parameter paths in the training checkpoint.
        self.shared = nn.ModuleDict(
            {
                "base": AffinityPairformer(
                    channel_s=channel_s,
                    channel_z=channel_z,
                    blocks=blocks,
                    heads=heads,
                    dropout=dropout,
                )
            }
        )
        self.value_head = nn.Sequential(
            LayerNorm(channel_z),
            LinearNoBias(channel_z, channel_z),
            nn.GELU(),
            LinearNoBias(channel_z, channel_z),
            nn.GELU(),
            LinearNoBias(channel_z, 1, init="final"),
        )
        self.binary_head = deepcopy(self.value_head)

    def forward(self, **features: Tensor) -> dict[str, Tensor]:
        pooled = self.shared["base"](**features)
        return {
            "value": self.value_head(pooled).squeeze(-1),
            "logits": self.binary_head(pooled).squeeze(-1),
        }

    @torch.inference_mode()
    def predict(
        self,
        f_input: FoldingInput,
        s_inputs: Tensor,
        s_lm: Tensor,
        z: Tensor,
        distogram: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """Run both affinity readouts on one complex's batched trunk outputs."""
        device = f_input.device
        if f_input.batch_size != 1:
            raise ValueError("Affinity inference expects one complex.")

        valid = f_input.token.pad_mask[0].bool()
        chain = f_input.token.chain_type[0]
        asym = f_input.token.asym_id[0]
        protein_mask = valid & (chain == ChainType.PROTEIN)
        ligand_mask = valid & (chain == ChainType.LIGAND)
        if (
            not torch.equal(protein_mask | ligand_mask, valid)
            or asym[protein_mask].unique().numel() != 1
            or asym[ligand_mask].unique().numel() != 1
        ):
            raise ValueError(
                "Affinity inference requires one protein chain and one ligand."
            )
        protein = protein_mask.nonzero().flatten()
        ligand = ligand_mask.nonzero().flatten()

        features = construct_head_input(
            s_inputs[0],
            s_lm[0],
            z[0],
            {
                "logits": distogram["logits"][0],
                "bin_boundaries": distogram["bin_boundaries"],
            },
            protein=protein,
            ligand=ligand,
        )
        features = {name: value.to(device) for name, value in features.items()}
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            prediction = self(**features)
        logit = prediction["logits"].float()
        scores = {
            "p_activity": prediction["value"].float(),
            "binary_logit": logit,
            "binding_probability": logit.sigmoid(),
        }
        if not all(torch.isfinite(score).all() for score in scores.values()):
            raise ValueError("Nonfinite affinity prediction.")
        return scores
