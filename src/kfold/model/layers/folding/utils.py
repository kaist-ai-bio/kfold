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

import dataclasses
from typing import TypeVar

import torch

_T = TypeVar("_T")


# === Atom-Token mapping functions === #
def broadcast_tokens_to_atoms(x: torch.Tensor, token_index: torch.Tensor) -> torch.Tensor:
    """Broadcast token features to atom features.

    Parameters
    ----------
    x: torch.Tensor
        Token features of shape (*, Ntoken) or (*, Ntoken, D)
    token_index: torch.Tensor
        Tensor of shape (*, Natom) mapping each atom to a token index.

    Returns
    -------
    x_atom: torch.Tensor
        Atom features of shape (*, Natom, D)
    """
    if x.ndim == token_index.ndim:
        return broadcast_tokens_to_atoms(x.unsqueeze(-1), token_index).squeeze(-1)

    # Expand indices to match the input dimensions.
    gather_shape = list(x.shape)
    gather_shape[-2] = token_index.shape[-1]  # Natom
    index_expanded = token_index.unsqueeze(-1).expand(*gather_shape)  # [*, Natom, D]

    # Gather token features for each atom based on the token index.
    out = torch.gather(x, dim=-2, index=index_expanded)  # [*, Natom, D]
    return out


def aggregate_atoms_to_tokens(
    x: torch.Tensor,
    token_index: torch.Tensor,
    mask: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Aggregate atom features to token features. (mean pooling)

    Parameters
    ----------
    x: torch.Tensor
        Atom features of shape (*, Natom, D)
    token_index: torch.Tensor
        Tensor of shape (*, Natom) mapping each atom to a token index.
    mask: torch.Tensor
        Tensor of shape (*, Natom) indicating valid atoms.
    num_tokens: int
        The number of tokens.

    Returns
    -------
    x_token: torch.Tensor
        Token features of shape (*, Ntoken, D)
    """
    # Prepare indices
    index = torch.where(mask, token_index, num_tokens)
    index_expanded = index.unsqueeze(-1).expand(*x.shape)

    # Prepare an output tensor with an extra slot for padding atoms
    out_shape = list(x.shape)
    out_shape[-2] = num_tokens + 1  # Add an extra slot for padding atoms

    # Scatter reduce atom features to token features
    with torch.autocast(x.device.type, enabled=False):
        out = torch.zeros(
            *out_shape, dtype=torch.float32, device=x.device
        ).scatter_reduce_(
            dim=-2, index=index_expanded, src=x.float(), reduce="mean", include_self=False
        )  # [*, Ntoken+1, D]

    # Remove the extra slot for padding atoms
    out = out[..., :num_tokens, :]
    return out.to(x.dtype).contiguous()


# === Local Attention Indexing === #
@dataclasses.dataclass(frozen=True)
class AtomWindowIndex:
    """Reusable window-based local attention index for atom sequences."""

    W: int
    gather_indices: torch.Tensor  # [W * 128]
    pad_mask: torch.Tensor  # [W, 128]

    def __call__(self, x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Split x into query windows [*, W, 32, *] and key windows [*, W, 128, *]."""
        dim = dim % x.ndim
        x_q = x.unflatten(dim, sizes=(self.W, 32))
        x_k = x.index_select(dim, self.gather_indices).unflatten(dim, sizes=(self.W, 128))
        mask_shape = [1] * x_k.ndim
        mask_shape[dim] = self.W
        mask_shape[dim + 1] = 128
        x_k = x_k.masked_fill(self.pad_mask.view(*mask_shape), 0)
        return x_q, x_k


def build_atom_to_qk_fn(length: int, device: str | torch.device) -> AtomWindowIndex:
    """Build indices for window-based local attention from atoms to query windows.

    Parameters
    ----------
    length: int
        The sequence length (number of atoms).
    device: str | torch.device
        The device on which to create the index tensors.

    Returns
    -------
    AtomWindowIndex
        Callable window indexer that splits an input tensor along a given
        dimension into query and key windows.
    """
    Lq, Lk = 32, 128  # noqa
    if length % 32 != 0:
        raise ValueError("Length must be divisible by 32")

    W: int = length // 32
    half_block_size = 16
    num_half_blocks = 2 * W
    h = 8  # 128 // 16

    # Block Logic
    start_offset = -(h // 2) + 1
    block_offsets = torch.arange(h, device=device) + start_offset
    window_starts = torch.arange(W, device=device).unsqueeze(-1) * 2
    block_indices = window_starts + block_offsets  # [W, h]

    # Pad mask for out-of-bounds
    pad_mask = (block_indices < 0) | (block_indices >= num_half_blocks)
    # [W, h] -> [W, Lk]
    pad_mask = pad_mask.repeat_interleave(half_block_size, dim=-1)

    # Clamp block indices to valid range
    block_indices = block_indices.clamp(min=0, max=num_half_blocks - 1)

    # Expand block indices to atom indices
    atom_offsets = torch.arange(half_block_size, device=device)

    # Broadcasting to construct full [W * Lk] flat index tensor
    gather_indices = (
        block_indices[..., None] * half_block_size + atom_offsets[None, None, ...]
    ).reshape(-1)

    return AtomWindowIndex(W=W, gather_indices=gather_indices, pad_mask=pad_mask)
