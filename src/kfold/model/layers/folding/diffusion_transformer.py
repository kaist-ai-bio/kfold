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

"""Diffusion Transformer implementation based on Section 3.7 Algorithm 23 Diffusion
Transformer of the AlphaFold 3 paper.

NOTE
----
Below is the original Algorithm 23:
b = AttentionPairBias(a, s, bias)  # Line 2
a = b + ConditionedTransitionBlock(a, s)  # Line 3

However, its official implementation uses residual connections:
a = a + AttentionPairBias(a, s, bias)
a = a + ConditionedTransitionBlock(a, s)

See https://github.com/google-deepmind/alphafold3/blob/f3e86f27dfac16559d16f470bb2f9323eb357f1f/src/alphafold3/model/network/diffusion_transformer.py#L209-L226
"""

import dataclasses
from functools import partial

import torch
import torch.nn as nn

from kfold.model.primitives import AdaLN, LayerNorm, Linear, LinearNoBias, SwiGLU
from kfold.model.primitives.utils import add, permute_final_dims
from kfold.utils.checkpointing import checkpoint_blocks

from .attention_pair_bias import CrossAttentionPairBias, SelfAttentionPairBias
from .utils import AtomWindowIndex, build_atom_to_qk_fn


@dataclasses.dataclass
class LocalAttentionCache:
    """Precomputed time-independent tensors for a LocalTransformerStack."""

    to_qk: AtomWindowIndex
    s_qk: tuple[torch.Tensor, torch.Tensor]
    pair_bias: torch.Tensor  # [Nblock, ..., W, H, Lq, Lk], mask-folded


class ConditionedTransitionBlock(nn.Module):
    """Conditioned Transition Block
    Section 3.7 Algorithm 25 Conditioned Transition Block
    """

    def __init__(self, channel_a: int, channel_s: int, expansion_factor: int = 2):
        """Initialize the conditioned transition block.

        Parameters
        ----------
        channel_a : int
            The atom/token dimension.
        channel_s : int
            The single conditioning dimension.
        expansion_factor : int, optional
            The expansion factor, by default 2

        """
        super().__init__()
        self.adaln = AdaLN(channel_a, channel_s)

        model_dim = int(channel_a * expansion_factor)  # Line 2
        self.swiglu = SwiGLU(channel_a, model_dim)

        self.linear_g = Linear(channel_s, channel_a, init="gating_closed")
        self.linear_out = LinearNoBias(model_dim, channel_a, init="default")
        self.sigmoid = nn.Sigmoid()

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """See Section 3.7 Algorithm 25 Conditioned Transition Block"""
        # Line 1
        a = self.adaln(a, s)
        # Line 2
        b = self.swiglu(a)
        # Line 3
        a = self.sigmoid(self.linear_g(s)) * self.linear_out(b)
        return a


# ============================================================
# Global attention transformer (token-level)
# ============================================================
class GlobalTransformerStack(torch.nn.Module):
    """Global Attention Diffusion Transformer Stack.
    Section 3.7 Algorithm 23 Diffusion Transformer [Line 1,4]
    """

    def __init__(
        self,
        channel_a: int,
        channel_s: int,
        channel_z: int,
        num_heads: int,
        num_blocks: int,
        blocks_per_ckpt: int | None = None,
        kernel_backend: str = "torch",
    ):
        """Initialize the diffusion transformer.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_s : int
            The single conditioning dimension.
        channel_z : int
            The pair representation dimension.
        num_heads : int
            The number of heads.
        num_blocks : int
            The number of blocks.
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint
        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.layernorm_z = LayerNorm(channel_z, create_offset=False)
        self.blocks = nn.ModuleList(
            [
                GlobalTransformerBlock(
                    channel_a,
                    channel_s,
                    channel_z,
                    num_heads,
                    kernel_backend=self.kernel_backend,
                )
                for _ in range(num_blocks)
            ]
        )
        self.blocks_per_ckpt: int | None = blocks_per_ckpt

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
    ):
        """See Section 3.7 Algorithm 23 Diffusion Transformer

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        s : torch.Tensor
            The single conditioning tensor (*, L, c_s)
        z : torch.Tensor
            The pair representation tensor (*, L, L, c_z)
        mask : torch.Tensor
            The attention mask tensor (*, L)
        """
        z = self.layernorm_z(z)

        # Line 1, 4
        blocks = [
            partial(
                b,
                s=s,
                z=z,
                mask=mask,
            )
            for b in self.blocks
        ]
        a = checkpoint_blocks(
            blocks,
            args=(a,),
            blocks_per_ckpt=self.blocks_per_ckpt,
            use_reentrant=False,
        )[0]
        return a


class GlobalTransformerBlock(nn.Module):
    """Global Attention Diffusion Transformer Block.
    Section 3.7 Algorithm 23 Diffusion Transformer [Line 2-3]
    """

    def __init__(
        self,
        channel_a: int,
        channel_s: int,
        channel_z: int,
        num_heads: int,
        kernel_backend: str = "torch",
    ):
        """Initialize the diffusion transformer block.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_s : int
            The single conditioning dimension.
        channel_z : int
            The pair representation dimension.
        num_heads : int
            The number of heads.
        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.linear_z_to_bias = LinearNoBias(channel_z, num_heads, init="default")
        self.attention = SelfAttentionPairBias(
            channel_a,
            num_heads,
            channel_s,
            call_site="diffusion_global",
            kernel_backend="sdpa",
        )
        self.transition = ConditionedTransitionBlock(channel_a, channel_s)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """See Section 3.7 Algorithm 23 Diffusion Transformer

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        s : torch.Tensor
            The single conditioning tensor (*, L, c_s)
        z : torch.Tensor
            The pair representation tensor (*, L, L, c_z)
        mask : torch.Tensor
            The attention mask tensor (*, L)

        Returns
        -------
        a : torch.Tensor
            The output single representation tensor (*, L, c_a)
        """
        _add = partial(add, inplace=not self.training and not torch.is_grad_enabled())

        # Line 2
        pair_bias = self.linear_z_to_bias(z)  # [*, L, L, H]
        pair_bias = permute_final_dims(pair_bias, (0, 3, 1, 2))  # [*, H, L, L]
        a = _add(
            a,
            self.attention(
                a,
                s,
                pair_bias,
                mask,
            ),
        )
        # Line 3
        a = _add(a, self.transition(a, s))
        return a


# Cached versions of the global transformer
class CachedGlobalTransformerStack(nn.Module):
    """Global Attention Diffusion Transformer Stack."""

    def __init__(
        self,
        channel_a: int,
        channel_s: int,
        num_heads: int,
        num_blocks: int,
        blocks_per_ckpt: int | None = None,
        kernel_backend: str = "torch",
    ):
        """Initialize the diffusion transformer.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_s : int
            The single conditioning dimension.
        num_heads : int
            The number of heads.
        num_blocks : int
            The number of blocks.
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint
        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.blocks = nn.ModuleList(
            [
                CachedGlobalTransformerBlock(
                    channel_a,
                    channel_s,
                    num_heads,
                    kernel_backend=self.kernel_backend,
                )
                for _ in range(num_blocks)
            ]
        )
        self.blocks_per_ckpt: int | None = blocks_per_ckpt

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        pair_bias: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        """Cached version of the global transformer stack forward pass.

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        s : torch.Tensor
            The single conditioning tensor (*, L, c_s)
        pair_bias : torch.Tensor
            The pair bias tensor (Nblock, *, H, L, L)
        mask : torch.Tensor | None
            The attention mask tensor (*, L).
        """
        if not torch.is_grad_enabled() or self.blocks_per_ckpt is None:
            for i, block in enumerate(self.blocks):
                a = block(a, s, pair_bias[i], mask)
            return a

        blocks = [
            partial(
                b,
                s=s,
                mask=mask,
            )
            for b in self.blocks
        ]
        a = checkpoint_blocks(
            blocks,
            args=(a,),
            layer_args={"pair_bias": pair_bias},
            blocks_per_ckpt=self.blocks_per_ckpt,
            use_reentrant=False,
        )[0]
        return a


class CachedGlobalTransformerBlock(nn.Module):
    """Global Attention Diffusion Transformer Block."""

    def __init__(
        self,
        channel_a: int,
        channel_s: int,
        num_heads: int,
        kernel_backend: str = "torch",
    ):
        """Initialize the diffusion transformer block.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_s : int
            The single conditioning dimension.
        channel_z : int
            The pair representation dimension.
        num_heads : int
            The number of heads.
        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.attention = SelfAttentionPairBias(
            channel_a,
            num_heads,
            channel_s,
            call_site="diffusion_global",
            kernel_backend="sdpa",
        )
        self.transition = ConditionedTransitionBlock(channel_a, channel_s)

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        pair_bias: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Cached version of the global transformer block forward pass.

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        s : torch.Tensor
            The single conditioning tensor (*, L, c_s)
        pair_bias : torch.Tensor
            The pair bias tensor (*, H, L, L)
        mask : torch.Tensor | None
            The attention mask tensor (*, L).

        Returns
        -------
        a : torch.Tensor
            The output single representation tensor (*, L, c_a)
        """
        _add = partial(add, inplace=not self.training and not torch.is_grad_enabled())

        # Line 2
        a_update = self.attention(
            a,
            s,
            pair_bias,
            mask,
        )
        a = _add(a, a_update)
        # Line 3
        a = _add(a, self.transition(a, s))
        return a


# ============================================================
# Local attention transformer (atom-level)
# ============================================================
class LocalTransformerStack(nn.Module):
    """Diffusion Transformer Stack with Local Attention.
    Section 3.7 Algorithm 7 Atom Transformer
    Section 3.7 Algorithm 23 Diffusion Transformer [Line 1,4]
    """

    def __init__(
        self,
        channel_a: int,
        channel_s: int,
        channel_z: int,
        num_heads: int,
        num_blocks: int,
        kernel_backend: str = "torch",
    ):
        """Initialize the diffusion transformer.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_s : int
            The single conditioning dimension.
        channel_z : int
            The pair representation dimension.
        num_heads : int
            The number of heads.
        num_blocks : int
            The number of blocks.
        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.layernorm_z = LayerNorm(channel_z, create_offset=False)
        self.blocks = nn.ModuleList(
            [
                LocalTransformerBlock(
                    channel_a,
                    channel_s,
                    channel_z,
                    num_heads,
                    kernel_backend=self.kernel_backend,
                )
                for _ in range(num_blocks)
            ]
        )

    def prepare_pair_bias(
        self,
        z: torch.Tensor,
        mask_k: torch.Tensor,
    ) -> torch.Tensor:
        """Project atom pair features into mask-folded per-block attention bias."""
        z_ln = self.layernorm_z(z)
        inv_mask = ~mask_k.bool()[..., None, None, :]
        biases = []
        for block in self.blocks:
            pb = permute_final_dims(block.linear_z_to_bias(z_ln), (0, 3, 1, 2))
            biases.append(pb.masked_fill(inv_mask, -block.attention.inf))
        return torch.stack(biases, dim=0).contiguous()

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """See Section 3.7 Algorithm 23 Diffusion Transformer

        Parameters
        ----------
        a : torch.Tensor
            The single representation tensor (*, L, c_a)
        s : torch.Tensor
            The single conditioning tensor (*, L, c_s)
        z : torch.Tensor
            The pair conditioning tensor (*, Lq, Lk, c_z)
        mask : torch.Tensor
            The attention mask tensor (*, L)

        Returns
        -------
        a : torch.Tensor
            The output single representation tensor (*, L, c_a)
        """
        # Create windowed q/k for local attention
        to_qk = build_atom_to_qk_fn(a.shape[-2], a.device)
        s_q, s_k = to_qk(s, -2)  # [*, W, Lq/Lk, c_s]
        _, mask_k = to_qk(mask, -1)  # [*, W, Lk]

        # Layer norm the pair representation
        z = self.layernorm_z(z)

        for block in self.blocks:
            a_q, a_k = to_qk(a, -2)  # [*, W, Lq/Lk, c_a]
            a_q = block(
                a_q,
                a_k,
                s_q,
                s_k,
                z,
                mask_k,
            )  # [*, W, Lq, c_a]
            a = a_q.flatten(-3, -2)  # [*, L, c_a]
        return a

    def forward_cached(self, a: torch.Tensor, cache: LocalAttentionCache) -> torch.Tensor:
        """Run local attention using precomputed window index, conditioning, and bias."""
        to_qk = cache.to_qk
        s_q, s_k = cache.s_qk
        for i, block in enumerate(self.blocks):
            a_q, a_k = to_qk(a, -2)  # [*, W, Lq/Lk, c_a]
            a_q = block.forward_cached(a_q, a_k, s_q, s_k, cache.pair_bias[i])
            a = a_q.flatten(-3, -2)  # [*, L, c_a]
        return a


class LocalTransformerBlock(nn.Module):
    """Diffusion Transformer Block with Local Attention.
    Section 3.7 Algorithm 7 Atom Transformer
    Section 3.7 Algorithm 23 Diffusion Transformer [Line 2-3]
    """

    def __init__(
        self,
        channel_a: int,
        channel_s: int,
        channel_z: int,
        num_heads: int,
        kernel_backend: str = "torch",
    ):
        """Initialize the diffusion transformer block.

        Parameters
        ----------
        channel_a : int
            The single representation dimension.
        channel_s : int
            The single conditioning dimension.
        channel_z : int
            The pairwise dimension.
        heads : int
            The number of heads.
        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.linear_z_to_bias = LinearNoBias(channel_z, num_heads, init="default")
        self.attention = CrossAttentionPairBias(
            channel_a,
            num_heads,
            channel_s,
            kernel_backend="sdpa",
        )
        self.transition = ConditionedTransitionBlock(channel_a, channel_s)

    def forward(
        self,
        a_q: torch.Tensor,
        a_k: torch.Tensor,
        s_q: torch.Tensor,
        s_k: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """See Section 3.7 Algorithm 23 Diffusion Transformer

        Parameters
        ----------
        a_q : torch.Tensor
            The query single representation tensor (*, Lq, c_a)
        a_k : torch.Tensor
            The key single representation tensor (*, Lk, c_a)
        s_q : torch.Tensor
            The single conditioning tensor (*, Lq, c_s)
        s_k : torch.Tensor
            The key single conditioning tensor (*, Lk, c_s)
        z : torch.Tensor
            The pair representation tensor (*, Lq, Lk, c_z)
        mask : torch.Tensor
            The attention mask tensor (*, Lk)

        Returns
        -------
        a_q : torch.Tensor
            The output single representation tensor (*, Lq, c_a)
        """
        _add = partial(add, inplace=not self.training and not torch.is_grad_enabled())

        # Line 2
        pair_bias = self.linear_z_to_bias(z)  # [*, Lq, Lk, H]
        pair_bias = permute_final_dims(pair_bias, (0, 3, 1, 2))
        attention_update = self.attention(
            a_q,
            a_k,
            s_q,
            s_k,
            pair_bias,
            mask,
        )
        a_q = _add(a_q, attention_update)
        # Line 3
        a_q = _add(a_q, self.transition(a_q, s_q))
        return a_q

    def forward_cached(
        self,
        a_q: torch.Tensor,
        a_k: torch.Tensor,
        s_q: torch.Tensor,
        s_k: torch.Tensor,
        pair_bias: torch.Tensor,
    ) -> torch.Tensor:
        """Run one local transformer block with precomputed mask-folded pair bias."""
        _add = partial(add, inplace=not self.training and not torch.is_grad_enabled())
        a_q = _add(a_q, self.attention(a_q, a_k, s_q, s_k, pair_bias, mask=None))
        a_q = _add(a_q, self.transition(a_q, s_q))
        return a_q
