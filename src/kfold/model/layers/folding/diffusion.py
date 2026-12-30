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

"""Section 3.7 Diffusion Module in the AF3 paper."""

import dataclasses
from functools import partial

import torch
import torch.nn as nn

from kfold.data.types.model_input import FoldingInput
from kfold.model.primitives import LayerNorm, LinearNoBias
from kfold.model.primitives.utils import add

from .atom_transformer import AtomAttentionDecoder, AtomAttentionEncoder, AtomEmbedder
from .diffusion_transformer import CachedGlobalTransformerStack, LocalAttentionCache
from .embeddings import FourierEmbedding, RelativePositionEncoding
from .transition import Transition
from .utils import build_atom_to_qk_fn


@dataclasses.dataclass
class DiffusionCache:
    """Time-independent tensors reused across all steps of one diffusion rollout."""

    s_proj: torch.Tensor  # [B, Lt, c_s]
    pair_bias: torch.Tensor  # [Nblock, B, 1, H, Lt, Lt], mask-folded
    q: torch.Tensor  # [B, 1, La, c_atom]
    atom_mask: torch.Tensor  # [B, 1, La]
    token_index: torch.Tensor  # [B, 1, La]
    num_tokens: int
    enc_cache: LocalAttentionCache
    endpoint_enc_cache: LocalAttentionCache
    dec_cache: LocalAttentionCache


# === Diffusion Conditioning Layers === #
"""Diffusion conditioning layer.

NOTE(Seonghwan Seo):
According to AlphaFold3 paper, s is time-dependent single representation,
while z is time-independent pair representation.

For model efficiency, I separate the diffusion conditioning into two classes,
PairConditioning and SingleConditioning, which can be called separately in the
diffusion module. The PairConditioning can be pre-computed before the diffusion
steps, while the SingleConditioning needs to be computed at each diffusion step.
"""


class PairConditioning(nn.Module):
    """Diffusion conditioning layer for pair representations.
    See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.
    """

    def __init__(self, channel_z: int = 256):
        """Initialize the single conditioning layer.

        Parameters
        ----------
        channel_z : int
            The pair representation dimension, by default 128.
        """
        super().__init__()
        # Pair representation conditioning
        self.rel_pos_encoding = RelativePositionEncoding(32, 2)
        rel_pos_dim = self.rel_pos_encoding.dimension

        in_channel = channel_z + rel_pos_dim
        self.layernorm = LayerNorm(in_channel, create_offset=False)
        self.linear = LinearNoBias(in_channel, channel_z, init="default", precision=32)
        self.transitions = nn.ModuleList(
            [Transition(channel_z, expansion_factor=2) for _ in range(2)]
        )

    def forward(self, f_input: FoldingInput, z: torch.Tensor) -> torch.Tensor:
        """See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.

        Parameters
        ----------
        f_input : FoldingInput
            The folding input.
        z : torch.Tensor
            Tensor of shape (B, Lt, Lt, c_z) containing trunk pair embeddings.

        Returns
        -------
        z : torch.Tensor
            Tensor of shape (B, Lt, Lt, c_z) containing conditioned pair embeddings.
        """
        _add = partial(add, inplace=not self.training)

        z = z.float()
        rel_pos_feats = self.rel_pos_encoding(f_input, z.dtype)
        z = torch.cat((z, rel_pos_feats), dim=-1)
        z = self.linear(self.layernorm(z))  # [B, Lt, Lt, c_z]
        for transition in self.transitions:
            z = _add(z, transition(z))

        return z


class SingleConditioning(nn.Module):
    """Diffusion conditioning layer for single representations.
    See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.
    """

    def __init__(self, channel_s: int = 384, dim_fourier: int = 256):
        """Initialize the single conditioning layer.

        Parameters
        ----------
        channel_s : int
            The single representation dimension, by default 384.
        dim_fourier : int
            The fourier embeddings dimension, by default 256.
        """
        super().__init__()
        self.fourier_embed = FourierEmbedding(dim_fourier)
        self.layernorm_fourier = LayerNorm(dim_fourier, create_offset=False)
        self.linear_fourier = LinearNoBias(
            dim_fourier, channel_s, init="default", precision=32
        )
        self.linear = LinearNoBias(channel_s, channel_s, init="default", precision=32)
        self.transitions = nn.ModuleList(
            [Transition(channel_s, expansion_factor=2) for _ in range(2)]
        )

    def project_single(self, s_inputs: torch.Tensor) -> torch.Tensor:
        """Project time-independent input single representations."""
        return self.linear(s_inputs)  # [B, Lt, c_s]

    def embed_noise(self, c_noise: torch.Tensor) -> torch.Tensor:
        """Embed diffusion noise levels into conditioning space."""
        fourier_embed = self.fourier_embed(c_noise.float())  # [B, N, d_fourier]
        return self.linear_fourier(self.layernorm_fourier(fourier_embed))  # [B, N, c_s]

    def apply_transitions(
        self, s_proj: torch.Tensor, fourier_embed: torch.Tensor
    ) -> torch.Tensor:
        """Combine projected single features with noise embeddings and transitions."""
        _add = partial(add, inplace=not self.training and not torch.is_grad_enabled())
        s = s_proj[:, None, :, :] + fourier_embed[:, :, None, :]  # [B, N, Lt, c_s]
        for transition in self.transitions:
            s = _add(s, transition(s))
        return s.to(torch.float32)

    def forward(self, s_inputs: torch.Tensor, c_noise: torch.Tensor) -> torch.Tensor:
        """See Section 3.7 Algorithm 21 Diffusion Conditioning in the AF3 paper.

        Parameters
        ----------
        s_inputs : torch.Tensor
            Tensor of shape (B, Lt, c_s) containing input single embeddings.
        c_noise : torch.Tensor
            Tensor of shape (B, N) containing diffusion noise level (or sigma).
            c_noise = 1/4 log(t_hat / sigma_data) (See Algorithm.)

        Returns
        -------
        s : torch.Tensor
            Tensor of shape (B, N, Lt, c_s) containing conditioned single embeddings.
        """
        return self.apply_transitions(
            self.project_single(s_inputs), self.embed_noise(c_noise)
        )


# === Main Diffusion Score Model === #
class DiffusionStack(nn.Module):
    """AF3 Diffusion module
    Section 3.7 Algorithm 20: Diffusion Module in the AF3 paper.
    """

    def __init__(
        self,
        channel_a: int = 768,
        channel_s: int = 384,
        channel_z: int = 256,
        channel_atom: int = 128,
        channel_atompair: int = 16,
        channel_coords: int = 6,
        atom_encoder_blocks: int = 3,
        atom_encoder_heads: int = 4,
        token_transformer_blocks: int = 24,
        token_transformer_heads: int = 16,
        atom_decoder_blocks: int = 3,
        atom_decoder_heads: int = 4,
        blocks_per_ckpt: int | None = None,
        ckpt_atom_stack: bool = False,
        kernel_backend: str = "torch",
    ) -> None:
        """Initialize the diffusion module.

        Parameters
        ----------
        channel_a : int
            The token representation dimension.
        channel_s : int
            The single representation dimension.
        channel_z : int
            The pair representation dimension.
        channel_atom : int
            The atom single representation dimension.
        channel_atompair : int
            The atom pair representation dimension.
        channel_coords : int
            The ECSI coordinates dimension, by default 6 for [r_t, r_T].
        atom_encoder_blocks : int, optional
            The number of blocks in the atom encoder, by default 3.
        atom_encoder_heads : int, optional
            The number of heads in the atom encoder, by default 4.
        token_transformer_blocks : int, optional
            The number of blocks in the token transformer, by default 24.
        token_transformer_heads : int, optional
            The number of heads in the token transformer, by default 16.
        atom_decoder_blocks : int, optional
            The number of blocks in the atom decoder, by default 3.
        atom_decoder_heads : int, optional
            The number of heads in the atom decoder, by default 4.
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint for gradient checkpointing,
            by default None.
        ckpt_atom_stack : bool, optional
            Whether to checkpoint each complete atom transformer stack.

        """
        super().__init__()
        self.kernel_backend = kernel_backend
        self.channel_s: int = channel_s
        self.channel_z: int = channel_z
        self.channel_atom: int = channel_atom
        self.channel_atompair: int = channel_atompair
        self.channel_coords: int = channel_coords
        self.atom_encoder_blocks: int = atom_encoder_blocks
        self.atom_encoder_heads: int = atom_encoder_heads
        self.token_transformer_blocks: int = token_transformer_blocks
        self.token_transformer_heads: int = token_transformer_heads
        self.atom_decoder_blocks: int = atom_decoder_blocks
        self.atom_decoder_heads: int = atom_decoder_heads

        # === Diffusion conditioning === #
        self.pair_conditioning = PairConditioning(channel_z)
        self.single_conditioning = SingleConditioning(channel_s, dim_fourier=256)

        # === Local atom-level attention encoder === #
        self.atom_embedder = AtomEmbedder(
            channel_z=channel_z,
            channel_atom=channel_atom,
            channel_atompair=channel_atompair,
            use_structure=True,
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            channel_atom=channel_atom,
            channel_atompair=channel_atompair,
            channel_token=channel_a,
            channel_coords=3,
            num_blocks=atom_encoder_blocks,
            num_heads=atom_encoder_heads,
            use_structure=True,
            ckpt_atom_stack=ckpt_atom_stack,
            kernel_backend=self.kernel_backend,
        )
        self.endpoint_atom_attention_encoder = AtomAttentionEncoder(
            channel_atom=channel_atom,
            channel_atompair=channel_atompair,
            channel_token=channel_a,
            channel_coords=3,
            num_blocks=atom_encoder_blocks,
            num_heads=atom_encoder_heads,
            use_structure=True,
            ckpt_atom_stack=ckpt_atom_stack,
            kernel_backend=self.kernel_backend,
        )
        self.layernorm_a_t = LayerNorm(channel_a, create_offset=False)
        self.layernorm_a_endpoint = LayerNorm(channel_a, create_offset=False)
        self.endpoint_fusion = LinearNoBias(
            channel_a * 2,
            channel_a,
            init="final",
            precision=32,
        )

        # === Full token-level attention === #
        self.layernorm_s = LayerNorm(channel_s, create_offset=False)
        self.linear_s_to_a = LinearNoBias(
            channel_s, channel_a, init="final", precision=32
        )
        self.layernorm_z = LayerNorm(channel_z, create_offset=False)
        self.linear_z_to_bias = LinearNoBias(
            channel_z, token_transformer_blocks * token_transformer_heads, precision=32
        )

        self.token_transformer = CachedGlobalTransformerStack(
            channel_a=channel_a,
            channel_s=channel_s,
            num_blocks=token_transformer_blocks,
            num_heads=token_transformer_heads,
            blocks_per_ckpt=blocks_per_ckpt,
            kernel_backend=self.kernel_backend,
        )

        self.layernorm_a = LayerNorm(channel_a, create_offset=False)

        # === Local token-level attention decoder === #
        self.atom_attention_decoder = AtomAttentionDecoder(
            channel_a=channel_a,
            channel_atom=channel_atom,
            channel_atompair=channel_atompair,
            num_blocks=atom_decoder_blocks,
            num_heads=atom_decoder_heads,
            ckpt_atom_stack=ckpt_atom_stack,
            kernel_backend=self.kernel_backend,
        )

    # === Main forward function for training === #
    def forward(
        self,
        f_input: FoldingInput,
        r_noisy: torch.Tensor,
        c_noise: torch.Tensor,
        s_inputs: torch.Tensor,
        z: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Training forward pass of the AF3 diffusion module
        See Section 3.7 Algorithm 20: Diffusion Module in the AF3 paper.

        Parameters
        ----------
        f_input : FoldingInput
            The folding input.
        r_noisy: torch.Tensor
            The noisy atom positions, shape [B, N, La, 3],
            where N is number of diffusion samples and La is number of atoms.
        c_noise: torch.Tensor
            The diffusion noise level (or sigmas), shape [B, N].
        s_inputs: torch.Tensor
            The input single representation, shape [B, Lt, c_s].
        z: torch.Tensor
            The trunk pair representation, shape [B, Lt, Lt, c_z].
        atom_mask: torch.Tensor | None
            Atoms the coordinate stack may attend to and pool from, shape [B, La].
            Defaults to `f_input.atom.pad_mask`. A caller may narrow it to hide
            atoms whose coordinates are undefined; the reference-conformer features
            built by `get_atom_embeddings` still cover the full `pad_mask`.

        Returns
        -------
        r_update : torch.Tensor
            The scaled updated atom positions, shape [B, N, La, 3].
        """
        token_index = f_input.atom.token_index  # [B, La]
        if atom_mask is None:
            atom_mask = f_input.atom.pad_mask  # [B, La]
        token_mask = f_input.token.pad_mask  # [B, Lt]

        s = self.single_conditioning(s_inputs, c_noise)  # [B, N, Lt, c_s]
        z = self.pair_conditioning(f_input, z)  # [B, Lt, Lt, c_z]
        q, c, p = self.atom_embedder(f_input, z)
        pair_bias = self.get_pair_bias(z, token_mask)  # [Nblock, B, 1, H, Lt, Lt]

        q = q.unsqueeze(-3)  # [B, 1, La, c_atom]
        c = c.unsqueeze(-3)  # [B, 1, La, c_atom]
        p = p.unsqueeze(-5)  # [B, 1, W, Lq, Lk, c_atompair]
        atom_mask_u = atom_mask.unsqueeze(-2)  # [B, 1, La]
        token_index_u = token_index.unsqueeze(-2)  # [B, 1, La]
        num_tokens = token_mask.shape[-1]

        r_noisy = r_noisy * atom_mask_u[..., None]
        r_t, r_T = r_noisy[..., :3], r_noisy[..., 3:]
        a, q_skip, c_skip, p_skip = self.atom_attention_encoder(
            q,
            c,
            p,
            token_index=token_index_u,
            mask=atom_mask_u,
            num_tokens=num_tokens,
            r_noisy=r_t,
        )
        a_endpoint, _, _, _ = self.endpoint_atom_attention_encoder(
            q,
            c,
            p,
            token_index=token_index_u,
            mask=atom_mask_u,
            num_tokens=num_tokens,
            r_noisy=r_T,
        )
        a = self.endpoint_fusion(
            torch.cat(
                (self.layernorm_a_t(a), self.layernorm_a_endpoint(a_endpoint)),
                dim=-1,
            )
        )
        del q, c, p, r_noisy

        a = a.float()
        a = a + self.linear_s_to_a(self.layernorm_s(s))
        a = self.token_transformer(a, s, pair_bias, mask=None)
        a = self.layernorm_a(a)

        r_update = self.atom_attention_decoder(
            a,
            q_skip,
            c_skip,
            p_skip,
            token_index=token_index_u,
            mask=atom_mask_u,
        )
        return r_update * atom_mask_u[..., None]

    # === Inference rollout cache and cached step === #
    def get_pair_bias(self, z: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """Compute mask-folded token pair bias in [Nblock, B, 1, H, Lt, Lt] layout."""
        B, L, _, _ = z.shape
        N, H = self.token_transformer_blocks, self.token_transformer_heads
        pair_bias = self.linear_z_to_bias(self.layernorm_z(z)).view(B, 1, L, L, N, H)
        pair_bias = pair_bias.permute(4, 0, 1, 5, 2, 3).contiguous().to(torch.float32)
        inf = self.token_transformer.blocks[0].attention.inf
        return pair_bias.masked_fill(
            ~token_mask.bool()[None, :, None, None, None, :], -inf
        )

    def build_rollout_cache(
        self,
        f_input: FoldingInput,
        s_inputs: torch.Tensor,
        z: torch.Tensor,
    ) -> DiffusionCache:
        """Precompute time-independent diffusion tensors for one inference rollout."""
        s_proj = self.single_conditioning.project_single(s_inputs)
        z_cond = self.pair_conditioning(f_input, z)
        token_mask = f_input.token.pad_mask  # [B, Lt]
        pair_bias = self.get_pair_bias(z_cond, token_mask)

        q, c, p = self.atom_embedder(f_input, z_cond)
        del z_cond

        q = q.unsqueeze(-3)  # [B, 1, La, c_atom]
        c = c.unsqueeze(-3)  # [B, 1, La, c_atom]
        p = p.unsqueeze(-5)  # [B, 1, W, Lq, Lk, c_atompair]
        atom_mask = f_input.atom.pad_mask.unsqueeze(-2)  # [B, 1, La]
        token_index = f_input.atom.token_index.unsqueeze(-2)  # [B, 1, La]
        num_tokens = token_mask.shape[-1]

        to_qk = build_atom_to_qk_fn(f_input.num_atoms, q.device)
        c_qk = to_qk(c, -2)
        _, mask_k = to_qk(atom_mask, -1)

        enc_cache = LocalAttentionCache(
            to_qk=to_qk,
            s_qk=c_qk,
            pair_bias=self.atom_attention_encoder.transformer.prepare_pair_bias(
                p, mask_k
            ),
        )
        endpoint_enc_cache = LocalAttentionCache(
            to_qk=to_qk,
            s_qk=c_qk,
            pair_bias=self.endpoint_atom_attention_encoder.transformer.prepare_pair_bias(
                p, mask_k
            ),
        )
        dec_cache = LocalAttentionCache(
            to_qk=to_qk,
            s_qk=c_qk,
            pair_bias=self.atom_attention_decoder.transformer.prepare_pair_bias(
                p, mask_k
            ),
        )

        return DiffusionCache(
            s_proj=s_proj,
            pair_bias=pair_bias,
            q=q,
            atom_mask=atom_mask,
            token_index=token_index,
            num_tokens=num_tokens,
            enc_cache=enc_cache,
            endpoint_enc_cache=endpoint_enc_cache,
            dec_cache=dec_cache,
        )

    def step(
        self,
        r_t: torch.Tensor,
        r_T: torch.Tensor,
        s: torch.Tensor,
        cache: DiffusionCache,
    ) -> torch.Tensor:
        """Run one time-dependent diffusion step using precomputed rollout cache."""
        atom_mask_4d = cache.atom_mask[..., None]
        r_t = r_t * atom_mask_4d
        r_T = r_T * atom_mask_4d

        a, q_skip = self.atom_attention_encoder.forward_cached(
            cache.q,
            r_t,
            cache.token_index,
            cache.atom_mask,
            cache.num_tokens,
            cache.enc_cache,
        )
        a_endpoint, _ = self.endpoint_atom_attention_encoder.forward_cached(
            cache.q,
            r_T,
            cache.token_index,
            cache.atom_mask,
            cache.num_tokens,
            cache.endpoint_enc_cache,
        )
        a = self.endpoint_fusion(
            torch.cat(
                (self.layernorm_a_t(a), self.layernorm_a_endpoint(a_endpoint)),
                dim=-1,
            )
        )

        a = a.float()
        a = a + self.linear_s_to_a(self.layernorm_s(s))
        a = self.token_transformer(a, s, cache.pair_bias, mask=None)
        a = self.layernorm_a(a)

        r_update = self.atom_attention_decoder.forward_cached(
            a,
            q_skip,
            cache.token_index,
            cache.dec_cache,
        )
        return r_update * atom_mask_4d
