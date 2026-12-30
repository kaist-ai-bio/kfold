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

from dataclasses import dataclass

import torch

from kfold.data.types.model_input import FoldingInput
from kfold.model.layers.folding.diffusion import DiffusionCache, DiffusionStack
from kfold.utils.config import configurable


@configurable
class DiffusionModule(torch.nn.Module):
    """Diffusion module
    Section 3.7 Algorithm 20: Diffusion Module in the AF3 paper.
    """

    @dataclass(kw_only=True)
    class Config:
        """Initialize the diffusion module.

        Parameters
        ----------
        channel_a : int
            The token transformer dimension.
        channel_s : int
            The single representation dimension.
        channel_z : int
            The pair representation dimension.
        channel_atom : int
            The atom single representation dimension.
        channel_atompair : int
            The atom pair representation dimension.
        channel_coords : int
            The coordinate dimension, default to 6 for ECSI [r_t, r_T].
        separate_endpoint_atom_encoder : bool, optional
            Checkpoint metadata; ECSI always uses separate endpoint encoders.
        atom_encoder_blocks : int, optional
            The number of blocks of the atom encoder, by default 3.
        atom_encoder_heads : int, optional
            The number of heads in the atom encoder, by default 4.
        token_transformer_blocks : int, optional
            The number of blocks of the token transformer, by default 24.
        token_transformer_heads : int, optional
            The number of heads in the token transformer, by default 8.
        atom_decoder_blocks : int, optional
            The number of blocks of the atom decoder, by default 3.
        atom_decoder_heads : int, optional
            The number of heads in the atom decoder, by default 4.
        blocks_per_ckpt : int | None, optional
            The number of blocks per checkpoint, by default None.
        ckpt_atom_stack : bool, optional
            Whether to checkpoint each complete atom transformer stack.
        """

        channel_a: int = 768
        channel_s: int = 384
        channel_z: int = 256
        channel_atom: int = 128
        channel_atompair: int = 16
        channel_coords: int = 6
        separate_endpoint_atom_encoder: bool = True
        atom_encoder_blocks: int = 3
        atom_encoder_heads: int = 4
        token_transformer_blocks: int = 12
        token_transformer_heads: int = 16
        atom_decoder_blocks: int = 3
        atom_decoder_heads: int = 4
        blocks_per_ckpt: int | None = None
        ckpt_atom_stack: bool = False

    def __init__(
        self,
        cfg,
        kernel_backend: str = "torch",
    ):
        super().__init__()
        self.kernel_backend = kernel_backend
        self.cfg = cfg
        self.is_compiled: bool = False
        self.diffusion_stack = DiffusionStack(
            channel_a=cfg.channel_a,
            channel_s=cfg.channel_s,
            channel_z=cfg.channel_z,
            channel_atom=cfg.channel_atom,
            channel_atompair=cfg.channel_atompair,
            channel_coords=cfg.channel_coords,
            atom_encoder_blocks=cfg.atom_encoder_blocks,
            atom_encoder_heads=cfg.atom_encoder_heads,
            token_transformer_blocks=cfg.token_transformer_blocks,
            token_transformer_heads=cfg.token_transformer_heads,
            atom_decoder_blocks=cfg.atom_decoder_blocks,
            atom_decoder_heads=cfg.atom_decoder_heads,
            blocks_per_ckpt=cfg.blocks_per_ckpt,
            ckpt_atom_stack=cfg.ckpt_atom_stack,
            kernel_backend=self.kernel_backend,
        )

    def do_compile(self, **kwargs):
        """Compile the score model module."""
        self._compile(**kwargs)
        self.is_compiled = True

    def _compile(self, **kwargs):
        """Compile the diffusion stack."""
        self.diffusion_stack = torch.compile(self.diffusion_stack, **kwargs)

    @property
    def _diffusion_stack(self) -> DiffusionStack:
        """Get the uncompiled diffusion stack."""
        if self.is_compiled and not self.training:
            return self.diffusion_stack._orig_mod
        return self.diffusion_stack

    def train_step(
        self,
        f_input: FoldingInput,
        r_noisy: torch.Tensor,
        c_noise: torch.Tensor,
        s_inputs: torch.Tensor,
        z: torch.Tensor,
        atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Training forward pass of the AF3 diffusion module.
        See Section 3.7 Algorithm 20: Diffusion Module in the AF3 paper.

        Parameters
        ----------
        f_input : FoldingInput
            The folding input.
        r_noisy : torch.Tensor
            The noisy atom positions, shape [B, N, La, 3],
            where N is number of diffusion samples and La is number of atoms.
        c_noise : torch.Tensor
            The diffusion noise level (or sigmas), shape [B, N].
            c_noise = 1/4 log(t_hat / sigma_data) (See Algorithm 21.)
            c_noise is computed outside of this class (See StructureModule).
        s_inputs : torch.Tensor
            The input single representation, shape [B, Lt, c_s].
        z : torch.Tensor
            The trunk pair representation, shape [B, Lt, c_z].
        atom_mask : torch.Tensor | None
            Atoms the coordinate stack may attend to, shape [B, La].
            Defaults to `f_input.atom.pad_mask`.

        Returns
        -------
        r_update : torch.Tensor
            The denoised atom positions, shape [B, N, La, 3].
        """
        return self.diffusion_stack(
            f_input,
            r_noisy,
            c_noise,
            s_inputs,
            z,
            atom_mask=atom_mask,
        )

    # === Inference step ===
    def build_rollout_cache(
        self,
        f_input: FoldingInput,
        s_inputs: torch.Tensor,
        z: torch.Tensor,
    ) -> DiffusionCache:
        """Precompute time-independent diffusion tensors for one inference rollout."""
        return self._diffusion_stack.build_rollout_cache(f_input, s_inputs, z)

    def embed_noise(self, c_noise: torch.Tensor) -> torch.Tensor:
        """Embed diffusion noise levels into single-conditioning space."""
        return self._diffusion_stack.single_conditioning.embed_noise(c_noise)

    def apply_single_transitions(
        self, s_proj: torch.Tensor, fourier_embed: torch.Tensor
    ) -> torch.Tensor:
        """Combine projected single features with noise embeddings and transitions."""
        return self._diffusion_stack.single_conditioning.apply_transitions(
            s_proj, fourier_embed
        )

    def step(
        self,
        r_t: torch.Tensor,
        r_T: torch.Tensor,
        s: torch.Tensor,
        cache: DiffusionCache,
    ) -> torch.Tensor:
        """Run one time-dependent diffusion step using precomputed rollout cache."""
        return self._diffusion_stack.step(r_t, r_T, s, cache)
