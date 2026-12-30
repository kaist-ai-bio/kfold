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
import logging
import math
import pathlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Self

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from kfold.data.types.model_input import FoldingInput
from kfold.model.modules import (
    apo_module,
    confidence_head,
    distogram_head,
    ecsi,
    input_embedder,
    patch_geometry,
    prot_seq_encoder,
    prot_struct_encoder,
    rna_seq_encoder,
    score_model,
    tri_stack,
)
from kfold.model.modules.affinity_pairformer import JointAffinityHead
from kfold.model.modules.apo_features import (
    ApoOutput,
    ApoRollout,
    EncoderOutput,
    build_apo_context,
    fill_missing_apo_features,
    make_apo_branches,
    select_apo_structure_features,
)
from kfold.model.modules.apo_repr_mix import (
    ApoRepresentationMixers,
    ApoReprMixConfig,
)
from kfold.model.primitives import LayerNorm, Linear, LinearNoBias
from kfold.steering.guidance import ParticleGuidance
from kfold.utils.config import resolve_config
from kfold.utils.runtime import select_kernel_backend

logger = logging.getLogger(__name__)


MODEL_REPO_ID = "kaist-ai-bio/kfold"


@dataclasses.dataclass(kw_only=True)
class ParcaeConfig:
    state_init: str = "trunc_normal"
    decay_init: float = math.sqrt(1.0 / 5.0)


@dataclasses.dataclass(kw_only=True)
class TrunkConfig:
    num_lm_blocks: int = 4
    num_main_blocks: int = 48
    num_refine_blocks: int = 2
    dropout: float = 0.25
    blocks_per_ckpt: int | None = None


@dataclasses.dataclass(kw_only=True)
class AffinityHeadConfig:
    channel_s: int = 384
    channel_z: int = 256
    blocks: int = 6
    heads: int = 16
    dropout: float = 0.1


@dataclasses.dataclass(kw_only=True)
class KFoldConfig:
    # Model dimensions
    channel_s: int = 384
    channel_z: int = 256
    lm_dropout: float = 0.25

    # Sub-module configurations
    input_embedder: input_embedder.InputEmbedder.Config
    apo_module: apo_module.ApoModule.Config
    protein_sequence_encoder: prot_seq_encoder.ProteinSequenceEncoder.Config
    protein_structure_encoder: prot_struct_encoder.StructureEncoder.Config | None
    rna_sequence_encoder: rna_seq_encoder.RNASequenceEncoder.Config | None
    trunk: TrunkConfig
    parcae: ParcaeConfig
    score_model: score_model.DiffusionModule.Config
    diffusion_head: ecsi.KFoldECSI.Config
    distogram_head: distogram_head.DistogramHead.Config
    confidence_head: confidence_head.ConfidenceHead.Config
    patch_pair_geometry: patch_geometry.PatchPairGeometryHead.Config

    apo_repr_mix: ApoReprMixConfig = dataclasses.field(default_factory=ApoReprMixConfig)
    affinity_head: AffinityHeadConfig = dataclasses.field(
        default_factory=AffinityHeadConfig
    )

    # Inference behavior
    use_apo_adapter: bool = False

    # For training
    diffusion_conditioning_drop_rate: float = 0.0
    confidence_conditioning_drop_rate: float = 0.0


class LMEncoder(torch.nn.Module):
    def __init__(self, channel_lm: int, n_layers: int, channel_s: int):
        super().__init__()
        self.w_lm_layer = torch.nn.Parameter(torch.zeros(n_layers + 1))
        self.proj_lm = torch.nn.Sequential(
            LayerNorm(channel_lm, create_offset=False),
            LinearNoBias(channel_lm, channel_s),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Merge encoder block features and project to the shared LM single dim."""
        if hidden_states.ndim == 4:
            w = self.w_lm_layer.softmax(-1)  # [Nlayer+1]
            hidden_states = torch.einsum("n, b l n d -> b l d", w, hidden_states)
        elif hidden_states.ndim != 3:
            raise ValueError(
                "LMEncoder expects hidden states with shape [B, L, D] or "
                f"[B, L, Nlayer+1, D], got {hidden_states.shape}."
            )
        return self.proj_lm(hidden_states)


class LMToPair(torch.nn.Module):
    def __init__(self, channel_s: int, channel_z: int):
        super().__init__()
        self.proj = torch.nn.Sequential(
            LayerNorm(channel_s),
            Linear(channel_s, channel_z * 2),
        )
        self.mlp = torch.nn.Sequential(
            Linear(2 * channel_z, channel_z),
            torch.nn.GELU(),
            Linear(channel_z, channel_z),
        )
        self.layernorm_pair = LayerNorm(channel_z)

    def forward(self, s_lm: torch.Tensor) -> torch.Tensor:
        # Outer product to get pairwise features
        xi, xj = torch.chunk(self.proj(s_lm), 2, dim=-1)  # [B, L, D], [B, L, D]
        xi, xj = xi.unsqueeze(-2), xj.unsqueeze(-3)  # [B, L, 1, D], [B, 1, L, D]
        z = self.mlp(torch.cat([xi * xj, xi - xj], dim=-1))  # [B, L, L, D]
        z = self.layernorm_pair(z)
        return z


class KFold(torch.nn.Module):
    def __init__(
        self,
        config: KFoldConfig,
        *,
        kernel_backend: str = "auto",
        atlaslm: torch.nn.Module | None = None,
    ):
        super().__init__()
        self.config: KFoldConfig = config
        self.channel_s: int = config.channel_s
        self.channel_z: int = config.channel_z
        self.lm_dropout: float = config.lm_dropout
        self.cpu_offload: bool = False
        self.use_apo_adapter: bool = getattr(config, "use_apo_adapter", False)
        self.apo_repr_mix_config = resolve_config(
            ApoReprMixConfig, getattr(config, "apo_repr_mix", None)
        )
        self.apo_repr_mix = ApoRepresentationMixers(
            self.channel_z, self.channel_s, self.apo_repr_mix_config
        )

        self.trunk_config = resolve_config(TrunkConfig, config.trunk)
        self.parcae_config = resolve_config(ParcaeConfig, config.parcae)

        self.kernel_backend = select_kernel_backend(kernel_backend)

        # Initialize input featurizer.
        self.input_embedder = input_embedder.InputEmbedder(
            config.input_embedder, kernel_backend=self.kernel_backend
        )

        # Initialize pre-trained sequence and structure encoders.
        self.prot_seq_encoder = prot_seq_encoder.ProteinSequenceEncoder(
            config.protein_sequence_encoder, lm=atlaslm
        )
        self.prot_seq_to_s_lm = LMEncoder(
            self.prot_seq_encoder.d_model,
            self.prot_seq_encoder.n_layers,
            self.channel_s,
        )

        if config.rna_sequence_encoder is not None:
            self.rna_seq_encoder = rna_seq_encoder.RNASequenceEncoder(
                config.rna_sequence_encoder
            )
            self.rna_seq_to_s_lm = LMEncoder(
                self.rna_seq_encoder.d_model,
                self.rna_seq_encoder.n_layers,
                self.channel_s,
            )
        else:
            self.rna_seq_encoder = None

        if config.protein_structure_encoder is not None:
            self.prot_struct_encoder = prot_struct_encoder.StructureEncoder(
                config.protein_structure_encoder
            )
            self.prot_struct_to_s_lm = torch.nn.Sequential(
                LayerNorm(self.prot_struct_encoder.d_model, create_offset=False),
                LinearNoBias(self.prot_struct_encoder.d_model, self.channel_s),
            )
        else:
            self.prot_struct_encoder = None

        self.lm_to_pair = LMToPair(self.channel_s, self.channel_z)

        # Initialize trunk
        self.apo_module = apo_module.ApoModule(
            config.apo_module, kernel_backend=self.kernel_backend
        )
        self.layernorm_z = LayerNorm(self.channel_z)

        # Parcae theory: learn a continuous negative-diagonal state transition
        # and an Euler-discretized input injection for the pair recurrence.
        self.parcae_log_a = torch.nn.Parameter(torch.zeros(self.channel_z))
        # Parcae config: decay_init is the initial discrete contraction a when
        # log_a starts at zero, so delta_init = -log(decay_init).
        parcae_decay_init = self.parcae_config.decay_init
        parcae_delta_init = -math.log(parcae_decay_init)
        self.parcae_log_delta = torch.nn.Parameter(
            torch.full(
                (self.channel_z,),
                math.log(math.expm1(parcae_delta_init)),
                dtype=torch.float32,
            )
        )
        self.parcae_b_cont = torch.nn.Parameter(torch.eye(self.channel_z))

        self.lm_stack = tri_stack.TrianglularStack(
            self.channel_z,
            self.trunk_config.num_lm_blocks,
            self.trunk_config.dropout,
            kernel_backend=self.kernel_backend,
        )
        self.main_stack = tri_stack.TrianglularStack(
            self.channel_z,
            self.trunk_config.num_main_blocks,
            self.trunk_config.dropout,
            blocks_per_ckpt=self.trunk_config.blocks_per_ckpt,
            kernel_backend=self.kernel_backend,
        )
        # Recyling
        self.linear_refine = LinearNoBias(self.channel_z, self.channel_z, init="identity")
        self.refine_stack = tri_stack.TrianglularStack(
            self.channel_z,
            self.trunk_config.num_refine_blocks,
            self.trunk_config.dropout,
            kernel_backend=self.kernel_backend,
        )

        # Initialize prediction heads

        # Distogram head
        self.distogram_head = distogram_head.DistogramHead(config.distogram_head)

        # Patch pair geometry head
        self.patch_pair_geometry_head = patch_geometry.PatchPairGeometryHead(
            config.patch_pair_geometry, self.channel_z
        )

        # Diffusion head
        self.score_model = score_model.DiffusionModule(
            config.score_model, kernel_backend=self.kernel_backend
        )
        self.diffusion_head = ecsi.KFoldECSI(
            config.diffusion_head, score_model=self.score_model
        )

        # Confidence head
        self.confidence_head = confidence_head.ConfidenceHead(
            config.confidence_head, kernel_backend=self.kernel_backend
        )
        affinity_config = resolve_config(
            AffinityHeadConfig, getattr(config, "affinity_head", None)
        )
        self.affinity_head = JointAffinityHead(**dataclasses.asdict(affinity_config))

    @property
    def device(self) -> torch.device:
        """Return the device of the model parameters."""
        return next(self.parameters()).device

    def _parcae_discretized_dynamics(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the Parcae ZOH/Euler-discretized pair-state dynamics."""
        delta = F.softplus(self.parcae_log_delta)
        a = torch.exp(-delta * torch.exp(self.parcae_log_a))
        b = delta[:, None] * self.parcae_b_cont
        return a, b

    def _init_parcae_pair_state(self, ref: torch.Tensor) -> torch.Tensor:
        """Initialize z_0 as in ESMFold2's domain-adapted Parcae recurrence."""
        # ESMFold2 cofolding adaptation: randomized truncated-normal pair state.
        std = math.sqrt(2.0 / (5.0 * ref.shape[-1]))
        state = torch.empty_like(ref, dtype=torch.float32)
        torch.nn.init.trunc_normal_(state, mean=0.0, std=std, a=-3 * std, b=3 * std)
        return state.to(dtype=ref.dtype)

    # ============================================================
    # Inference Methods
    # ============================================================
    @torch.inference_mode()
    def inference(
        self,
        f_input: FoldingInput,
        num_recycles: int = 10,
        num_steps: int = 100,
        num_samples: int = 5,
        return_embeddings: bool = False,
        return_distogram: bool = False,
        return_traj: bool = False,
        *,
        mode: str = "structure",
        steering: ParticleGuidance | None = None,
        encoded: EncoderOutput | None = None,
        use_apo_adapter: bool | None = None,
        fast_diffusion: bool = False,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Run KFold structure prediction from a fully prepared input.

        Parameters
        ----------
        f_input : FoldingInput
            Input data for folding model.
        num_recycles : int
            Number of recycling cycles in trunk.
        num_steps : int
            Number of diffusion sampling steps.
        num_samples : int
            Number of diffusion samples.

        Returns
        -------
        model_out : dict[str, dict[str, torch.Tensor]]
            Output dictionary containing sampled structures and intermediate features:
            - trunk: intermediate trunk outputs. (optional)
            - distogram: predicted distogram logits.
            - diffusion: sampled structures from diffusion head.
            - confidence: predicted confidence metrics from confidence head.
            - affinity: shared affinity scores, when requested.
        """
        # If input is not batched, add batch dimension for processing
        # and remove it from output at the end.
        if f_input.is_batched:
            return_batched_output = True
        else:
            f_input = f_input.add_batch_dim()
            return_batched_output = False

        if f_input.batch_size != 1:
            # TODO: Support batched inference.
            raise NotImplementedError(
                "Batched input with batch_size > 1 is not supported for inference yet."
            )

        # Run the requested prediction heads.
        if mode in ("structure", "structure+affinity"):
            predict_affinity = mode == "structure+affinity"
            model_out = self.predict(
                f_input,
                num_recycles,
                num_steps,
                num_samples,
                return_embeddings=return_embeddings,
                return_distogram=return_distogram,
                return_traj=return_traj,
                predict_affinity=predict_affinity,
                steering=steering,
                encoded=encoded,
                use_apo_adapter=use_apo_adapter,
                fast_diffusion=fast_diffusion,
            )
        elif mode == "affinity_only":
            if steering is not None:
                raise ValueError("Steering requires structure sampling.")
            model_out = self.predict_affinity(
                f_input,
                num_recycles,
                return_embeddings=return_embeddings,
                return_distogram=return_distogram,
                encoded=encoded,
            )
        else:
            raise ValueError(f"Unknown inference mode: {mode}")

        # remove batch dimension
        if not return_batched_output:
            model_out = {
                k: {kk: vv.squeeze(0) for kk, vv in v.items()}
                for k, v in model_out.items()
            }

        return model_out

    @torch.inference_mode()
    def predict(
        self,
        f_input: FoldingInput,
        num_recycles: int = 10,
        num_steps: int = 100,
        num_samples: int = 5,
        *,
        return_embeddings: bool = False,
        return_distogram: bool = False,
        return_traj: bool = False,
        predict_affinity: bool = False,
        steering: ParticleGuidance | None = None,
        encoded: EncoderOutput | None = None,
        use_apo_adapter: bool | None = None,
        fast_diffusion: bool = False,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Predict structures and confidence, optionally with affinity.

        Parameters
        ----------
        f_input : FoldingInput
            Input data for folding model.
        num_recycles : int
            Number of recycling cycles in trunk.
        num_steps : int
            Number of diffusion sampling steps.
        num_samples : int
            Number of diffusion samples.
        return_embeddings : bool, optional
            Whether to return intermediate sequence and structure embeddings.
        return_distogram : bool, optional
            Whether to return predicted distogram logits.
        return_traj : bool, optional
            Whether to return sampling trajectories.
        predict_affinity : bool
            Predict affinity from the trunk before apo-representation mixing.
        steering : ParticleGuidance | None
            Optional inference steering guidance for diffusion sampling.
        encoded : EncoderOutput | None
            Optional precomputed encoder and apo features for f_input.
        use_apo_adapter : bool | None
            Override self.use_apo_adapter for this prediction when set.
        fast_diffusion : bool, optional
            Enable TF32 float32 matmul precision strictly during diffusion sampling.

        Returns
        -------
        model_out : dict[str, dict[str, torch.Tensor]]
            Output dictionary containing sampled structures and intermediate features:
            - trunk: intermediate trunk outputs. (optional)
            - distogram: predicted distogram logits.
            - diffusion: sampled structures from diffusion head.
            - confidence: predicted confidence metrics from confidence head.
            - affinity: shared affinity scores, when requested.
        """
        if f_input.batch_size != 1:
            # TODO: Support batched inference.
            raise NotImplementedError(
                "Batched input with batch_size > 1 is not supported for inference yet."
            )

        dict_out: dict[str, dict[str, torch.Tensor]] = {}

        if encoded is None:
            encoded = self.encode_input(f_input)

        # Trunk with recycling
        s_inputs, s_lm, z = self.run_trunk(f_input, num_recycles, encoded.lm_single)
        z = z.float()

        if predict_affinity:
            # The affinity head uses the single trunk before apo mixing.
            dict_out.update(self.run_affinity_head(f_input, s_inputs, s_lm, z))

        z_conf = z.detach()
        lm_conf = encoded.lm_single.detach()
        apo_output = self.run_apo_adapter(
            f_input,
            encoded,
            z,
            num_recycles,
            apo_adapter=self.use_apo_adapter
            if use_apo_adapter is None
            else use_apo_adapter,
        )
        z = apo_output.structure_pair
        apo_context = apo_output.context

        if return_embeddings:
            dict_out["trunk"] = {
                "s_inputs": s_inputs,
                "s_lm": s_lm,
                "z": z,
            }

        with torch.autocast(f_input.device.type, enabled=False):
            # Diffusion head
            dict_out["diffusion"] = self.diffusion_head.sample_structure(
                f_input,
                s_inputs,
                z,
                num_steps,
                num_samples,
                chunk_size=10,
                return_traj=return_traj,
                steering=steering,
                use_tf32=fast_diffusion,
            )

            # Distogram head
            if return_distogram:
                dict_out["distogram"] = self.distogram_head.forward_inference(f_input, z)

        coords = dict_out["diffusion"]["coordinates"]
        dict_out["confidence"] = self.confidence_head(
            f_input,
            s_inputs,
            lm_conf,
            z_conf,
            coords,
            apo_context=apo_context,
            apo_relation=self.apo_repr_mix.confidence_relation,
        )
        return dict_out

    @torch.inference_mode()
    def predict_affinity(
        self,
        f_input: FoldingInput,
        num_recycles: int = 3,
        *,
        return_embeddings: bool = False,
        return_distogram: bool = False,
        encoded: EncoderOutput | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Predict affinity from a single trunk without sampling structures."""
        if f_input.batch_size != 1:
            # TODO: Support batched inference.
            raise NotImplementedError(
                "Batched input with batch_size > 1 is not supported for inference yet."
            )

        if encoded is None:
            encoded = self.encode_input(f_input)
        s_inputs, s_lm, z = self.run_trunk(f_input, num_recycles, encoded.lm_single)
        z = z.float()
        out = self.run_affinity_head(
            f_input, s_inputs, s_lm, z, return_distogram=return_distogram
        )
        if return_embeddings:
            out["trunk"] = {"s_inputs": s_inputs, "s_lm": s_lm, "z": z}
        return out

    @torch.inference_mode()
    def run_affinity_head(
        self,
        f_input: FoldingInput,
        s_inputs: torch.Tensor,
        s_lm: torch.Tensor,
        z: torch.Tensor,
        *,
        return_distogram: bool = False,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Compute the distogram and affinity scores from shared trunk outputs."""
        with torch.autocast(f_input.device.type, enabled=False):
            distogram = self.distogram_head(z.float())
        out = {
            "affinity": self.affinity_head.predict(f_input, s_inputs, s_lm, z, distogram)
        }
        if return_distogram:
            out["distogram"] = distogram
        return out

    def run_apo_adapter(
        self,
        f_input: FoldingInput,
        encoded: EncoderOutput,
        z: torch.Tensor,
        num_recycles: int,
        *,
        training: bool = False,
        apo_adapter: bool = True,
    ) -> ApoOutput:
        """Prepare apo branches, collect confidence evidence, and mix representations.

        Parameters
        ----------
        f_input : FoldingInput
            Batched complex input.
        encoded : EncoderOutput
            Sequence and structure features shared with the base trunk.
        z : torch.Tensor
            Base trunk pair representation.
        num_recycles : int
            Apo trunk recycle count during training. Inference uses two recycles.
        training : bool
            Use training combination limits and retain branches for utility rollouts.
        apo_adapter : bool
            Run additional apo trunks and mix their representations. When false,
            collect confidence evidence only; this mode is inference-only.

        Returns
        -------
        ApoOutput
            Pair representation, confidence context, and optional training rollout.
            Apo preparation preserves the caller's generation RNG state.
        """
        config = self.apo_repr_mix_config
        cap = config.max_combinations if training else 3
        if training and not apo_adapter:
            raise ValueError("Skipping apo trunks is inference-only")
        device = f_input.device
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices):
            # Select complete-complex branches and their frozen structure features.
            with torch.no_grad():
                branches, valid, assignments = make_apo_branches(
                    f_input, cap, config.train_max_apo if training else None
                )
                branch_features = [
                    select_apo_structure_features(
                        f_input, encoded.apo_features, assignments, index
                    )
                    for index in range(len(branches))
                ]
                pair_outputs, taps = [], []
                for branch, features in zip(branches, branch_features, strict=True):
                    if apo_adapter:
                        s_lm = encoded.sequence_single
                        if "apo_single" in features:
                            raw = features["apo_single"]
                            count = features["apo_single_mask"].sum(1).clamp_min(1)
                            structure = raw.sum(1) / count[..., None]
                            s_lm = s_lm + self.prot_struct_to_s_lm(structure)
                        capture = dict(features)
                        with torch.random.fork_rng(devices=devices):
                            _, branch_s, branch_z = self.run_trunk(
                                branch,
                                num_recycles if training else 2,
                                s_lm,
                                feature_taps=capture,
                            )
                        taps.append(fill_missing_apo_features(capture, branch, branch_s))
                        pair_outputs.append(branch_z.detach())
                    else:
                        with torch.random.fork_rng(devices=devices):
                            taps.append(
                                self.collect_apo_features(
                                    branch, encoded.lm_single, features
                                )
                            )
                if apo_adapter:
                    stacked_branch_z = torch.stack(pair_outputs, 1)
                context = build_apo_context(f_input, branches, valid, taps, z)

            # Only the mixer is trainable; the base and branch trunks stay detached.
            structure = z.detach()
            rollout = None
            if apo_adapter:
                structure = self.apo_repr_mix.structure_z(
                    structure, stacked_branch_z, valid
                )
                if training:
                    rollout = ApoRollout(branches, stacked_branch_z, valid)
            return ApoOutput(structure, context, rollout)

    @torch.no_grad()
    def collect_apo_features(
        self,
        f_input: FoldingInput,
        reference: torch.Tensor,
        structure_features: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Combine prepared structure features with fresh apo pair features."""
        features = dict(structure_features)
        self.apo_module(f_input, feature_taps=features)
        return fill_missing_apo_features(features, f_input, reference)

    def _encode_sequence_single(self, f_input: FoldingInput) -> torch.Tensor:
        """Encode apo-independent protein and RNA sequences in the LM single space."""
        with self._encoder_on_device(self.prot_seq_encoder, f_input.device):
            s_lm = self.prot_seq_to_s_lm(self.prot_seq_encoder(f_input))

        if self.rna_seq_encoder is not None and f_input.sequence.is_rna.any():
            with self._encoder_on_device(self.rna_seq_encoder, f_input.device):
                s_lm = s_lm + self.rna_seq_to_s_lm(self.rna_seq_encoder(f_input))

        return s_lm

    def encode_structure(
        self, f_input: FoldingInput
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        """Return the averaged structure encoding and per-candidate features."""
        if self.prot_struct_encoder is None:
            return None, {}
        features = {}
        with self._encoder_on_device(self.prot_struct_encoder.encoder, f_input.device):
            single = self.prot_struct_encoder(f_input, feature_taps=features)
        return single, features

    def encode_input(self, f_input: FoldingInput) -> EncoderOutput:
        """Encode sequences and apo candidates once before any trunk execution."""
        sequence_single = self._encode_sequence_single(f_input)
        structure, apo_features = self.encode_structure(f_input)
        lm_single = sequence_single
        if structure is not None:
            lm_single = lm_single + self.prot_struct_to_s_lm(structure)
        return EncoderOutput(
            lm_single=lm_single,
            sequence_single=sequence_single,
            apo_features=apo_features,
        )

    @contextmanager
    def _encoder_on_device(
        self, encoder: torch.nn.Module, device: torch.device
    ) -> Iterator[None]:
        """Move an offloaded encoder to device for feature extraction."""
        if not self.cpu_offload:
            yield
            return
        try:
            encoder.to(device)
            yield
        finally:
            encoder.cpu()

    def run_trunk(
        self,
        f_input: FoldingInput,
        num_recycles: int,
        s_lm: torch.Tensor,
        *,
        feature_taps: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform the forward pass.

        Parameters
        ----------
        f_input : FoldingInput
            The input features.
        num_recycles : int
            The number of recycling steps.
        s_lm : torch.Tensor
            Prepared LM single representation; this method never runs encoders.

        Returns
        -------
        s_inputs: torch.Tensor
            The input single representation of shape (B, L, c_s).
        s_lm: torch.Tensor
            The LM single representation of shape (B, L, c_s_lm).
        z: torch.Tensor
            The updated tensor of shape (B, L, L, c_z).
        """
        dtype = torch.get_autocast_dtype(f_input.device.type)

        # Parcae theory: stable channel-wise state decay (a) and
        # Euler-discretized normalized input injection (b).
        a, b = self._parcae_discretized_dynamics()  # [C_z], [C_z, C_z]
        a, b = a.to(dtype), b.to(dtype)

        # Input embedding
        s_inputs, z_inputs = self.input_embedder(f_input)

        # Embedding of the apo state into the pair representation.
        z_inputs = z_inputs + self.apo_module(f_input, feature_taps=feature_taps)

        # Initialize an independent pair-state z_0 instead of recycling from zeros.
        z = self._init_parcae_pair_state(z_inputs)
        token_mask = f_input.token.pad_mask
        pair_mask = token_mask[..., None] & token_mask[..., None, :]

        z_lm = self.lm_to_pair(s_lm)

        # Main trunk iteration with Parcae recurrence
        for _ in range(0, num_recycles + 1):
            # Intentional dropout during inference.
            _z_lm = F.dropout(z_lm, p=self.lm_dropout, training=True)
            u_t = z_inputs + self.lm_stack(_z_lm, pair_mask)
            # Parcae recurrence: z_in = a * z_t + B_bar LN(u_t)
            z = a * z + F.linear(self.layernorm_z(u_t), b)
            z = self.main_stack(z, pair_mask)

        # Refinement iteration
        z = self.refine_stack(self.linear_refine(z), pair_mask)

        return s_inputs, s_lm, z

    # ============================================================
    # Utility Methods
    # ============================================================
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | pathlib.Path = MODEL_REPO_ID,
        device: str | torch.device = "cuda",
        *,
        cache_dir: str | pathlib.Path | None = None,
        use_struct_encoder: bool = True,
        use_rna_encoder: bool = True,
        use_apo_adapter: bool = False,
        cpu_offload: bool = False,
        kernel_backend: str = "auto",
    ) -> Self:
        """Load a K-Fold from a pretrained model.

        Parameters
        ----------
        pretrained_model_name_or_path : str or pathlib.Path
            The name of the pretrained model or the path to a local directory containing
            the model weights and configuration.
        device : str or torch.device, optional
            The device to load the model onto. Default is "cuda".
        cache_dir : str or pathlib.Path, optional
            The directory to save the model weights and config.
        use_struct_encoder : bool, optional
            Whether to use the protein structure encoder. Default is True.
        use_rna_encoder : bool, optional
            Whether to use the RNA sequence encoder. Default is True.
            NOTE: Only disable this if RNA sequences are not present in the input.
        use_apo_adapter : bool, optional
            Run additional apo trunks and mix their representations. Default is False.
        cpu_offload : bool, optional
            Keep the protein structure backbone encoder and RNA sequence encoder
            on CPU between inference calls. Move each to the input device only
            for feature extraction. Default is False.
        kernel_backend : str, optional
            Kernel backend: "auto" (default), "torch", "cuequiv", or "triton".
            Automatic selection prefers Triton when available, then
            cuEquivariance, then PyTorch. None is not accepted.
            Triton requires CUDA and supports inference only.
        """
        from huggingface_hub import snapshot_download

        if pathlib.Path(pretrained_model_name_or_path).is_dir():
            local_path = pathlib.Path(pretrained_model_name_or_path)
            model_path = local_path / "weights/kfold.pth"
            affinity_path = local_path / "weights/affinity.pth"
            config_path = local_path / "config.yaml"
        else:
            repo_id = str(pretrained_model_name_or_path)
            repo_path = pathlib.Path(
                snapshot_download(
                    repo_id,
                    repo_type="model",
                    cache_dir=cache_dir,
                )
            )
            model_path = repo_path / "weights/kfold.pth"
            affinity_path = repo_path / "weights/affinity.pth"
            config_path = repo_path / "config.yaml"

        config = OmegaConf.load(config_path)
        config.use_apo_adapter = use_apo_adapter
        if not use_struct_encoder:
            config.protein_structure_encoder = None
        if not use_rna_encoder:
            config.rna_sequence_encoder = None

        if cache_dir is not None:
            for encoder in (
                "protein_sequence_encoder",
                "protein_structure_encoder",
                "rna_sequence_encoder",
            ):
                if config.get(encoder) is not None:
                    config[encoder].cache_dir = str(cache_dir)

        model = cls(config, kernel_backend=kernel_backend)
        state_dict = torch.load(
            model_path, map_location="cpu", weights_only=True, mmap=True
        )
        affinity_state_dict = torch.load(
            affinity_path, map_location="cpu", weights_only=True, mmap=True
        )["model"]
        state_dict.update(
            {f"affinity_head.{key}": value for key, value in affinity_state_dict.items()}
        )
        model.load_state_dict(state_dict)
        del state_dict, affinity_state_dict

        model.requires_grad_(False).eval()
        model.cpu_offload = cpu_offload
        if cpu_offload:
            offloaded_encoders: list[torch.nn.Module] = []
            if model.prot_seq_encoder is not None:
                offloaded_encoders.append(model.prot_seq_encoder)
            if model.rna_seq_encoder is not None:
                offloaded_encoders.append(model.rna_seq_encoder)
            if model.prot_struct_encoder is not None:
                offloaded_encoders.append(model.prot_struct_encoder.encoder)

            def move_to_device(module: torch.nn.Module) -> None:
                # Skip offloaded weights from the start to avoid a GPU loading peak.
                if module in offloaded_encoders:
                    return
                module._apply(lambda tensor: tensor.to(device), recurse=False)
                for child in module.children():
                    move_to_device(child)

            move_to_device(model)
        else:
            model.to(device)
        return model

    def load_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        """Load state dict without pretrained sequence encoder"""
        # If strict is False, it is fine to have missing keys (e.g., pretrained model)
        incompatible_keys = super().load_state_dict(
            state_dict, strict=False, assign=assign
        )
        if strict:
            missing_keys = incompatible_keys.missing_keys
            unexpected_keys = incompatible_keys.unexpected_keys
            # If the sequence encoder is pretrained and not included in the state dict,
            # missing keys starting with "sequence_encoder." or "structure_encoder." are
            # allowed.
            missing_keys = {
                k
                for k in missing_keys
                if not k.startswith(
                    (
                        "prot_seq_encoder.",
                        "rna_seq_encoder.",
                        "prot_struct_encoder.",
                    )
                )
            }
            unexpected_keys = {
                k
                for k in unexpected_keys
                if not k.startswith(
                    (
                        "rna_seq_to_s_lm.",
                        "prot_struct_to_s_lm.",
                    )
                )
            }
            if missing_keys:
                raise KeyError(f"Missing keys in state_dict: {missing_keys}")
            if unexpected_keys:
                raise KeyError(f"Unexpected keys in state_dict: {unexpected_keys}")
        return incompatible_keys
