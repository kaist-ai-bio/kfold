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

"""Score binders against a fixed target."""

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import torch

from kfold import __version__
from kfold.data.types.model_input import FoldingInput
from kfold.data.types.structure import RefStructure
from kfold.inference.apo_runner import ApoChain, ApoConfig, ApoMultimer
from kfold.inference.data_pipeline import InferenceInput
from kfold.inference.query import (
    Constraint,
    ContactConstraint,
    LigandSequence,
    PocketConstraint,
    ProteinPair,
    ProteinSequence,
    Query,
)
from kfold.inference.runner import FoldingResult, KFoldRunner
from kfold.inference.steering import bind_steering
from kfold.model import KFold
from kfold.model.modules.apo_features import EncoderOutput
from kfold.steering import DEFAULT_STEERING, SteeringConfig
from kfold.steering.guidance import ParticleGuidance
from kfold.utils import confidence_metrics

logger = logging.getLogger(__name__)

Mode = Literal["structure", "structure+affinity", "affinity_only"]
ApoEnsemble = list[ApoChain] | list[ApoMultimer]


@dataclass(frozen=True)
class _PreparedTarget:
    """Target inputs retained after encoding."""

    query: Query
    ref_struct: RefStructure
    apos: list[ApoEnsemble]
    priors: list[ApoEnsemble]


def _load_target(target: str | Path | Query) -> Query:
    return copy.deepcopy(target) if isinstance(target, Query) else Query.load(target)


def _validate_constraints(
    constraints: Sequence[Constraint] | None,
) -> tuple[Constraint, ...]:
    if constraints is None:
        return ()
    if isinstance(constraints, (str, bytes)) or not isinstance(constraints, Sequence):
        raise ValueError("'constraints' must be a sequence of Constraint objects.")
    validated = tuple(constraints)
    for constraint in validated:
        if not isinstance(constraint, (PocketConstraint, ContactConstraint)):
            raise ValueError("Expected a PocketConstraint or ContactConstraint.")
    return validated


class _KFoldScorer:
    """Prepare a fixed target and run complex predictions."""

    def __init__(
        self,
        query: Query,
        *,
        seed: int,
        num_apos: int,
        num_samples: int,
        num_recycles: int,
        num_steps: int,
        fast: bool = False,
        use_target_struct_encoder: bool | None,
        use_binder_struct_encoder: bool | None,
        use_apo_adapter: bool | None,
        apo_config: ApoConfig | None,
        steering_config: SteeringConfig | None,
        cache_dir: str | Path | None,
        device: str | torch.device | None,
        runner: KFoldRunner | None,
        release_apo_models: bool,
    ) -> None:
        if min(seed, num_samples, num_recycles, num_steps) < 1:
            raise ValueError("Seed and inference counts must be positive.")
        if not 1 <= num_apos <= 5:
            raise ValueError("num_apos must be between 1 and 5.")

        self.seed = seed
        self.num_apos = num_apos
        self.num_samples = num_samples
        self.num_recycles = num_recycles
        self.num_steps = num_steps
        self.fast = fast

        self._owns_runner = runner is None
        if runner is None:
            resolved_device = "cuda" if device is None else device
            resolved_target_struct = (
                True if use_target_struct_encoder is None else use_target_struct_encoder
            )
            resolved_binder_struct = (
                True if use_binder_struct_encoder is None else use_binder_struct_encoder
            )
            resolved_apo_adapter = bool(use_apo_adapter)
            model = KFold.from_pretrained(
                device=resolved_device,
                cache_dir=cache_dir,
                use_struct_encoder=resolved_target_struct or resolved_binder_struct,
                use_rna_encoder=query.has_rna,
                use_apo_adapter=resolved_apo_adapter,
            )
            runner = KFoldRunner(
                model,
                apo_config=apo_config,
                steering_config=steering_config,
                cache_dir=cache_dir,
                verbose=False,
            )
        else:
            if device is not None or apo_config is not None or cache_dir is not None:
                raise ValueError(
                    "Pass device, apo_config, and cache_dir when creating runner, "
                    "not alongside runner."
                )
            if runner.model.training:
                raise ValueError("The supplied runner's model must be in eval mode.")
            has_struct_encoder = runner.model.prot_struct_encoder is not None
            if (use_target_struct_encoder or use_binder_struct_encoder) and (
                not has_struct_encoder
            ):
                raise ValueError(
                    "The supplied runner's model does not have the protein "
                    "structure encoder loaded."
                )
            resolved_target_struct = (
                has_struct_encoder
                if use_target_struct_encoder is None
                else use_target_struct_encoder
            )
            resolved_binder_struct = (
                has_struct_encoder
                if use_binder_struct_encoder is None
                else use_binder_struct_encoder
            )
            resolved_apo_adapter = (
                runner.model.use_apo_adapter
                if use_apo_adapter is None
                else use_apo_adapter
            )

        self.runner = runner
        self._apo_fast = self.runner.apo_config.fast or self.fast
        self.steering_config = (
            runner.steering_config if steering_config is None else steering_config
        )
        self.use_apo_adapter = resolved_apo_adapter
        self.use_target_struct_encoder = resolved_target_struct
        self.use_binder_struct_encoder = resolved_binder_struct

        if self.steering_config.physical_enabled and self.num_samples < 2:
            logger.warning(
                "%s: physical potential steering requires num_samples >= 2 for "
                "resampling.",
                query.name,
            )

        with torch.inference_mode(), torch.random.fork_rng(devices=[self.runner.device]):
            apos, priors = self._prepare_ensembles(
                query,
                seed,
                self.use_target_struct_encoder,
            )
            if release_apo_models and any(
                not entry.apo for entry in query.protein_entries
            ):
                self.runner.apo_runner.unload_models()
            item = self.runner.input_pipeline.build_input(
                query, seed, num_samples=0, apos=apos, priors=priors
            )
            self._target = _PreparedTarget(query, item.ref_struct, apos, priors)
            self._target_encoding = self._encode_component(
                item.f_input.to(self.runner.device),
                use_struct_encoder=self.use_target_struct_encoder,
            )

        self._target_ids = {chain.name for chain in item.ref_struct.metadata.chains}

    def _offload_unused_encoders(
        self,
        *,
        offload_seq: bool = False,
        offload_struct: bool = False,
        offload_rna: bool = False,
    ) -> None:
        """Move unused encoders to CPU when this scorer owns the runner."""
        if not self._owns_runner:
            return
        model = self.runner.model
        moved = False
        if offload_seq:
            model.prot_seq_encoder.cpu()
            moved = True
        if offload_struct and model.prot_struct_encoder is not None:
            model.prot_struct_encoder.cpu()
            moved = True
        if offload_rna and model.rna_seq_encoder is not None:
            model.rna_seq_encoder.cpu()
            moved = True
        if moved:
            torch.cuda.empty_cache()

    def _chain_id(self, prefix: str) -> str:
        """Return a chain ID distinct from the target chain IDs."""
        name = prefix
        index = 1
        while name in self._target_ids:
            name = f"{prefix}{index}"
            index += 1
        return name

    def _resolve_positive(self, value: int | None, default: int, name: str) -> int:
        if value is None:
            return default
        if value < 1:
            raise ValueError(f"{name} must be positive.")
        return value

    def _prepare_ensembles(
        self,
        query: Query,
        seed: int,
        use_struct_encoder: bool,
    ) -> tuple[list[ApoEnsemble], list[ApoEnsemble]]:
        apos, priors = self.runner.prepare_apo_and_prior(
            query, seed, self.num_apos, fast=self._apo_fast
        )
        if use_struct_encoder:
            for ensemble in apos:
                for apo in ensemble:
                    self.runner.tokenize_apo(apo)
        return apos, priors

    def _build_input(
        self,
        entry: LigandSequence | ProteinSequence | ProteinPair,
        seed: int,
        *,
        num_samples: int,
        binder_ensembles: tuple[list[ApoEnsemble], list[ApoEnsemble]] | None = None,
        constraints: tuple[Constraint, ...] = (),
        copy_target: bool = True,
        use_steering: bool = False,
    ) -> tuple[InferenceInput, ParticleGuidance | None]:
        """Combine the cached target and binder, bind steering, and move to device."""
        # Structure results expose mutable inputs; skip deepcopy for affinity_only.
        target = copy.deepcopy(self._target) if copy_target else self._target
        added_query = Query(name=target.query.name, sequences=[entry])
        full_query = Query(
            name=target.query.name,
            sequences=[*target.query.sequences, entry],
            bonds=target.query.bonds,
            constraints=[*target.query.constraints, *constraints],
        )
        apos, priors = target.apos, target.priors
        if binder_ensembles is not None:
            binder_apos, binder_priors = binder_ensembles
            apos = apos + binder_apos
            priors = priors + binder_priors

        ref_struct = self.runner.input_pipeline.extend_reference_structure(
            target.ref_struct, added_query
        )
        item = self.runner.input_pipeline.featurize(
            full_query,
            ref_struct,
            seed,
            num_samples=num_samples,
            apos=apos,
            priors=priors,
        )
        steering = bind_steering(item, self.steering_config) if use_steering else None
        return item._replace(f_input=item.f_input.to(self.runner.device)), steering

    def _encode_component(
        self, f_input: FoldingInput, *, use_struct_encoder: bool
    ) -> EncoderOutput:
        """Encode one component independently of its binding partner."""
        model = self.runner.model
        batch = f_input.add_batch_dim()
        with torch.autocast(f_input.device.type, dtype=torch.bfloat16):
            if use_struct_encoder:
                return model.encode_input(batch)
            sequence = model._encode_sequence_single(batch)
            return EncoderOutput(sequence, sequence, {})

    def _assemble_encoding(
        self,
        item: InferenceInput,
        binder: EncoderOutput | None,
        *,
        include_apo_features: bool,
    ) -> EncoderOutput:
        """Place cached component features in the padded complex layout."""
        target = self._target_encoding
        n = item.f_input.num_tokens
        if binder is None and n == target.lm_single.shape[1]:
            # Ligand tokens and padding both have zero protein features.
            return target

        split = self._target.ref_struct.num_tokens
        parts = [(target, 0, split)]
        if binder is not None:
            parts.append((binder, split, item.ref_struct.num_tokens))

        k = item.f_input.token.apo_repr_mask.shape[1]
        lm_single = target.lm_single.new_zeros((1, n, target.lm_single.shape[-1]))
        sequence_single = torch.zeros_like(lm_single)
        features = {}
        for part, start, end in parts:
            src, dst = slice(0, end - start), slice(start, end)
            lm_single[:, dst] = part.lm_single[:, src]
            sequence_single[:, dst] = part.sequence_single[:, src]

            if not include_apo_features:
                continue

            # Missing candidate slots and non-encoded tokens stay masked.
            for name, value in part.apo_features.items():
                if name not in features:
                    channels = value.shape[3:]
                    features[name] = value.new_zeros((1, k, n, *channels))
                features[name][:, : value.shape[1], dst] = value[:, :, src]

        return EncoderOutput(lm_single, sequence_single, features)

    def _run_model(
        self,
        item: InferenceInput,
        *,
        mode: Mode,
        steering: ParticleGuidance | None,
        num_samples: int,
        num_recycles: int,
        num_steps: int,
        binder: EncoderOutput | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Run KFold inference from pre-assembled target and binder encodings."""
        encoded = self._assemble_encoding(
            item, binder, include_apo_features=mode != "affinity_only"
        )
        with (
            torch.random.fork_rng(devices=[self.runner.device]),
            torch.autocast(self.runner.device.type, dtype=torch.bfloat16),
        ):
            torch.manual_seed(item.seed)
            return self.runner.model.inference(
                item.f_input,
                num_recycles=num_recycles,
                num_steps=num_steps,
                num_samples=num_samples,
                mode=mode,
                steering=steering,
                encoded=encoded,
                use_apo_adapter=self.use_apo_adapter,
                fast_diffusion=self.fast,
            )

    def _structure_result(
        self,
        item: InferenceInput,
        out: dict[str, dict[str, torch.Tensor]],
        *,
        apo_seed: int,
        num_samples: int,
        num_recycles: int,
        num_steps: int,
        affinity: dict[str, float] | None = None,
    ) -> FoldingResult:
        """Trim coordinate padding and summarize confidence for each sample."""
        struct = item.ref_struct
        coords = out["diffusion"]["coordinates"][:, : struct.num_atoms]
        summaries, scores = confidence_metrics.summarize_confidence_metrics(
            item.f_input, struct, out
        )
        n = struct.num_tokens
        groups = (
            torch.arange(n, device=self.runner.device)
            >= self._target.ref_struct.num_tokens
        )
        confidence = out["confidence"]
        for index, summary in enumerate(summaries):
            iptm = summary["complex"]["iptm"]
            if struct.num_chains > 2:
                iptm = confidence_metrics.compute_iptm(
                    confidence["pae_logits"][index, :n, :n],
                    confidence["pae_bin_centers"],
                    groups,
                    item.f_input.token.frame_mask[:n],
                ).item()
            summary["target_binder"] = {"iptm": iptm}

        model = self.runner.model
        settings = {
            "version": __version__,
            "seed": item.seed,
            "num_samples": num_samples,
            "num_recycles": num_recycles,
            "num_steps": num_steps,
            "fast": self.fast,
            "use_apo_adapter": self.use_apo_adapter,
            "compute_affinity": affinity is not None,
            "constraints": item.query.to_dict().get("constraints", []),
            "use_struct_encoder": model.prot_struct_encoder is not None,
            "use_target_struct_encoder": self.use_target_struct_encoder,
            "use_binder_struct_encoder": self.use_binder_struct_encoder,
            "use_rna_encoder": model.rna_seq_encoder is not None,
            "cpu_offload": model.cpu_offload,
        }
        if item.query.constraints or self.steering_config != DEFAULT_STEERING:
            settings["steering"] = self.steering_config.to_dict()
        return FoldingResult(
            query=item.query,
            seed=item.seed,
            structure=struct,
            coordinates=list(coords.float().cpu().numpy()),
            confidence_summary=summaries,
            confidence_scores=scores,
            apos=item.apos,
            priors=item.priors,
            affinity=affinity,
            settings=settings,
            apo_settings={
                "version": version("atlasfold"),
                "seed": apo_seed,
                "target_seed": self.seed,
                "num_apos": self.num_apos,
                **self.runner.apo_config.to_dict(),
                "fast": self._apo_fast,
            },
        )


class KFoldLigandScorer(_KFoldScorer):
    """Score ligand SMILES against a fixed target."""

    def __init__(
        self,
        target: str | Path | Query,
        *,
        seed: int = 42,
        num_apos: int = 1,
        num_samples: int = 1,
        num_recycles: int = 3,
        num_steps: int = 100,
        fast: bool = False,
        use_struct_encoder: bool | None = None,
        use_apo_adapter: bool | None = None,
        apo_config: ApoConfig | None = None,
        steering_config: SteeringConfig | None = None,
        cache_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        runner: KFoldRunner | None = None,
    ) -> None:
        """Prepare the target for ligand screening."""
        query = _load_target(target)
        self._supports_affinity = (
            len(query.sequences) == 1
            and isinstance(query.sequences[0], ProteinSequence)
            and len(query.sequences[0].id) == 1
            and not query.bonds
        )
        super().__init__(
            query,
            seed=seed,
            num_apos=num_apos,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
            fast=fast,
            use_target_struct_encoder=use_struct_encoder,
            use_binder_struct_encoder=False,
            use_apo_adapter=use_apo_adapter,
            apo_config=apo_config,
            steering_config=steering_config,
            cache_dir=cache_dir,
            device=device,
            runner=runner,
            release_apo_models=True,
        )
        self._offload_unused_encoders(
            offload_seq=True,
            offload_struct=True,
            offload_rna=True,
        )
        self._ligand_id = self._chain_id("L")

    @property
    def ligand_id(self) -> str:
        """Return the chain ID assigned to scored ligands."""
        return self._ligand_id

    @torch.inference_mode()
    def predict(
        self,
        smiles: str,
        *,
        seed: int | None = None,
        num_samples: int | None = None,
        num_recycles: int | None = None,
        num_steps: int | None = None,
        compute_affinity: bool = False,
        constraints: Sequence[Constraint] | None = None,
    ) -> FoldingResult:
        """Predict complex structure for one ligand SMILES."""
        seed = self._resolve_positive(seed, self.seed, "seed")
        num_samples = self._resolve_positive(num_samples, self.num_samples, "num_samples")
        num_recycles = self._resolve_positive(
            num_recycles, self.num_recycles, "num_recycles"
        )
        num_steps = self._resolve_positive(num_steps, self.num_steps, "num_steps")
        if compute_affinity and not self._supports_affinity:
            raise ValueError(
                "Affinity requires one protein chain and one noncovalent ligand."
            )
        call_constraints = _validate_constraints(constraints)
        use_steering = (
            bool(self._target.query.constraints)
            or bool(call_constraints)
            or self.steering_config.physical_enabled
        )

        entry = LigandSequence(id=[self._ligand_id], smiles=smiles)
        item, steering = self._build_input(
            entry,
            seed,
            num_samples=num_samples,
            constraints=call_constraints,
            copy_target=True,
            use_steering=use_steering,
        )
        mode: Mode = "structure+affinity" if compute_affinity else "structure"
        out = self._run_model(
            item,
            mode=mode,
            steering=steering,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
        )

        affinity = (
            {name: value.item() for name, value in out["affinity"].items()}
            if compute_affinity
            else None
        )
        return self._structure_result(
            item,
            out,
            apo_seed=self.seed,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
            affinity=affinity,
        )

    @torch.inference_mode()
    def predict_affinity(
        self,
        smiles: str,
        *,
        seed: int | None = None,
        num_recycles: int | None = None,
    ) -> dict[str, float]:
        """Predict binding affinity scores without structure sampling."""
        if not self._supports_affinity:
            raise ValueError(
                "Affinity requires one protein chain and one noncovalent ligand."
            )
        seed = self._resolve_positive(seed, self.seed, "seed")
        num_recycles = self._resolve_positive(
            num_recycles, self.num_recycles, "num_recycles"
        )
        entry = LigandSequence(id=[self._ligand_id], smiles=smiles)
        item, _ = self._build_input(
            entry,
            seed,
            num_samples=0,
            copy_target=False,
            use_steering=False,
        )
        out = self._run_model(
            item,
            mode="affinity_only",
            steering=None,
            num_samples=0,
            num_recycles=num_recycles,
            num_steps=self.num_steps,
        )
        return {name: value.item() for name, value in out["affinity"].items()}


class KFoldProteinScorer(_KFoldScorer):
    """Score protein sequences against a fixed target."""

    def __init__(
        self,
        target: str | Path | Query,
        *,
        seed: int = 42,
        num_apos: int = 1,
        num_samples: int = 1,
        num_recycles: int = 3,
        num_steps: int = 100,
        fast: bool = False,
        use_target_struct_encoder: bool | None = None,
        use_binder_struct_encoder: bool | None = None,
        use_apo_adapter: bool | None = None,
        apo_config: ApoConfig | None = None,
        steering_config: SteeringConfig | None = None,
        cache_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        runner: KFoldRunner | None = None,
    ) -> None:
        """Prepare the target and configure binder encoding."""
        super().__init__(
            _load_target(target),
            seed=seed,
            num_apos=num_apos,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
            fast=fast,
            use_target_struct_encoder=use_target_struct_encoder,
            use_binder_struct_encoder=use_binder_struct_encoder,
            use_apo_adapter=use_apo_adapter,
            apo_config=apo_config,
            steering_config=steering_config,
            cache_dir=cache_dir,
            device=device,
            runner=runner,
            release_apo_models=False,
        )
        self._offload_unused_encoders(
            offload_struct=not self.use_binder_struct_encoder,
            offload_rna=True,
        )
        self._binder_id = self._chain_id("B")
        self._pair_ids = (self._chain_id("H"), self._chain_id("L"))

    @property
    def binder_id(self) -> str:
        """Return the chain ID assigned to single-chain protein binders."""
        return self._binder_id

    @property
    def pair_ids(self) -> tuple[str, str]:
        """Return the chain IDs assigned to paired protein binders."""
        return self._pair_ids

    def _encode_binder(self, item: InferenceInput) -> EncoderOutput:
        """Extract the protein binder's token and sequence layouts for encoding."""
        target = self._target.ref_struct
        struct = item.ref_struct
        f_input = item.f_input

        # Each chain has a start and an end token in the sequence layout.
        seq_start = target.num_residues + 2 * target.num_chains
        seq_end = struct.num_residues + 2 * struct.num_chains
        token = f_input.token[target.num_tokens : struct.num_tokens]
        token = token.copy_with(seq_token_index=token.seq_token_index - seq_start)
        sequence = f_input.sequence[seq_start:seq_end]
        binder = f_input.copy_with(
            token=token.pad(((len(token) + 63) // 64) * 64),
            sequence=sequence.pad(((len(sequence) + 63) // 64) * 64),
        )
        return self._encode_component(
            binder,
            use_struct_encoder=self.use_binder_struct_encoder,
        )

    @torch.inference_mode()
    def predict(
        self,
        sequence: str | tuple[str, str],
        *,
        seed: int | None = None,
        num_samples: int | None = None,
        num_recycles: int | None = None,
        num_steps: int | None = None,
        constraints: Sequence[Constraint] | None = None,
    ) -> FoldingResult:
        """Predict complex structure for one sequence or a paired sequence tuple."""
        seed = self._resolve_positive(seed, self.seed, "seed")
        num_samples = self._resolve_positive(num_samples, self.num_samples, "num_samples")
        num_recycles = self._resolve_positive(
            num_recycles, self.num_recycles, "num_recycles"
        )
        num_steps = self._resolve_positive(num_steps, self.num_steps, "num_steps")
        call_constraints = _validate_constraints(constraints)
        if isinstance(sequence, str):
            entry = ProteinSequence(id=[self._binder_id], sequence=sequence)
        elif isinstance(sequence, tuple) and len(sequence) == 2:
            entry = ProteinPair(
                id1=[self._pair_ids[0]],
                id2=[self._pair_ids[1]],
                sequence1=sequence[0],
                sequence2=sequence[1],
            )
        else:
            raise ValueError("Expected one protein sequence or a pair of sequences.")

        query = Query(name=self._target.query.name, sequences=[entry])
        with torch.random.fork_rng(devices=[self.runner.device]):
            ensembles = self._prepare_ensembles(
                query,
                seed,
                self.use_binder_struct_encoder,
            )

        use_steering = (
            bool(self._target.query.constraints)
            or bool(call_constraints)
            or self.steering_config.physical_enabled
        )
        item, steering = self._build_input(
            entry,
            seed,
            num_samples=num_samples,
            binder_ensembles=ensembles,
            constraints=call_constraints,
            copy_target=True,
            use_steering=use_steering,
        )
        out = self._run_model(
            item,
            mode="structure",
            steering=steering,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
            binder=self._encode_binder(item),
        )
        return self._structure_result(
            item,
            out,
            apo_seed=seed,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
        )
