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
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import torch

from kfold import __version__
from kfold.data.types.model_input import FoldingInput
from kfold.data.types.structure import RefStructure
from kfold.inference.apo_runner import ApoChain, ApoMultimer, apo_output_prefix
from kfold.inference.data_pipeline import InferenceInput
from kfold.inference.query import LigandSequence, ProteinPair, ProteinSequence, Query
from kfold.inference.runner import FoldingResult, KFoldRunner
from kfold.model import KFold
from kfold.model.modules.apo_features import (
    ApoOutput,
    EncoderOutput,
    _chain_candidate_indices,
    _gather_apo,
    build_apo_context,
    fill_missing_apo_features,
    make_apo_branches,
)
from kfold.utils import confidence_metrics

Mode = Literal["structure", "structure+affinity", "affinity_only"]
ApoEnsemble = list[ApoChain] | list[ApoMultimer]


@dataclass
class _ComponentEncoding(EncoderOutput):
    """Protein encoder outputs with a precomputed apo pair update."""

    apo_update: torch.Tensor


@dataclass(frozen=True)
class _PreparedTarget:
    """Target inputs retained after encoding."""

    query: Query
    ref_struct: RefStructure
    apos: list[ApoEnsemble]
    priors: list[ApoEnsemble]


def _load_target(target: str | Path | Query) -> Query:
    query = copy.deepcopy(target) if isinstance(target, Query) else Query.load(target)
    if len(query.protein_entries) != len(query.sequences):
        raise ValueError("The target must contain only protein entries.")
    return query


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
        use_target_struct_encoder: bool,
        use_binder_struct_encoder: bool,
        use_apo_adapter: bool,
        device: str | torch.device,
        model: KFold | None,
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

        owns_model = model is None
        if model is None:
            model = KFold.from_pretrained(
                device=device,
                use_struct_encoder=use_target_struct_encoder or use_binder_struct_encoder,
                use_rna_encoder=False,
                use_apo_adapter=use_apo_adapter,
            )
        elif model.training:
            raise ValueError("The supplied model must be in evaluation mode.")
        self.runner = KFoldRunner(model, verbose=False)
        has_struct_encoder = model.prot_struct_encoder is not None
        self.use_target_struct_encoder = has_struct_encoder and use_target_struct_encoder
        self.use_binder_struct_encoder = has_struct_encoder and use_binder_struct_encoder

        with torch.inference_mode(), torch.random.fork_rng(devices=[self.runner.device]):
            apos, priors = self._prepare_ensembles(
                query, seed, self.use_target_struct_encoder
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

        if owns_model and has_struct_encoder and not self.use_binder_struct_encoder:
            model.prot_struct_encoder.cpu()

        self._target_ids = {chain.name for chain in item.ref_struct.metadata.chains}

    def _chain_id(self, prefix: str) -> str:
        """Return a chain ID distinct from the target chain IDs."""
        name = prefix
        index = 1
        while name in self._target_ids:
            name = f"{prefix}{index}"
            index += 1
        return name

    def _resolve_seed(self, seed: int | None) -> int:
        if seed is None:
            return self.seed
        if seed < 1:
            raise ValueError("Seed must be positive.")
        return seed

    def _prepare_ensembles(
        self, query: Query, seed: int, use_struct_encoder: bool
    ) -> tuple[list[ApoEnsemble], list[ApoEnsemble]]:
        apos, priors = self.runner.load_apo_and_prior(query)
        for index, entry in enumerate(query.protein_entries):
            if entry.apo:
                continue
            prefix = apo_output_prefix(index + 1, multimer=isinstance(entry, ProteinPair))
            sequence = (
                (entry.sequence1, entry.sequence2)
                if isinstance(entry, ProteinPair)
                else entry.sequence
            )
            prediction = self.runner.apo_runner.predict(
                f"{query.name}_{prefix}",
                sequence,
                seeds=[seed * 10 + i for i in range(1, self.num_apos + 1)],
            )
            apos[index], priors[index] = prediction.apos, prediction.priors

        if use_struct_encoder:
            for ensemble in apos:
                for apo in ensemble:
                    self.runner.tokenize_apo(apo)
        return apos, priors

    def _build_input(
        self,
        entry: LigandSequence | ProteinSequence | ProteinPair,
        seed: int,
        mode: Mode,
        binder_ensembles: tuple[list[ApoEnsemble], list[ApoEnsemble]] | None = None,
    ) -> InferenceInput:
        """Combine the cached target and binder on the model device."""
        # Structure results expose mutable inputs. Keep the cache private.
        target = self._target if mode == "affinity_only" else copy.deepcopy(self._target)
        query = Query(
            name=target.query.name,
            sequences=[*target.query.sequences, entry],
            bonds=target.query.bonds,
        )
        apos, priors = target.apos, target.priors
        if binder_ensembles is not None:
            binder_apos, binder_priors = binder_ensembles
            apos = apos + binder_apos
            priors = priors + binder_priors

        item = self.runner.input_pipeline.build_input(
            query,
            seed,
            num_samples=0 if mode == "affinity_only" else self.num_samples,
            apos=apos,
            priors=priors,
            prefix=target.ref_struct,
        )
        return item._replace(f_input=item.f_input.to(self.runner.device))

    def _encode_component(
        self, f_input: FoldingInput, *, use_struct_encoder: bool
    ) -> _ComponentEncoding:
        """Encode one component independently of its binding partner."""
        model = self.runner.model
        batch = f_input.add_batch_dim()
        with torch.autocast(f_input.device.type, dtype=torch.bfloat16):
            if use_struct_encoder:
                encoded = model.encode_input(batch)
            else:
                sequence = model._encode_sequence_single(batch)
                encoded = EncoderOutput(sequence, sequence, {})
            update = model.apo_module(batch, feature_taps=encoded.apo_features)
        return _ComponentEncoding(
            encoded.lm_single,
            encoded.sequence_single,
            encoded.apo_features,
            update,
        )

    def _assemble_encoding(
        self,
        item: InferenceInput,
        binder: _ComponentEncoding | None,
        mode: Mode,
    ) -> _ComponentEncoding:
        """Place protein features in the padded complex layout."""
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
        apo_update = target.apo_update.new_zeros((1, n, n, target.apo_update.shape[-1]))
        features = {}
        for part, start, end in parts:
            src, dst = slice(0, end - start), slice(start, end)
            lm_single[:, dst] = part.lm_single[:, src]
            sequence_single[:, dst] = part.sequence_single[:, src]
            apo_update[:, dst, dst] = part.apo_update[:, src, src]

            if mode == "affinity_only":
                continue

            # Cross-component pairs and missing candidate slots stay masked.
            for name, value in part.apo_features.items():
                is_pair = name in ("apo_pair", "apo_pair_mask")
                if name not in features:
                    layout = (1, k, n, n) if is_pair else (1, k, n)
                    channels = value.shape[len(layout) :]
                    features[name] = value.new_zeros((*layout, *channels))

                slots = slice(0, value.shape[1])
                if is_pair:
                    features[name][:, slots, dst, dst] = value[:, :, src, src]
                else:
                    features[name][:, slots, dst] = value[:, :, src]

        return _ComponentEncoding(lm_single, sequence_single, features, apo_update)

    @staticmethod
    def _select_apo_features(
        f_input: FoldingInput,
        features: dict[str, torch.Tensor],
        assignment: dict[int, int],
    ) -> dict[str, torch.Tensor]:
        """Select the apo candidate assigned to each chain in one complex."""
        if f_input.token.apo_repr_mask.shape[2] == 1:
            return dict(features)
        indices = _chain_candidate_indices(f_input, [assignment], f_input.token.asym_id)
        # Features are [B, K, N, ...]. Both tokens in a valid pair share the row's apo.
        return {
            name: _gather_apo(value.transpose(1, 2), indices).transpose(1, 2)
            for name, value in features.items()
        }

    def _run_apo_branch(
        self,
        branch: FoldingInput,
        encoded: _ComponentEncoding,
        features: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Recycle the complex with one selected apo per group."""
        model = self.runner.model
        if encoded.apo_features["apo_pair"].shape[1] == 1:
            single = encoded.lm_single
            update = encoded.apo_update
        else:
            single = encoded.sequence_single
            if "apo_single" in features:
                single = single + model.prot_struct_to_s_lm(features["apo_single"][:, 0])
            # Selected features have one candidate and are already masked.
            update = model.apo_module.linear_out(torch.relu(features["apo_pair"][:, 0]))

        _, pair = model.input_embedder(branch)
        pair = pair + update
        return model._recycle(branch, 2, single, pair)

    def _run_apo_adapter(
        self,
        f_input: FoldingInput,
        encoded: _ComponentEncoding,
        z: torch.Tensor,
    ) -> ApoOutput:
        """Build confidence evidence and optionally mix cached apo branches."""
        model = self.runner.model
        devices = [f_input.device]
        with torch.random.fork_rng(devices=devices):
            branches, valid, assignments = make_apo_branches(f_input, cap=3)
            pairs, taps = [], []
            for branch, assignment in zip(branches, assignments[0], strict=True):
                features = self._select_apo_features(
                    f_input, encoded.apo_features, assignment
                )
                if model.use_apo_adapter:
                    with torch.random.fork_rng(devices=devices):
                        pairs.append(self._run_apo_branch(branch, encoded, features))
                taps.append(
                    fill_missing_apo_features(features, branch, encoded.lm_single)
                )
            context = build_apo_context(f_input, branches, valid, taps, z)
            if model.use_apo_adapter:
                z = model.apo_repr_mix.structure_z(z, torch.stack(pairs, dim=1), valid)
            return ApoOutput(z, context)

    def _predict(
        self,
        item: InferenceInput,
        mode: Mode,
        binder: _ComponentEncoding | None = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Run the trunk and requested heads with the per-call seed."""
        model = self.runner.model
        encoded = self._assemble_encoding(item, binder, mode)
        batch = item.f_input.add_batch_dim()
        with (
            torch.random.fork_rng(devices=[self.runner.device]),
            torch.autocast(self.runner.device.type, dtype=torch.bfloat16),
        ):
            torch.manual_seed(item.seed)
            single, pair = model.input_embedder(batch)
            pair = pair + encoded.apo_update
            z = model._recycle(batch, self.num_recycles, encoded.lm_single, pair).float()
            del pair

            out = {}
            if mode != "structure":
                out = model.run_affinity_head(batch, single, encoded.lm_single, z)

            if mode != "affinity_only":
                apo = self._run_apo_adapter(batch, encoded, z)
                with torch.autocast(batch.device.type, enabled=False):
                    out["diffusion"] = model.diffusion_head.sample_structure(
                        batch,
                        single,
                        apo.structure_pair,
                        self.num_steps,
                        self.num_samples,
                        chunk_size=10,
                    )
                out["confidence"] = model.confidence_head(
                    batch,
                    single,
                    encoded.lm_single,
                    z,
                    out["diffusion"]["coordinates"],
                    apo_context=apo.context,
                    apo_relation=model.apo_repr_mix.confidence_relation,
                )

        return {
            head: {name: value.squeeze(0) for name, value in outputs.items()}
            for head, outputs in out.items()
        }

    def _structure_result(
        self,
        item: InferenceInput,
        out: dict[str, dict[str, torch.Tensor]],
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
            settings={
                "version": __version__,
                "seed": item.seed,
                "num_samples": self.num_samples,
                "num_recycles": self.num_recycles,
                "num_steps": self.num_steps,
                "use_apo_adapter": model.use_apo_adapter,
                "compute_affinity": affinity is not None,
                "use_struct_encoder": model.prot_struct_encoder is not None,
                "use_target_struct_encoder": self.use_target_struct_encoder,
                "use_binder_struct_encoder": self.use_binder_struct_encoder,
                "use_rna_encoder": model.rna_seq_encoder is not None,
                "cpu_offload": model.cpu_offload,
            },
            apo_settings={
                "version": version("atlasfold"),
                "seed": item.seed,
                "target_seed": self.seed,
                "num_apos": self.num_apos,
                **asdict(self.runner.apo_config),
            },
        )


class KFoldLigandScorer(_KFoldScorer):
    """Score ligand SMILES against a fixed protein target."""

    def __init__(
        self,
        target: str | Path | Query,
        *,
        mode: Mode = "structure",
        seed: int = 42,
        num_apos: int = 1,
        num_samples: int = 1,
        num_recycles: int = 3,
        num_steps: int = 100,
        use_struct_encoder: bool = True,
        use_apo_adapter: bool = False,
        device: str | torch.device = "cuda",
        model: KFold | None = None,
    ) -> None:
        """Prepare the target. Affinity modes require one protein chain."""
        query = _load_target(target)
        self._supports_affinity = (
            len(query.sequences) == 1
            and isinstance(query.sequences[0], ProteinSequence)
            and len(query.sequences[0].id) == 1
            and not query.bonds
        )
        self._validate_mode(mode)
        self.mode = mode
        super().__init__(
            query,
            seed=seed,
            num_apos=num_apos,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
            use_target_struct_encoder=use_struct_encoder,
            use_binder_struct_encoder=False,
            use_apo_adapter=use_apo_adapter,
            device=device,
            model=model,
            release_apo_models=True,
        )
        if model is None:
            self.runner.model.prot_seq_encoder.cpu()
            if not self.runner.model.use_apo_adapter:
                self.runner.model.apo_module.cpu()

        self._ligand_id = self._chain_id("L")

    def _validate_mode(self, mode: Mode) -> None:
        if mode not in ("structure", "structure+affinity", "affinity_only"):
            raise ValueError(f"Unknown prediction mode: {mode}")
        if mode != "structure" and not self._supports_affinity:
            raise ValueError(
                "Affinity requires one protein chain and one noncovalent ligand."
            )

    @torch.inference_mode()
    def __call__(
        self,
        smiles: str,
        *,
        seed: int | None = None,
        mode: Mode | None = None,
    ) -> FoldingResult | dict[str, float]:
        """Return a folding result or a score dictionary for affinity_only."""
        seed = self._resolve_seed(seed)
        mode = self.mode if mode is None else mode
        self._validate_mode(mode)
        entry = LigandSequence(id=[self._ligand_id], smiles=smiles)
        item = self._build_input(entry, seed, mode)
        out = self._predict(item, mode)

        affinity = None
        if mode != "structure":
            affinity = {name: value.item() for name, value in out["affinity"].items()}
            if mode == "affinity_only":
                return affinity
        return self._structure_result(item, out, affinity)


class KFoldProteinScorer(_KFoldScorer):
    """Score protein sequences against a fixed protein target."""

    def __init__(
        self,
        target: str | Path | Query,
        *,
        seed: int = 42,
        num_apos: int = 1,
        num_samples: int = 1,
        num_recycles: int = 3,
        num_steps: int = 100,
        use_target_struct_encoder: bool = True,
        use_binder_struct_encoder: bool = True,
        use_apo_adapter: bool = False,
        device: str | torch.device = "cuda",
        model: KFold | None = None,
    ) -> None:
        """Prepare the target and configure binder encoding."""
        super().__init__(
            _load_target(target),
            seed=seed,
            num_apos=num_apos,
            num_samples=num_samples,
            num_recycles=num_recycles,
            num_steps=num_steps,
            use_target_struct_encoder=use_target_struct_encoder,
            use_binder_struct_encoder=use_binder_struct_encoder,
            use_apo_adapter=use_apo_adapter,
            device=device,
            model=model,
            release_apo_models=False,
        )

    def _encode_binder(self, item: InferenceInput) -> _ComponentEncoding:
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
    def __call__(
        self, sequence: str | tuple[str, str], *, seed: int | None = None
    ) -> FoldingResult:
        """Score one sequence or a pair of sequences sharing an apo frame."""
        seed = self._resolve_seed(seed)
        if isinstance(sequence, str):
            entry = ProteinSequence(id=[self._chain_id("B")], sequence=sequence)
        elif isinstance(sequence, tuple) and len(sequence) == 2:
            entry = ProteinPair(
                id1=[self._chain_id("H")],
                id2=[self._chain_id("L")],
                sequence1=sequence[0],
                sequence2=sequence[1],
            )
        else:
            raise ValueError("Expected one protein sequence or a pair of sequences.")

        query = Query(name=self._target.query.name, sequences=[entry])
        with torch.random.fork_rng(devices=[self.runner.device]):
            ensembles = self._prepare_ensembles(
                query, seed, self.use_binder_struct_encoder
            )

        item = self._build_input(entry, seed, "structure", ensembles)
        out = self._predict(item, "structure", self._encode_binder(item))
        return self._structure_result(item, out)
