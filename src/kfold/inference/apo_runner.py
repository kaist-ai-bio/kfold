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

"""Load, predict, and save apo structures independently of K-Fold."""

import gc
import io
import json
import logging
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import torch
import yaml
from atlasfold.data.template_input import (
    ChainTemplates,
    TemplateInput,
    resolve_templates,
)
from atlasfold.data.template_search import (
    TemplateSearch,
    _filter_hits,
    _normalize_sequence,
    _profile,
)
from atlasfold.pretrained import load_model as load_atlasfold
from atlasfold.runner import SamplingConfig
from atlasfold.runner_multimer import MultimerFoldingRunner, MultimerInput
from atlaslm import AtlasLM
from atlaslm.pretrained import load_model as load_atlaslm
from numpy.typing import NDArray

from kfold.data.utils.io.structure import _read_protein_chain, read_gemmi_structure
from kfold.inference.query import ProteinPair, ProteinSequence, Template
from kfold.inference.utils import (
    align_sequences,
    atom14_to_atom37,
    write_protein_pdbs,
)

logger = logging.getLogger(__name__)


@dataclass
class ApoConfig:
    """AtlasFold-M apo generation and template search settings."""

    max_tokens_per_batch: int = 1024
    num_recycles: int = 3
    mlm_prob: float = 0.15
    num_samples: int = 5
    num_steps: int | Literal["dynamic"] = "dynamic"
    template_search: bool = False
    template_dir: Path | None = None
    pdb_seqres: Path | None = None
    template_root_dir: Path | None = None
    max_template_date: date = date(2021, 9, 30)
    template_search_cpus: int = 8

    def __post_init__(self) -> None:
        for name in (
            "max_tokens_per_batch",
            "num_recycles",
            "num_samples",
            "template_search_cpus",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if type(self.mlm_prob) not in (int, float) or not 0 < self.mlm_prob <= 1:
            raise ValueError("mlm_prob must be a number greater than 0 and at most 1.")
        if self.num_steps != "dynamic" and (
            type(self.num_steps) is not int or self.num_steps < 1
        ):
            raise ValueError("num_steps must be 'dynamic' or a positive integer.")
        if type(self.template_search) is not bool:
            raise ValueError("template_search must be a boolean.")
        for name in ("template_dir", "pdb_seqres", "template_root_dir"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Path):
                raise ValueError(f"{name} must be a Path or None.")
        if not isinstance(self.max_template_date, date) or isinstance(
            self.max_template_date, datetime
        ):
            raise ValueError("max_template_date must be a date.")

    def validate_paths(self) -> None:
        """Check that configured template search directories and files exist."""
        if self.template_dir is not None and not self.template_dir.is_dir():
            raise NotADirectoryError(
                f"template_dir does not exist or is not a directory: {self.template_dir}"
            )
        if self.pdb_seqres is not None and not self.pdb_seqres.is_file():
            raise FileNotFoundError(
                f"pdb_seqres does not exist or is not a file: {self.pdb_seqres}"
            )

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary of apo configuration values."""
        data = asdict(self)
        for name in ("template_dir", "pdb_seqres", "template_root_dir"):
            if data[name] is not None:
                data[name] = str(data[name])
        data["max_template_date"] = self.max_template_date.isoformat()
        return data

    @classmethod
    def load(cls, path: str | Path) -> "ApoConfig":
        """Load and validate YAML overrides, retaining omitted settings' defaults.

        Parameters
        ----------
        path : str | Path
            YAML file containing apo settings.

        Returns
        -------
        ApoConfig
            Validated settings.

        Raises
        ------
        ValueError
            The configuration has invalid fields, types, or values.
        """
        path = Path(path)
        if path.suffix not in {".yaml", ".yml"}:
            raise ValueError("Apo configuration must be a YAML file.")
        with path.open() as f:
            overrides = yaml.safe_load(f)
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, dict) or any(
            not isinstance(key, str) for key in overrides
        ):
            raise ValueError("Apo configuration must be a mapping with string keys.")
        if unknown := overrides.keys() - {item.name for item in fields(cls)}:
            raise ValueError(f"Unknown apo settings: {sorted(unknown)}.")
        for name in ("template_dir", "pdb_seqres", "template_root_dir"):
            if name not in overrides or overrides[name] is None:
                continue
            value = overrides[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty path string.")
            expanded = Path(value).expanduser()
            overrides[name] = (
                expanded if expanded.is_absolute() else (path.parent / expanded).resolve()
            )
        if isinstance(overrides.get("max_template_date"), str):
            overrides["max_template_date"] = date.fromisoformat(
                overrides["max_template_date"]
            )
        return cls(**overrides)


@dataclass
class ApoChain:
    sequence: str
    coordinates: NDArray[np.float32]  # (L, 37, 3)
    b_factors: NDArray[np.float32]  # (L, 37)
    bb_tokens: NDArray[np.int64] | None = None  # (L,)
    fa_tokens: NDArray[np.int64] | None = None  # (L,)


@dataclass
class ApoMultimer:
    chain1: ApoChain
    chain2: ApoChain


@dataclass
class ApoPrediction:
    """Ranked prediction ensembles for one named apo target."""

    name: str
    apos: list[ApoChain] | list[ApoMultimer]
    priors: list[ApoChain] | list[ApoMultimer]
    metadata: list[dict]  # One record per prior in ranked order.
    templates: dict[str, list[dict]] | None = None


def apo_output_prefix(sequence_index: int, *, multimer: bool) -> str:
    """Return a monomer/multimer filename prefix for a 1-based query position."""
    if sequence_index < 1:
        raise ValueError("sequence_index must be a positive, 1-based query position.")
    return f"{'multimer' if multimer else 'monomer'}-{sequence_index}"


def save_apo_and_prior(
    result: ApoPrediction,
    out_dir: Path,
    sequence_index: int,
) -> tuple[Path, Path]:
    """Save one entry's apo and prior ensembles and return their absolute paths.

    Parameters
    ----------
    result : ApoPrediction
        Ranked apo and prior predictions with AtlasFold-M confidence metadata.
    out_dir : Path
        Query/seed output directory.
    sequence_index : int
        One-based position in query.sequences, shared across monomers and multimers.

    Returns
    -------
    tuple[Path, Path]
        Absolute paths to the saved apo and prior PDB files.
    """
    # Validate ensembles and resolve their shared output naming.
    apos, priors = result.apos, result.priors
    if not apos or not priors:
        raise ValueError("Cannot save an empty apo/prior ensemble.")
    prefix = apo_output_prefix(sequence_index, multimer=isinstance(apos[0], ApoMultimer))
    apo_dir = out_dir.resolve() / "apo"
    apo_dir.mkdir(parents=True, exist_ok=True)
    paths = (apo_dir / f"{prefix}_apo.pdb", apo_dir / f"{prefix}_prior.pdb")
    templates_path = apo_dir / f"{prefix}_templates.json"
    if result.templates:
        templates_path.write_text(json.dumps(result.templates, indent=2) + "\n")
    else:
        templates_path.unlink(missing_ok=True)

    # Convert candidates into PDB models, preserving paired chains together.
    apo_metadata = [record for record in result.metadata if record["rank_in_seed"] == 1]
    for predictions, records, path in zip(
        (apos, priors), (apo_metadata, result.metadata), paths, strict=True
    ):
        models = []
        metadata = []
        for prediction, record in zip(predictions, records, strict=True):
            metadata.append({"model": len(models) + 1, **record})
            if isinstance(prediction, ApoMultimer):
                chains = (prediction.chain1, prediction.chain2)
            else:
                chains = (prediction,)
            models.append(
                [(chain.sequence, chain.coordinates, chain.b_factors) for chain in chains]
            )
        write_protein_pdbs(models, path)
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return paths


def _load_chain(raw_chain, sequence: str) -> ApoChain:
    """Align atom37 coordinates and B-factors to the query sequence."""
    source_sequence, coordinates, b_factors = _read_protein_chain(raw_chain)
    target_indices, source_indices = align_sequences(sequence, source_sequence)
    aligned_coords = np.full((len(sequence), 37, 3), np.nan, dtype=np.float32)
    aligned_b_factors = np.full((len(sequence), 37), np.nan, dtype=np.float32)
    aligned_coords[target_indices] = coordinates[source_indices]
    aligned_b_factors[target_indices] = b_factors[source_indices]
    return ApoChain(sequence, aligned_coords, aligned_b_factors)


def load_monomer_apo(path: Path, sequence: str) -> list[ApoChain]:
    return [
        _load_chain(model.subchains()[0], sequence)
        for model in read_gemmi_structure(path)
    ]


def load_multimer_apo(path: Path, sequence1: str, sequence2: str) -> list[ApoMultimer]:
    predictions = []
    for model in read_gemmi_structure(path):
        chain1, chain2 = model
        predictions.append(
            ApoMultimer(_load_chain(chain1, sequence1), _load_chain(chain2, sequence2))
        )
    return predictions


ApoInputLike: TypeAlias = (
    MultimerInput
    | tuple[str, str | Sequence[str]]
    | tuple[str, str | Sequence[str], ChainTemplates | None]
)


def resolve_num_steps(num_steps: int | Literal["dynamic"], chains: Sequence[str]) -> int:
    """Resolve diffusion step count for single-chain or multimer AtlasFold-M inputs."""
    if type(num_steps) is int:
        return num_steps
    if sum(len(chain) for chain in chains) <= 512:
        return 50
    return 100


def _sample_ranking_score(sample) -> float:
    """Score single-chain predictions by avg_plddt and multimers by ranking_score."""
    if len(sample.chains) == 1:
        return float(sample.avg_plddt)
    return float(sample.ranking_score)


class ApoRunner:
    def __init__(
        self,
        device: torch.device | str = "cuda",
        *,
        kernel_backend: str = "auto",
        config: ApoConfig | None = None,
        cache_dir: str | Path | None = None,
        lm: AtlasLM | None = None,
        verbose: bool = True,
    ) -> None:
        """K-Fold apo structure generator using AtlasFold-Multimer.

        Parameters
        ----------
        device : torch.device | str
            Model device.
        kernel_backend : str
            AtlasFold kernel backend: auto (default), torch, cuequiv, or triton.
            With auto, use AtlasFold automatic selection. None is not accepted.
        config : ApoConfig | None
            Apo generation and template search settings.
        cache_dir : str | Path | None
            Hugging Face cache directory.
        lm : AtlasLM | None
            Existing AtlasLM to share; otherwise load it.
        verbose : bool
            Emit model-loading logs.
        """
        self.device = torch.device(device)
        if kernel_backend not in ("auto", "torch", "triton", "cuequiv"):
            raise ValueError(
                f"Unknown kernel_backend {kernel_backend!r}. "
                "Expected 'auto', 'torch', 'triton', or 'cuequiv'."
            )
        self.kernel_backend = kernel_backend
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.config: ApoConfig = config if config is not None else ApoConfig()
        self.verbose: bool = verbose

        # Share one AtlasLM; AtlasFold-M is loaded on its first use.
        if lm is None:
            self._log("Loading AtlasLM.")
            lm = load_atlaslm(device=self.device, cache_dir=self.cache_dir)
        self.lm = lm
        self._runner: MultimerFoldingRunner | None = None
        self._template_search: TemplateSearch | None = None

    def _log(self, message: str, *args: object) -> None:
        if self.verbose:
            logger.info(message, *args)

    def load_model(self) -> MultimerFoldingRunner:
        """Load AtlasFold-Multimer, reusing it across prediction calls.

        Returns
        -------
        MultimerFoldingRunner
            Runner for AtlasFold-Multimer.
        """
        # K-Fold may have offloaded the shared AtlasLM since the last prediction.
        self.lm.to(self.device)
        if self._runner is None:
            self._log("Loading AtlasFold-Multimer.")
            model = load_atlasfold(
                "atlasfold-m",
                self.device,
                kernel=self.kernel_backend,
                cache_dir=self.cache_dir,
                lm=self.lm,
            )
            self._runner = MultimerFoldingRunner(model)
        return self._runner

    def unload_models(self) -> None:
        """Release cached folding models and unused CUDA memory, retaining AtlasLM.

        Prediction iterators must be exhausted or closed before unloading.
        """
        if self._runner is not None:
            self._runner = None
            gc.collect()
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()

    def resolve_templates(
        self, name: str, entry: ProteinSequence | ProteinPair
    ) -> ChainTemplates | None:
        """Resolve or search templates for one protein entry using ApoConfig."""
        if (
            entry_needs_template_search(entry, self.config.template_search)
            and self._template_search is None
        ):
            self._template_search = build_template_search(
                self.config, cache_dir=self.cache_dir
            )
        return resolve_entry_templates(
            name,
            entry,
            template_search=self.config.template_search,
            searcher=self._template_search,
        )

    def predict(
        self,
        name: str,
        sequence: str | Sequence[str],
        seeds: list[int],
        *,
        templates: ChainTemplates | None = None,
    ) -> ApoPrediction:
        """Generate ranked apo and prior predictions for one target.

        Parameters
        ----------
        name : str
            Target name passed to AtlasFold-Multimer.
        sequence : str | Sequence[str]
            A monomer sequence or sequence pair.
        seeds : list[int]
            Generation seeds in output order.
        templates : ChainTemplates | None
            Optional resolved per-chain templates.

        Returns
        -------
        ApoPrediction
            Best apo per seed and all prior predictions, ordered by seed and
            descending ranking score within each seed.
        """
        return next(self.predict_iter([(name, sequence, templates)], seeds))

    def predict_iter(
        self,
        inputs: Sequence[ApoInputLike],
        seeds: list[int],
    ) -> Iterator[ApoPrediction]:
        """Yield one target's ranked apo and prior predictions at a time.

        Parameters
        ----------
        inputs : Sequence[ApoInputLike]
            Named targets with a sequence or chain list and optional templates.
            AtlasFold-M processes length buckets in ascending order.
        seeds : list[int]
            Generation seeds shared by every target in this call.

        Yields
        ------
        ApoPrediction
            Ranked apo and prior predictions for one target.
        """
        for batch in self.predict_iter_batch(inputs, seeds):
            yield from batch

    @staticmethod
    def _normalize_inputs(inputs: Sequence[ApoInputLike]) -> list[MultimerInput]:
        normalized: list[MultimerInput] = []
        seen_names: set[str] = set()
        for item in inputs:
            if isinstance(item, MultimerInput):
                if isinstance(item.chains, str):
                    raise ValueError(
                        "MultimerInput.chains must be a sequence of chain strings, "
                        "not str."
                    )
                name = item.name
                chains = list(item.chains)
                templates = item.templates
            else:
                name, sequence, *rest = item
                if len(rest) > 1:
                    raise ValueError(
                        "Input tuple must have 2 or 3 elements: "
                        "(name, sequence[, templates])."
                    )
                templates = rest[0] if rest else None
                chains = [sequence] if isinstance(sequence, str) else list(sequence)
            if len(chains) not in (1, 2):
                raise ValueError(
                    "ApoRunner supports 1 or 2 protein chains per target, "
                    f"got {len(chains)}."
                )
            if name in seen_names:
                raise ValueError(f"Duplicate target name: {name!r}.")
            seen_names.add(name)
            normalized.append(MultimerInput(name, chains, templates))
        return normalized

    def predict_iter_batch(
        self,
        inputs: Sequence[ApoInputLike],
        seeds: list[int],
    ) -> Iterator[list[ApoPrediction]]:
        """Yield predictions together for each AtlasFold-M model batch.

        Parameters
        ----------
        inputs : Sequence[ApoInputLike]
            Named targets with a sequence or chain list and optional templates.
        seeds : list[int]
            Generation seeds shared by every target.

        Yields
        ------
        list[ApoPrediction]
            Ranked apo and prior ensembles for one batch.
        """
        if len(inputs) == 0:
            raise ValueError("Empty inputs list.")

        runner = self.load_model()
        normalized = self._normalize_inputs(inputs)
        templates_by_name = {item.name: item.templates for item in normalized}

        # Group by diffusion step count so dynamic single-chain steps batch cleanly.
        inputs_by_steps: dict[int, list[MultimerInput]] = {}
        for item in normalized:
            steps = resolve_num_steps(self.config.num_steps, item.chains)
            inputs_by_steps.setdefault(steps, []).append(item)

        for steps, step_inputs in inputs_by_steps.items():
            for outputs in runner.fold_iter_batch(
                step_inputs,
                seeds=seeds,
                num_recycles=self.config.num_recycles,
                mlm_prob=self.config.mlm_prob,
                num_samples=self.config.num_samples,
                sampling_config=SamplingConfig(num_steps=steps),
                max_tokens_per_batch=self.config.max_tokens_per_batch,
            ):
                batch = []
                for out in outputs:
                    apos, priors, metadata = [], [], []
                    # Preserve seed order and rank candidates within each seed.
                    for seed in seeds:
                        samples = [
                            sample for (s, _), sample in out.outputs.items() if s == seed
                        ]
                        samples.sort(
                            key=lambda sample: (
                                -_sample_ranking_score(sample),
                                sample.sample_index,
                            )
                        )
                        # Convert native atom14 predictions into K-Fold atom37 candidates.
                        predictions = []
                        for rank, sample in enumerate(samples, start=1):
                            metadata.append(
                                {
                                    "seed": seed,
                                    "sample_index": sample.sample_index,
                                    "rank_in_seed": rank,
                                    "ranking_score": float(sample.ranking_score),
                                    "confidence_scores": sample.confidence_scores,
                                }
                            )
                            chains = []
                            for chain in sample.chains:
                                coords, b_factors = atom14_to_atom37(chain)
                                chains.append(ApoChain(chain.sequence, coords, b_factors))
                            prediction = (
                                ApoMultimer(*chains) if len(chains) > 1 else chains[0]
                            )
                            predictions.append(prediction)
                        # Keep the best candidate as apo and all candidates as priors.
                        apos.append(predictions[0])
                        priors.extend(predictions)
                    batch.append(
                        ApoPrediction(
                            out.name,
                            apos,
                            priors,
                            metadata,
                            templates=summarize_templates(
                                templates_by_name.get(out.name)
                            ),
                        )
                    )
                yield batch


def entry_needs_template_search(
    entry: ProteinSequence | ProteinPair, template_search: bool
) -> bool:
    """Return whether any chain of an entry requires HMMER template search."""
    if entry.apo is not None:
        return False
    return any(
        msa is not None or (templates is None and template_search)
        for _, _, templates, msa in _iter_entry_chains(entry)
    )


def entry_has_template_work(
    entry: ProteinSequence | ProteinPair, template_search: bool
) -> bool:
    """Return whether an entry needs template search or explicit template resolution."""
    if entry.apo is not None:
        return False
    return entry_needs_template_search(entry, template_search) or any(
        bool(templates) for _, _, templates, _ in _iter_entry_chains(entry)
    )


def build_template_search(
    config: ApoConfig, cache_dir: Path | None = None
) -> TemplateSearch:
    """Create a TemplateSearch instance configured from ApoConfig."""
    config.validate_paths()
    return TemplateSearch(
        template_dir=config.template_dir,
        pdb_seqres=config.pdb_seqres,
        root_dir=config.template_root_dir,
        cache_dir=cache_dir,
        max_template_date=config.max_template_date,
        cpus=config.template_search_cpus,
    )


def resolve_entry_templates(
    name: str,
    entry: ProteinSequence | ProteinPair,
    *,
    template_search: bool = False,
    searcher: TemplateSearch | None = None,
) -> ChainTemplates | None:
    """Resolve explicit, MSA-searched, or sequence-searched templates for an entry."""
    chain_specs = _iter_entry_chains(entry)
    chains = [sequence for _, sequence, _, _ in chain_specs]
    explicit: dict[str, list[TemplateInput]] = {}
    by_chain: dict[str, list[TemplateInput]] = {}
    for chain_id, sequence, templates, msa in chain_specs:
        if templates is not None:
            if templates:
                explicit[chain_id] = [t.to_atlasfold() for t in templates]
        elif msa is not None:
            if searcher is None:
                raise ValueError("TemplateSearch is required for MSA template search.")
            if hits := searcher.search(sequence, msa=msa):
                by_chain[chain_id] = hits
        elif template_search:
            if searcher is None:
                raise ValueError(
                    "TemplateSearch is required for sequence template search."
                )
            if hits := searcher.search(sequence):
                by_chain[chain_id] = hits
    if explicit:
        by_chain.update(resolve_templates(name, chains, explicit))
    return by_chain or None


def summarize_templates(
    templates: ChainTemplates | None,
) -> dict[str, list[dict]] | None:
    """Build JSON-serializable summary records for resolved per-chain templates."""
    if not templates:
        return None
    summary: dict[str, list[dict]] = {}
    for chain_id, hits in templates.items():
        if not hits:
            continue
        records = []
        for hit in hits:
            record: dict[str, object] = {"path": str(hit.path)}
            if hit.chain_id is not None:
                record["chain_id"] = hit.chain_id
            if hit.query_indices is not None:
                record["num_mapped_residues"] = len(hit.query_indices)
            records.append(record)
        summary[chain_id] = records
    return summary or None


def _iter_entry_chains(
    entry: ProteinSequence | ProteinPair,
) -> list[tuple[str, str, list[Template] | None, Path | None]]:
    if isinstance(entry, ProteinPair):
        return [
            ("A", entry.sequence1, entry.templates1, entry.msa1),
            ("B", entry.sequence2, entry.templates2, entry.msa2),
        ]
    return [("A", entry.sequence, entry.templates, entry.msa)]


##################################################
# TOOD: move to AtlasFold codebase
##################################################
def _build_msa_hmm_bytes(item: tuple[str, Path]) -> bytes:
    """Build a plan7 HMM profile from an A3M file and return its binary bytes."""
    from pyhmmer import easel

    query, path = item
    hmm = _profile(path, query, easel.Alphabet.amino())
    buf = io.BytesIO()
    hmm.write(buf, binary=True)
    return buf.getvalue()


def search_templates_batch(
    searcher: TemplateSearch,
    queries: Sequence[tuple[str, Path | None]],
) -> None:
    """Populate searcher's cache in batch using pyhmmer query-level parallelism."""
    pending: dict[tuple[str, Path | None], None] = {}
    for sequence, msa in queries:
        query = _normalize_sequence(sequence)
        if not query:
            raise ValueError("Empty query sequence.")
        path = Path(msa) if msa is not None else None
        key = (query, path)
        if key not in searcher._cache:
            pending[key] = None
    if not pending:
        return

    try:
        from pyhmmer import easel, hmmsearch, plan7
    except ImportError as exc:
        raise ImportError("Template search requires 'pyhmmer>=0.12'.") from exc

    alphabet = easel.Alphabet.amino()
    targets = searcher._load_targets(alphabet)
    seq_keys = [(query, path) for query, path in pending if path is None]
    msa_keys = [(query, path) for query, path in pending if path is not None]

    if seq_keys:
        builder = plan7.Builder(alphabet)
        bg = plan7.Background(alphabet)
        hmms = [
            builder.build(
                easel.TextSequence(name="query", sequence=query).digitize(alphabet), bg
            )[0]
            for query, _ in seq_keys
        ]
        parallel = "queries" if len(hmms) >= searcher.cpus else "targets"
        for (query, path), hits in zip(
            seq_keys,
            hmmsearch(
                hmms,
                targets,
                cpus=searcher.cpus,
                parallel=parallel,
                Z=searcher._total_targets or None,
            ),
            strict=True,
        ):
            searcher._cache[(query, path)] = _filter_hits(
                query, hits, searcher._get_entry, searcher._target_groups
            )

    if msa_keys:
        from pyhmmer import plan7

        if searcher.cpus > 1 and len(msa_keys) > 1:
            workers = min(searcher.cpus, len(msa_keys))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                raw_hmms = list(pool.map(_build_msa_hmm_bytes, msa_keys))
            hmms = [plan7.HMMFile(io.BytesIO(data)).read() for data in raw_hmms]
        else:
            hmms = [_profile(path, query, alphabet) for query, path in msa_keys]
        parallel = "queries" if len(hmms) >= searcher.cpus else "targets"
        for (query, path), hits in zip(
            msa_keys,
            hmmsearch(
                hmms,
                targets,
                cpus=searcher.cpus,
                parallel=parallel,
                Z=searcher._total_targets or None,
                F1=0.1,
                F2=0.1,
                F3=0.1,
                E=100,
                incE=100,
                domE=100,
                incdomE=100,
            ),
            strict=True,
        ):
            searcher._cache[(query, path)] = _filter_hits(
                query, hits, searcher._get_entry, searcher._target_groups
            )
