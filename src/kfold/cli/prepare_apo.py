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

"""Prepare apo inputs across all queries before complex prediction."""

import argparse
import copy
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import gemmi
import torch
from atlasfold.data.template_input import ChainTemplates
from atlasfold.runner_multimer import MultimerInput

from kfold.cli.multigpu import distribute, launch
from kfold.data.utils.io.structure import read_gemmi_structure
from kfold.inference.apo_runner import (
    ApoConfig,
    ApoRunner,
    apo_output_prefix,
    build_template_search,
    entry_has_template_work,
    entry_needs_template_search,
    resolve_entry_templates,
    save_apo_and_prior,
)
from kfold.inference.query import ProteinPair, ProteinSequence, Query, Template

logger = logging.getLogger("apo")


@dataclass
class ApoInput:
    query_name: str
    sequence_index: int
    entry: ProteinSequence | ProteinPair
    templates: ChainTemplates | None = None

    @property
    def name(self) -> str:
        return f"{self.query_name}_{self.output_prefix}"

    @property
    def output_prefix(self) -> str:
        return apo_output_prefix(self.sequence_index, multimer=self.entry.is_multimer)

    @property
    def chains(self) -> tuple[str, ...]:
        """One or two protein chain sequences."""
        if isinstance(self.entry, ProteinPair):
            return self.entry.sequence1, self.entry.sequence2
        return (self.entry.sequence,)

    @property
    def source_key(self) -> tuple:
        """Deduplication key before template search/resolution."""
        if isinstance(self.entry, ProteinPair):
            specs = (
                (_template_spec_key(self.entry.templates1), self.entry.msa1),
                (_template_spec_key(self.entry.templates2), self.entry.msa2),
            )
        else:
            specs = ((_template_spec_key(self.entry.templates), self.entry.msa),)
        return (self.chains, specs)

    @property
    def dedup_key(self) -> tuple:
        """Deduplication key after template resolution."""
        return (self.chains, _resolved_templates_key(self.templates))


def load_apo_config(args: argparse.Namespace) -> ApoConfig:
    """Load ApoConfig YAML if provided and apply CLI overrides."""
    config = ApoConfig.load(args.apo_config) if args.apo_config else ApoConfig()
    overrides = {}
    if getattr(args, "fast", False):
        overrides["fast"] = True
    if getattr(args, "template_search", False):
        overrides["template_search"] = True
    if getattr(args, "template_dir", None) is not None:
        overrides["template_dir"] = args.template_dir.expanduser().resolve()
    if getattr(args, "max_template_date", None) is not None:
        overrides["max_template_date"] = args.max_template_date
    if getattr(args, "template_search_cpus", None) is not None:
        overrides["template_search_cpus"] = args.template_search_cpus
    if overrides:
        config = replace(config, **overrides)
    config.validate_paths()
    return config


def iter_apo_entries(query: Query) -> Iterable[tuple[int, ProteinSequence | ProteinPair]]:
    """Iterate over each protein sequence entry in the query."""
    for index, entry in enumerate(query.sequences, start=1):
        if isinstance(entry, (ProteinSequence, ProteinPair)):
            yield index, entry


def is_apo_prepared(query: Query, save_dir: Path) -> bool:
    """Check for a saved query and completion of each protein sequence entry."""
    if not (save_dir / "query.json").is_file():
        return False
    for index, entry in iter_apo_entries(query):
        prefix = apo_output_prefix(index, multimer=entry.is_multimer)
        if not (save_dir / "apo" / f"{prefix}.done").is_file():
            return False
    return True


def dry_run(args: argparse.Namespace, queries: list[Query]) -> None:
    """Check apo configuration and reusable structures, and report pending jobs."""
    load_apo_config(args)

    if args.share_apo_seeds is not None:
        jobs = [(query, args.out_dir / query.name) for query in queries]
    else:
        jobs = [
            (query, args.out_dir / query.name / f"{query.name}_seed-{seed}")
            for query in queries
            for seed in args.seeds
        ]

    pending = sum(
        args.overwrite or not is_apo_prepared(query, save_dir) for query, save_dir in jobs
    )
    logger.info(
        "Apo preparation: %d jobs pending (%d complete).",
        pending,
        len(jobs) - pending,
    )

    if args.overwrite:
        return

    for query, save_dir in jobs:
        # Validate reusable entries even when other entries are unfinished.
        for index, entry in iter_apo_entries(query):
            prefix = apo_output_prefix(index, multimer=entry.is_multimer)
            if not (save_dir / "apo" / f"{prefix}.done").is_file():
                continue
            for role in ("apo", "prior"):
                path = save_dir / "apo" / f"{prefix}_{role}.pdb"
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Prepared {role} structure does not exist: {path}."
                    )


def run(args: argparse.Namespace, queries: list[Query]) -> None:
    """Prepare apo structures for all queries."""
    start = perf_counter()

    config = load_apo_config(args)

    # Different logic is used for per-seed apo generation vs. shared apo seeds.
    is_shared = args.share_apo_seeds is not None
    if is_shared:
        # Shared apo seeds require only one job per query.
        jobs = [(query, None, args.out_dir / query.name) for query in queries]
    else:
        if not 1 <= args.num_apos <= 5:
            raise ValueError("Number of generated apos must be between 1 and 5.")

        # Prepare a list of jobs for each query and inference seed
        jobs = [
            (query, seed, args.out_dir / query.name / f"{query.name}_seed-{seed}")
            for query in queries
            for seed in args.seeds
        ]

    # Exclude fully prepared query/seed jobs unless overwriting.
    num_jobs = len(jobs)
    jobs = [
        (query, seed, save_dir)
        for query, seed, save_dir in jobs
        if args.overwrite or not is_apo_prepared(query, save_dir)
    ]

    # Group generation inputs by inference seed; None denotes shared apos.
    inputs: dict[int | None, list[ApoInput]] = {}
    for query, seed, save_dir in jobs:
        apo_dir = save_dir / "apo"
        apo_dir.mkdir(parents=True, exist_ok=True)

        if args.overwrite:
            # Invalidate every entry before rewriting any structures.
            for path in apo_dir.glob("*.done"):
                path.unlink()

        for index, entry in iter_apo_entries(query):
            prefix = apo_output_prefix(index, multimer=entry.is_multimer)
            done = apo_dir / f"{prefix}.done"
            # Reuse completed entries within a partially prepared job.
            if done.is_file() and not args.overwrite:
                continue
            if entry.apo:
                # Save provided apo/prior structures and mark them as complete.
                prior_paths = entry.prior if entry.prior is not None else entry.apo
                _save_pdb_ensemble(entry.apo, apo_dir / f"{prefix}_apo.pdb")
                _save_pdb_ensemble(prior_paths, apo_dir / f"{prefix}_prior.pdb")
                (apo_dir / f"{prefix}_templates.json").unlink(missing_ok=True)
                done.touch()
            else:
                # Queue this entry for apo generation in the GPU workers.
                inputs.setdefault(seed, []).append(
                    ApoInput(query_name=query.name, sequence_index=index, entry=entry)
                )

    if inputs:
        _resolve_queued_templates(inputs, config, args.cache_dir)

    num_entries = sum(
        len({item.dedup_key for item in items}) for items in inputs.values()
    )
    logger.info(
        "Apo preparation: %d jobs pending (%d complete); GPUs %s.",
        len(jobs),
        num_jobs - len(jobs),
        args.gpu_ids[:num_entries],
    )

    # Generate the remaining apo entries in GPU workers.
    if inputs:
        worker_inputs = _distribute_inputs(inputs, len(args.gpu_ids), args.distribution)
        launch(
            partial(_worker, config=config),
            args,
            worker_inputs,
            stage="Apo preparation",
        )

    # Save prepared queries and settings after apo generation.
    for query, seed, save_dir in jobs:
        apo_dir = save_dir.resolve() / "apo"
        prepared = copy.deepcopy(query)
        for index, entry in iter_apo_entries(prepared):
            prefix = apo_output_prefix(index, multimer=entry.is_multimer)
            # Clear template/MSA fields before assigning generated or copied apo paths.
            _clear_template_and_msa_fields(entry)
            entry.apo = [apo_dir / f"{prefix}_apo.pdb"]
            entry.prior = [apo_dir / f"{prefix}_prior.pdb"]
        prepared.save(save_dir / "query.json")

        # Save the apo settings
        if is_shared:
            assert seed is None
            apo_seeds = args.share_apo_seeds
        else:
            assert seed is not None
            apo_seeds = [seed * 10 + i for i in range(1, args.num_apos + 1)]
        settings = {
            "version": version("atlasfold"),
            "apo_seeds": apo_seeds,
            **config.to_dict(),
        }
        with open(save_dir / "apo_setting.json", "w") as f:
            json.dump(settings, f, indent=2)

    logger.info("Apo preparation complete in %.1f s.", perf_counter() - start)


def _distribute_inputs(
    inputs: dict[int | None, list[ApoInput]], num_gpus: int, method: str
) -> list[dict[int | None, list[ApoInput]]]:
    """Distribute (chains/templates, CLI seed) pairs, keeping duplicates together."""
    entries = {
        (item.dedup_key, seed): item for seed, items in inputs.items() for item in items
    }
    ordered_entries = sorted(
        entries,
        key=lambda key: (
            len(entries[key].entry),
            entries[key].entry.kind,
            entries[key].query_name,
            entries[key].sequence_index,
        ),
    )
    entry_order = {key: index for index, key in enumerate(ordered_entries)}
    num_workers = min(num_gpus, len(entries))
    costs = [len(entries[key].entry) ** 2 for key in ordered_entries]
    groups = distribute(costs, num_workers, method)
    entry_ranks = {index: rank for rank, group in enumerate(groups) for index in group}
    worker_inputs: list[dict[int | None, list[ApoInput]]] = [
        {} for _ in range(num_workers)
    ]
    for seed, items in inputs.items():
        for item in sorted(items, key=lambda item: entry_order[(item.dedup_key, seed)]):
            rank = entry_ranks[entry_order[(item.dedup_key, seed)]]
            worker_inputs[rank].setdefault(seed, []).append(item)
    return worker_inputs


def _worker(
    gpu_id: int,
    args: argparse.Namespace,
    inputs: dict[int | None, list[ApoInput]],
    *,
    config: ApoConfig,
) -> None:
    try:
        # Initialize the shared language model before loading AtlasFold-Multimer.
        work = "apo runner initialization"
        runner = ApoRunner(
            torch.device("cuda", gpu_id),
            kernel_backend=args.kernel_backend,
            config=config,
            cache_dir=args.cache_dir,
            verbose=False,
        )

        total = sum(len(items) for items in inputs.values())
        unique_total = sum(
            len({item.dedup_key for item in items}) for items in inputs.values()
        )
        completed = 0
        logger.info(
            "AtlasFold prediction started: %d targets (%d unique).",
            total,
            unique_total,
        )

        model_start = perf_counter()
        work = "AtlasFold model loading"
        runner.load_model()

        # Shared preparation batches each target once, independently of CLI seeds.
        for seed, seed_inputs in inputs.items():
            # Predict each unique (chains, templates) target once per seed.
            inputs_by_key: dict[tuple, list[ApoInput]] = {}
            for item in seed_inputs:
                inputs_by_key.setdefault(item.dedup_key, []).append(item)
            inputs_by_name = {items[0].name: items for items in inputs_by_key.values()}
            if not inputs_by_name:
                continue
            apo_inputs = [
                MultimerInput(name, items[0].chains, items[0].templates)
                for name, items in inputs_by_name.items()
            ]
            # Generate all requested apo seeds within each AtlasFold-M batch.
            apo_seeds = (
                args.share_apo_seeds
                if seed is None
                else [seed * 10 + i for i in range(1, args.num_apos + 1)]
            )
            work = f"AtlasFold prediction (seeds={apo_seeds})"
            batch_start = perf_counter()
            for results in runner.predict_iter_batch(apo_inputs, apo_seeds):
                time_per_job = (perf_counter() - batch_start) / len(results)

                # Save pdbs
                for result in results:
                    for item in inputs_by_name[result.name]:
                        save_dir = args.out_dir / item.query_name
                        if seed is not None:
                            save_dir /= f"{item.query_name}_seed-{seed}"
                        save_apo_and_prior(result, save_dir, item.sequence_index)
                        (save_dir / "apo" / f"{item.output_prefix}.done").touch()
                    completed += 1
                    logger.info(
                        "AtlasFold completed: %s (seeds=%s), length=%d, %.2f s [%d/%d].",
                        result.name,
                        apo_seeds,
                        len(inputs_by_name[result.name][0].entry),
                        time_per_job,
                        completed,
                        unique_total,
                    )
                del result, results
                batch_start = perf_counter()

        # Free GPU memory after prediction
        runner.unload_models()

        logger.info(
            "AtlasFold prediction completed: %d targets (%d unique), total=%.1f s.",
            total,
            completed,
            perf_counter() - model_start,
        )
    except torch.cuda.OutOfMemoryError:
        logger.error(
            f"Apo GPU {gpu_id}: out of memory during {work}. "
            "Lower max_tokens_per_batch in the apo YAML configuration."
        )
        raise


def _save_pdb_ensemble(paths: list[Path], save_path: Path) -> None:
    """Combine provided structures into one PDB with consecutive model numbers."""
    ensemble = gemmi.Structure()
    metadata = []
    for path in paths:
        for model in read_gemmi_structure(path):
            metadata.append(
                {
                    "model": len(ensemble) + 1,
                    "source": str(path),
                    "source_model": model.num,
                }
            )
            model = model.clone()
            model.num = len(ensemble) + 1
            ensemble.add_model(model)
    if not len(ensemble):
        raise ValueError(f"Cannot save an empty ensemble to {save_path}.")
    ensemble.write_pdb(str(save_path))
    save_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def _clear_template_and_msa_fields(entry: ProteinSequence | ProteinPair) -> None:
    if isinstance(entry, ProteinPair):
        entry.templates1 = None
        entry.templates2 = None
        entry.msa1 = None
        entry.msa2 = None
    else:
        entry.templates = None
        entry.msa = None


def _resolve_queued_templates(
    inputs: dict[int | None, list[ApoInput]],
    config: ApoConfig,
    cache_dir: Path | None,
) -> None:
    """Resolve and search templates once in the main process before worker launch."""
    all_items = [item for items in inputs.values() for item in items]
    if not all_items:
        return

    needs_search = any(
        entry_needs_template_search(item.entry, config.template_search)
        for item in all_items
    )
    searcher = (
        build_template_search(config, cache_dir=cache_dir) if needs_search else None
    )

    unique_items: dict[tuple, ApoInput] = {}
    for item in all_items:
        if entry_has_template_work(item.entry, config.template_search):
            unique_items.setdefault(item.source_key, item)

    if searcher is not None:
        search_queries: list[tuple[str, Path | None]] = []
        for item in unique_items.values():
            entry = item.entry
            if isinstance(entry, ProteinPair):
                chains = (
                    (entry.sequence1, entry.templates1, entry.msa1),
                    (entry.sequence2, entry.templates2, entry.msa2),
                )
            else:
                chains = ((entry.sequence, entry.templates, entry.msa),)
            for sequence, templates, msa in chains:
                if templates is None and (msa is not None or config.template_search):
                    search_queries.append((sequence, msa))
        if search_queries:
            start = perf_counter()
            searcher.search_batch(search_queries)
            logger.info(
                "Batch template search complete for %d chain queries in %.2fs.",
                len(search_queries),
                perf_counter() - start,
            )

    resolved_by_key: dict[tuple, ChainTemplates | None] = {}
    total = len(unique_items)
    for step, (source_key, item) in enumerate(unique_items.items(), start=1):
        start = perf_counter()
        resolved = resolve_entry_templates(
            item.name,
            item.entry,
            template_search=config.template_search,
            searcher=searcher,
        )
        resolved_by_key[source_key] = resolved
        parts = [
            f"{chain}=["
            + ", ".join(
                f"{Path(hit.path).name.partition('.')[0]}"
                + (f"_{hit.chain_id}" if hit.chain_id else "")
                for hit in hits
            )
            + "]"
            for chain, hits in (resolved or {}).items()
        ]
        logger.info(
            "Template resolution [%d/%d] %s: %s (%.2fs).",
            step,
            total,
            item.name,
            ", ".join(parts) if parts else "none",
            perf_counter() - start,
        )

    for item in all_items:
        item.templates = resolved_by_key.get(item.source_key)


def _template_spec_key(templates: list[Template] | None) -> tuple | None:
    if templates is None:
        return None
    return tuple(
        (
            template.path,
            template.chain_id,
            tuple(template.query_indices) if template.query_indices is not None else None,
            tuple(template.template_indices)
            if template.template_indices is not None
            else None,
        )
        for template in templates
    )


def _resolved_templates_key(templates: ChainTemplates | None) -> tuple:
    if not templates:
        return ()
    return tuple(
        (
            chain_id,
            tuple(
                (
                    str(Path(hit.path).resolve()),
                    hit.chain_id,
                    tuple(hit.query_indices) if hit.query_indices is not None else None,
                    tuple(hit.template_indices)
                    if hit.template_indices is not None
                    else None,
                )
                for hit in hits
            ),
        )
        for chain_id, hits in sorted(templates.items())
        if hits
    )
