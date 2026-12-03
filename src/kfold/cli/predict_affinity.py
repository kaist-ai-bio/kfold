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

"""Score one protein and one ligand per prepared K-Fold query."""

import argparse
import json
import logging
import random
from pathlib import Path

import torch

from kfold.cli import prepare_apo
from kfold.cli.multigpu import distribute, launch
from kfold.cli.predict_complex import _load_prepared_query
from kfold.inference.query import LigandSequence, ProteinSequence, Query
from kfold.inference.runner import KFoldRunner
from kfold.model import KFold

logger = logging.getLogger("affinity")


def _query_identity(query: Query) -> tuple:
    if not query.supports_affinity:
        raise ValueError(
            f"{query.name}: expected one protein chain and one noncovalent ligand."
        )
    protein = next(
        entry for entry in query.sequences if isinstance(entry, ProteinSequence)
    )
    ligand = next(entry for entry in query.sequences if isinstance(entry, LigandSequence))
    return (
        protein.id,
        protein.sequence,
        protein.modifications,
        ligand.id,
        ligand.smiles,
        ligand.ccd,
    )


def _pending_jobs(
    args: argparse.Namespace, queries: list[Query]
) -> list[tuple[Query, int, Path]]:
    jobs = []
    for query in queries:
        identity = _query_identity(query)
        for seed in args.seeds:
            job_dir = args.out_dir / query.name / f"{query.name}_seed-{seed}"
            apo_dir = job_dir.parent if args.share_apo_seeds is not None else job_dir
            output = job_dir / "affinity.json"
            done = job_dir / "done.txt"
            if not args.overwrite and prepare_apo.is_apo_prepared(query, apo_dir):
                prepared = _load_prepared_query(query, apo_dir)
                if _query_identity(prepared) != identity:
                    raise ValueError(
                        f"{query.name}: prepared query differs from the requested input. "
                        "Rerun --stage affinity --overwrite for the changed query."
                    )
                # A regenerated shared apo can invalidate scores from other seeds.
                prepared_at = (apo_dir / "query.json").stat().st_mtime_ns
                if (
                    done.is_file()
                    and done.stat().st_mtime_ns >= prepared_at
                    and output.is_file()
                ):
                    continue
            jobs.append((query, seed, output))
    return jobs


def dry_run(args: argparse.Namespace, queries: list[Query]) -> None:
    jobs = _pending_jobs(args, queries)
    prepare_apo.dry_run(args, queries)
    logger.info("Affinity inference: %d pending query/seed jobs.", len(jobs))


def run(args: argparse.Namespace, queries: list[Query]) -> None:
    jobs = _pending_jobs(args, queries)
    logger.info("Affinity inference: %d pending query/seed jobs.", len(jobs))
    if not jobs:
        return

    for _, _, output in jobs:
        (output.parent / "done.txt").unlink(missing_ok=True)
    prepare_apo.run(args, queries)
    costs = [query.priority[0] ** 2 for query, _, _ in jobs]
    groups = distribute(costs, min(len(jobs), len(args.gpu_ids)), args.distribution)
    launch(
        _worker,
        args,
        [[jobs[index] for index in group] for group in groups],
        stage="Affinity",
    )


def _worker(
    gpu_id: int, args: argparse.Namespace, jobs: list[tuple[Query, int, Path]]
) -> None:
    device = torch.device("cuda", gpu_id)
    model = KFold.from_pretrained(
        args.model_path,
        device=device,
        cache_dir=args.cache_dir,
        use_struct_encoder=not args.disable_struct_encoder,
        use_rna_encoder=not args.disable_rna_encoder,
        cpu_offload=args.cpu_offload,
        kernel_backend=args.kernel_backend,
    )
    runner = KFoldRunner(model, cache_dir=args.cache_dir, verbose=False)
    for query, seed, output in jobs:
        job_dir = output.parent
        apo_dir = job_dir.parent if args.share_apo_seeds is not None else job_dir
        query = _load_prepared_query(query, apo_dir)
        apos, priors = runner.load_apo_and_prior(query)
        if args.share_apo_seeds is not None:
            rng = random.Random(seed)
            apos = [
                rng.sample(candidates, args.num_shared_apos)
                if len(candidates) > args.num_shared_apos
                else candidates
                for candidates in apos
            ]
        item = runner.build_input(query, seed, num_samples=1, apos=apos, priors=priors)
        with (
            torch.inference_mode(),
            torch.random.fork_rng(devices=[device]),
            torch.autocast(device.type, dtype=torch.bfloat16),
        ):
            torch.manual_seed(seed)
            out = model.inference(
                item.f_input.to(device),
                num_recycles=args.num_recycles,
                mode="affinity_only",
            )
        scores = {name: value.item() for name, value in out["affinity"].items()}
        result = {
            "query": query.name,
            "seed": seed,
            "num_recycles": args.num_recycles,
            "model_path": str(args.model_path),
            **scores,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (job_dir / "done.txt").touch()
        logger.info(
            "Saved affinity prediction for %s (seed=%d) to %s: "
            "p_activity=%.3f, binary_logit=%.3f, binding_probability=%.3f.",
            query.name,
            seed,
            output,
            scores["p_activity"],
            scores["binary_logit"],
            scores["binding_probability"],
        )
