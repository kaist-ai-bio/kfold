---
name: kfold
description: Run K-Fold biomolecular structure and protein-ligand affinity predictions. Use when preparing K-Fold YAML/JSON queries, selecting folding or affinity-only workflows, running the CLI or Python API, resuming predictions, or interpreting saved structures and confidence scores.
metadata:
  author: Seonghwan Seo
---

# K-Fold inference

Requires Python 3.11+, K-Fold, and a CUDA GPU for inference.
Initial runs need access to Hugging Face unless model weights and assets are cached.

Use the CLI or public Python API for predictions; follow AGENTS.md for repository development.

## Establish the input and environment

Installation instructions are in [README.md](README.md#installation).
K-Fold does not require an MSA search or a sequence database.
Model weights and CCD assets download on first use; `--cache-dir` selects their cache.

Read [the input format](docs/inference.md#input-format) before writing a query.
Each YAML/JSON file describes one query with a unique name and a sequences list.
Ligands require exactly one of ccd or smiles.
Resolve relative structure, template, and MSA paths from the query file's directory.

Outside a checkout, consult the matching version of the [K-Fold repository](https://github.com/kaist-ai-bio/kfold) for the linked docs.

## Select the workflow

| User intent | CLI setting | Result |
| --- | --- | --- |
| Predict structures | Default workflow | Prepare apos, then predict complexes and confidence |
| Predict structures quickly | `--num-recycles 3`, `--fast` | Fewer recycles and/or TF32 diffusion sampling for faster inference |
| Predict structures and affinity | `--affinity` | Structures, confidence, and shared affinity scores |
| Predict affinity only | `--stage affinity` | Prepare required apos and predict affinity without complex structures or confidence |
| Prepare apos only | `--stage apo` | Prepared queries and apo structures |
| Fold prepared inputs | `--stage complex` | Complex predictions from apos already saved in the output directory |
| Screen binders against one target | Python API (`KFoldLigandScorer` / `KFoldProteinScorer`) | Score many ligands or protein binders against a fixed target |

Affinity requires one protein chain and one noncovalent ligand.
Unsupported queries with `--affinity` warn and continue folding without affinity.
Folding defaults to 10 recycles and affinity-only to 3; set the same recycle count when comparing the modes.
See [affinity inference](docs/affinity-inference.md) for supported inputs and score interpretation.

## Run predictions

Write the user's input as query.yaml, then validate using the same relevant options as the intended run:

```bash
kfold --input query.yaml --out-dir predictions --seeds 1 --dry-run
kfold --input query.yaml --out-dir predictions --seeds 1
```

A dry run validates query fields, paths, and CCD codes without loading prediction models; CCD download may still be needed.
Structure file contents are checked during inference.

For structure and affinity predictions:

```bash
kfold --input query.yaml --out-dir predictions-with-affinity --affinity
```

For affinity-only predictions:

```bash
kfold --stage affinity --input query.yaml --out-dir affinity-only
```

Use the default settings for most systems and preserve explicit user settings.
For additional compute, generally increase seeds; structure prediction usually does not need more than 10 recycles.
Pass `--fast` to enable TF32 precision during apo and complex diffusion sampling for faster inference with minor numerical differences.
For external structures and ensembles, follow [providing apo structures](docs/inference.md#providing-apo-structures).
For template-guided apo generation, pass `--template-search` (or set `msa` / `templates` in the query); see [templates](docs/inference.md#templates).
For binding pocket or contact restraints, add `constraints` to the query; pass `--use-potentials` (with `--num-samples >= 2`) to reduce interchain steric clashes, and optionally `--steering-config` to override defaults (see [constraints](docs/inference.md#constraints) and [steering configuration](docs/inference.md#steering-configuration)).
For Fab–antigen prediction, use a [protein pair](docs/inference.md#protein-pairs) for AtlasFold to prepare the heavy/light chains together, and specify the antigen separately.
Use `--gpu-ids` for visible CUDA device IDs, accounting for CUDA_VISIBLE_DEVICES.
Multiple CLI GPUs distribute query/seed jobs across separate worker processes.
Use one CUDA device per Python API process.

The optional `--enable-apo-adapter` affects structures, not affinity scores.
See [inference options](docs/inference.md#command-line-options) for adapter and encoder tradeoffs.

Rerun the same command to resume interrupted work.

## Python API

Read [the Python API guide](docs/python_api.md) when integrating predictions into a script or reusing one loaded model across queries.

```python
from kfold.inference.query import Query
from kfold.inference.runner import KFoldRunner
from kfold.model import KFold

model = KFold.from_pretrained(device="cuda")
runner = KFoldRunner(model)
query = Query.load("query.yaml")
result = runner.predict(query, seed=1, compute_affinity=True)
result.save("predictions-python/run-1")
```

For structure-only prediction, omit compute_affinity.
For screening many ligands or protein binders against one target, use `KFoldLigandScorer` or `KFoldProteinScorer` (see [the Python API guide](docs/python_api.md#scoring-binders-against-a-fixed-target)).
For CLI affinity-only runs, use `--stage affinity`.

## Check and explain results

Read [outputs and confidence](docs/inference.md#outputs-and-confidence) before locating or ranking output files.
CLI prediction files live under output-directory/query-name/query-name_seed-N/.
Check done.txt and the requested artifacts; a directory or partial output alone does not establish completion.
For folding, inspect the ranked summary, selected mmCIF, and confidence JSON.
For affinity, inspect affinity.json and report p_activity, binary_logit, and binding_probability with their names intact.
Affinity is shared across structural samples for a query and seed, not a separate score for each sampled pose.

Use the documented score definitions and the user's evaluation criteria when summarizing results.

## Handle common failures

- CUDA out of memory: inspect available VRAM and try `--cpu-offload` while retaining the requested scientific settings.
  Choose whether to retain, offload, or disable the structure encoder using the [documented tradeoffs](docs/inference.md#command-line-options).
- Triton kernel execution failure: rerun with `--kernel cuequiv` instead of `--kernel torch`, preserving the other prediction settings.
  The cuEquivariance backend requires the `cuequiv` installation extra (currently pinned to 0.10.0).
  `--kernel auto` selects an available backend at startup; it does not retry runtime failures with another backend.
- Invalid input or missing CCD: consult the input guide for the referenced field, chemical identifier, or file path.
