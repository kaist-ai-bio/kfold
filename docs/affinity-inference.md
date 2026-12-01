# Predict protein–ligand affinity

K-Fold predicts the binding affinity of a protein–ligand complex from a single protein sequence and a non-covalent small molecule (see [K-Fold query](inference.md#input-format)).

```yaml
name: my_complex
sequences:
  - protein:
      id: A
      sequence: MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ
  - ligand:
      id: B
      smiles: CC(=O)NC1=CC=C(O)C=C1
```

Save the query as `query.yaml` and run the affinity prediction.

```bash
kfold --stage affinity --input query.yaml --out-dir predictions --seeds 1
```

For this example, K-Fold writes the predictions to `predictions/my_complex/my_complex_seed-1/affinity.json`.
Use `--overwrite` to replace saved predictions.

| Output | Interpretation |
|---|---|
| `p_activity` | Regression prediction on the negative log10 molar activity scale. A higher value predicts a lower activity concentration. |
| `binary_logit` | Binding score on the log-odds scale. |
| `binding_probability` | Binding score between 0 and 1 for ranking or thresholding. |

## Benchmark results

### FEP+4

This subset of the FEP+ benchmark covers four targets and 87 test cases.

| Method | Type | Pearson r | Kendall τ | MAE |
|---|---|---:|---:|---:|
| **K-Fold** | ML | **0.73** | **0.61** | 0.69 |
| Boltz-2 | ML | 0.66 | 0.48 | 0.75 |
| BACPI | ML | 0.14 | 0.09 | 1.40 |
| GAT | ML | 0.40 | 0.28 | 1.19 |
| OpenFE | Physics | 0.66 | 0.51 | — |
| FEP+ | Physics | 0.78 | 0.63 | — |
| ABFE | Physics | 0.75 | 0.54 | 2.47 |
| FMO | Physics | 0.55 | 0.38 | — |
| MM/PBSA | Physics | 0.18 | 0.16 | — |
| Chemgauss4 | Physics | 0.26 | 0.17 | — |

### OpenFE

The OpenFE subset of the FEP+ benchmark contains 873 test cases.

| Method | Type | Pearson r | Kendall τ | MAE |
|---|---|---:|---:|---:|
| **K-Fold** | ML | **0.64** | **0.48** | 0.84 |
| Boltz-2 | ML | 0.62 | 0.46 | 1.22 |
| GAT | ML | 0.28 | 0.20 | 1.42 |
| BACPI | ML | 0.29 | 0.19 | 1.44 |
| OpenFE | Physics | 0.63 | 0.47 | — |
| FEP+ | Physics | 0.72 | 0.53 | — |
