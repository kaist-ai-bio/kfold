# K-Fold

**Preprint:** [Predicting conformational changes induced by biomolecular interactions](https://doi.org/10.64898/2026.10.26.760299) (bioRxiv, 2026).

K-Fold is a biomolecular foundation model that predicts binding-induced conformational changes.
Through an apo-to-holo diffusion bridge, it models how unbound molecules assemble and change shape upon binding, including GPCR and kinase systems.

![K-Fold assembles unbound component structures into a bound complex.](docs/images/overview.png)

K-Fold is designed to predict how unbound components interact and assemble into a complex.
The model excels at predicting interactions central to emerging therapeutic modalities, particularly in antibody–antigen (Ab–Ag) and molecular-glue degrader (MGD) systems.
For these challenging biomolecular systems, K-Fold with [AtlasFold](https://github.com/SeonghwanSeo/atlasfold) outperforms conventional co-folding models without MSA.

![Success rates for antibody–antigen interfaces and molecular-glue degrader complexes across models.](docs/images/comparison.png)

K-Fold v1.2.0 introduced an affinity head for predicting protein–ligand binding affinity.
See the [affinity benchmark tables](docs/affinity-inference.md#benchmark-results) for the full comparison.

![Pearson correlation by method on the FEP+4 and OpenFE affinity benchmarks.](docs/images/affinity-comparison.png)

## Model parameters

K-Fold uses pretrained [AtlasLM](https://github.com/SeonghwanSeo/atlasfold) for protein sequence representations and [TriProRep](https://github.com/hsjang0/TriProRep) for protein structure representations.
The parameters for these models and K-Fold are downloaded automatically on first use from [Hugging Face](https://huggingface.co/kaist-ai-bio/kfold).

> [!NOTE]
> K-Fold v1.1.0 introduced updated model weights.
> If you are using an earlier version of K-Fold, change the Hugging Face repository ID in your code from `kaist-ai-bio/kfold` to `SeonghwanSeo/kfold`.

## Installation

K-Fold requires Python 3.11 or later.

Install from PyPI:

```bash
pip install kfold
```

Or install from source:

```bash
git clone https://github.com/kaist-ai-bio/kfold.git
cd kfold
pip install -e .
```

## Inference

Run predictions from a YAML or JSON query file, or a directory of query files for bulk runs:

```bash
kfold --input examples/8and.yaml --out-dir predictions/
```

See `kfold --help`, the [inference guide](docs/inference.md), or the [Python API guide](docs/python_api.md) for details.

By default, K-Fold prepares apo structures with [AtlasFold](https://github.com/SeonghwanSeo/atlasfold), then runs complex structure prediction.
You can also [provide apo structures](docs/inference.md#providing-apo-structures) from experiments or other prediction tools (e.g., AlphaFold2).
Apo generation also supports [templates](docs/inference.md#templates), searched from sequences (`--template-search`) or MSAs, or provided explicitly.
Pass `--fast` to enable TF32 precision during apo and complex diffusion sampling for faster inference with minor numerical differences.

**Inference steering:**
Guide complex prediction with binding pocket or pairwise contact [constraints](docs/inference.md#constraints).
Add `--use-potentials` to reduce steric clashes between chains, with or without constraints; see [steering configuration](docs/inference.md#steering-configuration) for optional tuning.

**Efficient inference with multiple seeds:**
For multi-seed inference, use `--share-apo-seeds` to generate an apo ensemble for each protein entry and reuse it across all inference seeds.
This is particularly useful for relatively rigid apo structures or runs with many inference seeds; see [automatic apo generation](docs/inference.md#automatic-generation).

```bash
kfold --input examples/ --out-dir predictions/ --share-apo-seeds 1 2 3 --seeds 1 2 3 4 5 6 7 8 9 10
```

**Multi-stage inference:**
Use `--stage apo` to prepare apo structures only, or `--stage complex` to predict complexes from prepared apos:

```bash
kfold --stage apo --input examples/ --out-dir predictions/ --seeds 42
kfold --stage complex --input examples/ --out-dir predictions/ --seeds 42
```

**Kernel selection:**
Use `--kernel {auto,triton,cuequiv,torch}` to select the backend for AtlasFold apo preparation and K-Fold complex prediction.
The default, `auto`, prefers Triton, then cuEquivariance, then PyTorch, depending on availability.

## Training

See the [training guide](docs/training.md) for data preparation, training commands, and configuration.

## Use K-Fold with co-scientist

To use K-Fold with agentic AI, visit [HITS Bio Co-Scientist](https://hyperlab.ai/en/bio-co-scientist).

## Citation

If you use K-Fold in your research, please cite our preprint:

```bibtex
@article{bae2026kfold,
  title   = {Predicting conformational changes induced by biomolecular interactions},
  author  = {Bae, Yeongnam and Baek, Jinheon and Choi, Eugene and Choi, Jeong Hun
             and Han, Hyeongyu and Jang, Hyosoon and Jeon, Woosung and Jo, Jaehyeong
             and Kim, Dongki and Kim, Hyeongwoo and Kim, Jun Hyeong and Kim, Jun Hyeong
             and Kim, Shinwoo and Kim, Taewon and Kim, Youngchan and Lee, Joongwon
             and Lee, Junyup and Moon, Seokhyun and Park, Minha and Samuel, Calvin
             and Seo, Hyunjin and Seo, Jisu and Seo, Seonghwan and Shin, Mingyeong
             and Shin, Yunsu and Zhung, Wonho and Ahn, Sungsoo and Han, Dongsu
             and Hwang, Sung Ju and Kim, Ho Min and Kim, Woo Youn and Lee, Gyu Rie
             and Oh, Byung-Ha},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.10.26.760299},
  url     = {https://doi.org/10.64898/2026.10.26.760299}
}
```

## Acknowledgements

K-Fold was developed at KAIST as part of the K-Fold initiative supported by the Ministry of Science and ICT (MSIT), Republic of Korea.

Members of Team KAIST are listed below (alphabetical order):

- **Project management:** Hyeongwoo Kim<sup>3,†,‡</sup>
- **Engineering lead:** Seonghwan Seo<sup>3,†</sup>
- **K-Fold architecture:** Seokhyun Moon<sup>3,†</sup>, Jun Hyeong Kim<sup>3</sup>, Shinwoo Kim<sup>3</sup>, Minha Park<sup>3</sup>, Jisu Seo<sup>3</sup>, Mingyeong Shin<sup>3</sup>, Wonho Zhung<sup>3</sup>
- **Affinity head:** Seokhyun Moon<sup>3,†</sup>, Hyeongwoo Kim<sup>3,†,‡</sup>
- **Protein structure encoder:** Hyosoon Jang<sup>1,†</sup>, Taewon Kim<sup>1,†</sup>, Hyunjin Seo<sup>1</sup>
- **RNA sequence encoder:** Dongki Kim<sup>1,†</sup>, Jun Hyeong Kim<sup>1,†</sup>, Jinheon Baek<sup>1</sup>, Jaehyeong Jo<sup>1</sup>
- **Training data preparation:** Yeongnam Bae<sup>2,†</sup>, Woosung Jeon<sup>2,†</sup>, Joongwon Lee<sup>3,†</sup>, Junyup Lee<sup>2,†</sup>, Yunsu Shin<sup>2,†</sup>, Eugene Choi<sup>2</sup>, Jeong Hun Choi<sup>2</sup>, Hyeongyu Han<sup>2</sup>, Calvin Samuel<sup>2</sup>
- **Kernel optimization:** Youngchan Kim<sup>4</sup>
- **Supervision:** Sungsoo Ahn<sup>1</sup>, Dongsu Han<sup>4,1</sup>, Sung Ju Hwang<sup>1</sup>, Ho Min Kim<sup>2</sup>, Woo Youn Kim<sup>3</sup>, Gyu Rie Lee<sup>2</sup>, Byung-Ha Oh<sup>2</sup>

<sup>†</sup> Core contributor; <sup>‡</sup> Corresponding author; <sup>1</sup> KAIST AI; <sup>2</sup> KAIST Biological Sciences; <sup>3</sup> KAIST Chemistry; <sup>4</sup> KAIST Electrical Engineering.

We thank our collaborators at [HITS](https://hits.ai) for their contributions to K-Fold.

## License

Copyright © 2026 Korea Advanced Institute of Science and Technology (KAIST).

K-Fold source code and model weights are licensed under the [Apache License 2.0](LICENSE).
