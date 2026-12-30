<div align="center">

# Learn Only What Helps: Task-Prioritized Distillation from Heterogeneous Teachers for 2D Molecular Property Prediction

<p align="center">
  <a href="https://openreview.net/forum?id=1HbtexNVt0"><img src="https://img.shields.io/badge/Paper-OpenReview-b83335?style=flat-square&labelColor=444444" alt="Paper on OpenReview"></a>
  <a href="https://arxiv.org/abs/2612.41916"><img src="https://img.shields.io/badge/arXiv-2612.41916-b31b1b?style=flat-square&labelColor=444444" alt="arXiv:2612.41916"></a>
  <a href="forte/"><img src="https://img.shields.io/badge/Code-PyTorch-e65e29?style=flat-square&labelColor=444444" alt="PyTorch source code"></a>
</p>

**✨ ICLR 2027 ✨**

**[Yujie Zhong](https://openreview.net/profile?id=~Yujie_Zhong4)<sup>1</sup> · [Zhiyong Yang](https://openreview.net/profile?id=~Zhiyong_Yang1)<sup>1,&#42;</sup> · [Shilong Bao](https://openreview.net/profile?id=~Shilong_Bao1)<sup>2</sup> · [Zitai Wang](https://openreview.net/profile?id=~Zitai_Wang1)<sup>2</sup> · [Qianqian Xu](https://openreview.net/profile?id=~Qianqian_Xu2)<sup>2</sup> · [Qingming Huang](https://openreview.net/profile?id=~Qingming_Huang2)<sup>1,&#42;</sup>**

<sup>1</sup> School of Computer Science and Technology, University of Chinese Academy of Sciences, Beijing, China<br>
<sup>2</sup> State Key Laboratory of AI Safety, Institute of Computing Technology, Chinese Academy of Sciences, Beijing, China

<sup>*</sup> Corresponding authors: Zhiyong Yang and Qingming Huang

Contact: <zhongyujie25@mails.ucas.ac.cn>

[Overview](#overview) · [Abstract](#abstract) · [Results](#results) · [Get Started](#get-started) · [Quick Example](#quick-example) · [Citation](#citation)

</div>

PyTorch reference implementation of **FORTE** (First-Order Routing of Teacher Expertise) for 2D molecular property prediction.

**Which teachers should a student listen to for each molecule?** FORTE uses the downstream task gradient as a reference and makes three decisions at the student embedding:

- **Control scale.** Rescale teacher gradients without rotating them so that magnitude alone does not determine influence.
- **Select compatible directions.** Exclude gradients that conflict with the task and weight the remaining contributions.
- **Abstain when necessary.** If no available teacher is compatible, the student learns from the supervised signal alone.

## Overview

<p align="center">
  <a href="./assets/overview.png"><img src="https://cdn.jsdelivr.net/gh/yuuu37/FORTE@5b7952b63e2e9e3c7e69cf2c4000edfa62c6f2d0/assets/overview.png" width="100%" alt="FORTE routes gradients from conformer images, electron density and SMILES into a 2D graph student. The task gradient determines which directions are retained."></a>
</p>

> **Figure 1.** Conformer images, electron density and SMILES provide complementary signals during distillation. At inference, only the 2D molecular graph is required.

## Abstract

> Accurate molecular property prediction (MPP) can benefit from heterogeneous molecular representations that encode complementary structural and chemical information. Yet obtaining such representations often requires additional molecular views or computations that are costly or impractical for large-scale screening. Knowledge distillation (KD) provides a natural way to transfer such supervision to a 2D graph student during training while retaining efficient 2D-only inference.
>
> However, existing multi-teacher KD methods largely focus on how to combine supervision from multiple teachers, but overlook whether a given teacher signal helps the downstream objective at a given student update. We argue that this is particularly significant for heterogeneous molecular teachers: differences in gradient magnitude can cause some teachers to dominate the shared update, while directional disagreement can make even a properly scaled teacher interfere with task descent.
>
> To address this challenge, we propose First-Order Routing of Teacher Expertise (FORTE), which reframes heterogeneous distillation as a task-prioritized routing problem rather than a teacher aggregation problem. Instead of assigning supervision to all available teachers, FORTE uses the downstream task gradient to determine both whether a teacher update is admissible and how strongly it should influence the student. Compatible teachers are routed through and a null route abstains when none qualifies, yielding an auxiliary update that is both aligned with and bounded by the task gradient.
>
> Theoretically, we show that, under the stated assumptions, FORTE improves the convergence bounds for the supervised downstream objective over conventional teacher aggregation, yielding a smaller sufficient iteration budget. Experimental results over a wide range of benchmarks show consistent improvements in both classification and regression, demonstrating the effectiveness and generality of our proposed method.

## Results

Average ROC-AUC across eight classification datasets from Table 1 of the [paper](https://openreview.net/forum?id=1HbtexNVt0). Gains are in percentage points.

| Backbone | Student (%) | FORTE (%) | Gain |
| :--- | ---: | ---: | ---: |
| GIN | 70.6 | **76.5** | +5.9 |
| MolCLR | 68.2 | **76.0** | +7.8 |
| Mole-BERT | 73.1 | **77.1** | +4.0 |

<details>
<summary>Classification by dataset · Table 1 · ROC-AUC (%) ↑</summary>

Mean ± standard deviation across seeds 0, 1 and 2 on scaffold splits. Higher is better.

| Dataset | GIN | GIN + FORTE | MolCLR | MolCLR + FORTE | Mole-BERT | Mole-BERT + FORTE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tox21 | 76.4±0.3 | 79.4±0.5 | 75.2±0.4 | 79.2±0.6 | 77.5±0.8 | 78.1±0.4 |
| ToxCast | 63.8±0.2 | 67.6±0.2 | 63.7±0.5 | 68.1±0.3 | 65.5±0.1 | 68.0±0.4 |
| SIDER | 60.5±0.4 | 66.1±0.4 | 60.5±1.5 | 67.2±1.0 | 63.9±1.1 | 67.1±1.0 |
| ClinTox | 66.3±1.6 | 86.1±3.3 | 64.6±11.0 | 84.7±3.5 | 73.6±3.0 | 86.6±5.5 |
| MUV | 74.2±0.7 | 78.7±1.0 | 68.3±0.9 | 77.1±2.1 | 78.3±2.1 | 79.4±1.2 |
| HIV | 77.5±0.8 | 79.3±3.1 | 74.0±2.9 | 78.8±0.3 | 77.2±1.1 | 80.1±0.5 |
| BBBP | 66.2±3.9 | 73.0±5.6 | 64.5±4.8 | 72.8±3.9 | 66.5±0.9 | 72.8±0.1 |
| BACE | 79.9±1.5 | 81.6±1.2 | 74.8±1.6 | 80.2±5.2 | 81.9±0.8 | 84.9±0.9 |
| Average | 70.6 | **76.5** | 68.2 | **76.0** | 73.1 | **77.1** |

</details>

<details>
<summary>Regression by dataset · Table 5 · RMSE ↓</summary>

Mean ± standard deviation across seeds 0, 1 and 2. Lower is better.

| Dataset | GIN | GIN + FORTE | MolCLR | MolCLR + FORTE | Mole-BERT | Mole-BERT + FORTE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESOL | 1.38±0.04 | **1.30±0.01** | 1.48±0.08 | **1.33±0.01** | 1.09±0.01 | **1.04±0.02** |
| Lipophilicity | 0.80±0.02 | **0.73±0.01** | 0.80±0.02 | **0.72±0.01** | 0.72±0.01 | **0.69±0.00** |
| Malaria | 1.11±0.01 | **1.05±0.00** | 1.11±0.01 | **1.04±0.00** | 1.13±0.00 | **1.05±0.00** |
| CEP | 1.37±0.04 | **1.29±0.02** | 1.39±0.03 | **1.30±0.01** | **1.35±0.01** | 1.38±0.01 |

</details>

## Get Started

### Environment

| Component | Version |
| :--- | :--- |
| Python | 3.13.13 |
| PyTorch | 2.16.0 |
| PyTorch Geometric | 2.8.1 |
| NumPy | 2.5.5 |
| scikit-learn | 1.10.0 |
| RDKit | 2026.9.3 |

Install the [dependencies](requirements.txt) from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Quick Example

Run [example.py](example.py):

```bash
python example.py
```

This CPU example runs one update on four synthetic samples and prints the loss and total teacher weight for each sample. The fourth sample has no available teachers, so its teacher weight is zero. No dataset or checkpoint is needed. The example illustrates routing, not the benchmark results above.

## Citation

```bibtex
@inproceedings{zhong2027learn,
  title     = {Learn Only What Helps: Task-Prioritized Distillation from Heterogeneous Teachers for {2D} Molecular Property Prediction},
  author    = {Zhong, Yujie and Yang, Zhiyong and Bao, Shilong and Wang, Zitai and Xu, Qianqian and Huang, Qingming},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=1HbtexNVt0}
}
```
