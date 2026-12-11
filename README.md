# OBSERVE

**Graph–tabular learning under partial transaction observability**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25081053.svg)](https://doi.org/10.5281/zenodo.25081053)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-graph%20learning-EE4C2C)](https://pytorch.org/) [![XGBoost](https://img.shields.io/badge/XGBoost-tabular%20learning-176B37)](https://xgboost.readthedocs.io/) [![Status](https://img.shields.io/badge/status-exploratory%20research-lightgrey)](#research-status)

OBSERVE is an independent research codebase for evaluating financial transaction classifiers when historical evidence is incomplete. It provides a chronological evaluation pipeline, graph and tabular baselines, controlled observation mechanisms, matched-capacity alert ranking and reproducible analysis of model complementarity.

The project investigates whether graph-derived evidence can improve a strong tabular review queue under degraded observations. It also evaluates **CARE** (Counterfactual Alert Reallocation under Evidence Degradation), an experimental pairwise alert replacement policy. CARE did not satisfy its primary evaluation criterion; the repository preserves this negative result rather than claiming a performance breakthrough.

## Research questions

- How does incomplete transaction history affect graph and tabular classifiers?
- Do model rankings change under different observation mechanisms?
- Can complementary graph predictions improve a fixed-capacity tabular alert queue?
- Why does label-informed complementarity fail to translate into reliable operational gains?

## Experimental design

| Component | Configuration |
| --- | --- |
| Benchmark | IBM AMLworld HI-Small (synthetic financial transactions) |
| Dataset | 5,078,345 transactions; 5,177 labelled positives |
| Test partition | 1,015,882 transactions; 1,798 labelled positives |
| Training seeds | 42, 43, 44 |
| Observation proxies | Random removal, cross-bank, bank-silo, sender-local-silo, delayed history |
| Review capacities | 0.5%, 1%, 5% of test transactions |
| Classifiers | XGBoost, GraphSAGE, GIN; conventional fusion and gating baselines |
| Evaluation | AP, ROC-AUC, calibration, fixed-budget recall, net gain, paired temporal-block intervals |

The v0.4 protocol uses chronological train/meta-fit/validation/test partitions. Graph construction uses strictly earlier timestamp blocks and bounded historical windows. The observation proxies are controlled simulations, not actual bank visibility records.

## Selected results

### Baseline study (v0.3)

Mean average precision under full bounded history:

| Model | AP |
| --- | ---: |
| Historical XGBoost | **0.010191** |
| GraphSAGE | 0.008024 |
| GIN | 0.006489 |
| Transaction-only XGBoost | 0.005333 |
| Logistic regression | 0.003179 |

At 50% random history removal, transaction-only XGBoost overtook both tested GNNs. Historical XGBoost remained the strongest model in most evaluated conditions.

### Fixed-budget policy study (v0.4)

Mean net change in labelled positive detections relative to the historical XGBoost queue, at identical review capacities:

| Method | 0.5% | 1% | 5% |
| --- | ---: | ---: | ---: |
| CARE | +4.59 | +18.64 | +0.32 |
| Nonlinear stacking | +5.42 | +22.70 | -13.94 |
| Context stacking | -5.86 | +2.38 | +7.74 |
| Tuned historical XGBoost | -0.89 | +4.32 | +5.94 |

At the pre-specified primary capacity of 5%, CARE failed the exploratory success criterion. Its mean gain under held-out observation mechanisms was -2.37. The post-hoc capacity-constrained pair oracle had a mean opportunity of +194.02, indicating that our learned policy did not reliably identify useful replacements. Oracles use labels and are diagnostic, not deployable competitors.

See [research findings](docs/findings.md) and [archived results](artifacts/) for provenance, limitations and analysis. Results are descriptive averages over correlated experimental conditions, not independent repetitions or evidence of statistical superiority.

## Getting started

Python 3.11 is recommended. A CPU is sufficient for the synthetic fixture; full-dataset evaluation is computationally substantial. No paid API is required.

```bash
conda create -n observe python=3.11 -y
conda activate observe
python -m pip install -r requirements.txt
python -m pytest -q
```

Run a small software-validation fixture without downloading data:

```bash
python -m observe.study --epochs 1 --seeds 42 --repeats 1 --bootstrap 20 --max-rows 6000 --batch-size 128 --history-size 256 --bootstrap-block 256 --out results/smoke
```

The synthetic fixture checks software behavior; it is not scientific evidence.

### Reproduce the full experiment

Download `HI-Small_Trans.csv` from the [IBM AMLworld dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) and place it in `Dataset/`. The dataset itself is not distributed here.

```bash
python -m observe.study --csv Dataset/HI-Small_Trans.csv --out results/aml-v04
```

The recorded full run took approximately 3 hours 26 minutes on CPU. Runtime varies with hardware and software. Repeat the same command to resume an interrupted run with compatible local checkpoints. Do not load checkpoints from untrusted sources. Consult the [experiment guide](docs/experiment-guide.md) for configuration, output definitions and replication options.

### Reproduce the reported post-hoc analysis without retraining

```bash
python analysis/analyze.py artifacts/v0.3-report.zip artifacts/v0.4-report.zip
```

The script regenerates figures and tables in `analysis/` using archived aggregate reports. No original dataset or trained models are needed for this step.

## Repository layout

```text
OBSERVE/
├── observe/          # Data, temporal graphs, models, CARE, training and evaluation
├── tests/            # Pipeline and policy correctness tests
├── notebooks/        # Notebook entry point
├── research/         # Protocols, decisions, historical verification logs
├── analysis/         # Reproducible post-hoc analysis, figures and tables
├── artifacts/        # Curated v0.3 and v0.4 aggregate reports
├── docs/             # Experiment guide, findings and contribution notes
├── results/          # Local generated outputs (ignored by Git)
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
└── README.md
```

## Research status

Exploratory research, not peer-reviewed or a verified novel method. The benchmark is synthetic, the test partition has been inspected in earlier iterations, and external validation is outstanding. The task is transaction classification, not network-level laundering adjudication or live deployment. CARE's empirical validation guard does not guarantee safety or positive test utility. This project is not intended to make real-world financial enforcement decisions.

## Citation

If you use this software, please cite the repository release (see [CITATION.cff](CITATION.cff)). For the benchmark itself, cite Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 ([paper](https://papers.nips.cc/paper/2023/hash/5f38404edff6f3f642d6fa5892479c42-Abstract-Datasets_and_Benchmarks.html)).

## Author and disclosure

**Dhruv Puri** — Independent Researcher, India.

AI assistance was used in literature screening, implementation, analysis and drafting documentation. Experimental execution was performed by the researcher; the archived reports document the runs. Users should independently verify the methodology and reported conclusions.

## License

The source code is released under the [MIT License](LICENSE).

The associated [research report](https://doi.org/10.5281/zenodo.25081053)
is licensed under CC BY 4.0.

Third-party datasets remain subject to their respective licenses.
