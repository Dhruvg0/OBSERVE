# OBSERVE

**Graph–tabular learning under partial transaction observability**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25081053.svg)](https://doi.org/10.5281/zenodo.25081053)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Graph%20Learning-EE4C2C)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tabular%20Learning-176B37)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Exploratory%20Research-lightgrey)](#research-status)

OBSERVE is an independent research framework for evaluating financial
transaction classifiers under incomplete historical evidence, degraded
observability, and constrained investigation budgets.

It provides a chronological evaluation pipeline, graph and tabular
baselines, controlled observation mechanisms, matched-capacity alert
ranking, and reproducible analysis of model complementarity.

The project also investigates **CARE** (Counterfactual Alert Reallocation
under Evidence Degradation), an experimental pairwise alert replacement
policy designed to exploit complementary graph-derived evidence.

CARE did not satisfy its primary evaluation criterion. This repository
preserves the negative result, experimental evidence, and associated
methodological limitations rather than claiming a performance breakthrough.

## Publication

**When Complementary Models Fail to Improve Detection: Graph–Tabular
Alert Reallocation under Partial Observability in Anti-Money Laundering**

Dhruv Puri, 2026.

- **Publisher:** Zenodo
- **Resource type:** Independent research report
- **DOI:** [10.5281/zenodo.25081053](https://doi.org/10.5281/zenodo.25081053)
- **Full report:** [Read on Zenodo](https://zenodo.org/records/25081053)
- **Report license:** CC BY 4.0
- **Peer-review status:** Not peer-reviewed

This repository accompanies the published report and contains the
implementation, experimental artifacts, and analysis pipeline.

## Research questions

- How does incomplete transaction history affect graph and tabular classifiers?
- Do model rankings change under different observation mechanisms?
- Can complementary graph predictions improve a fixed-capacity tabular alert queue?
- Why does label-informed complementarity fail to translate into reliable operational gains?

## Experimental design

| Component | Configuration |
| --- | --- |
| Benchmark | IBM AMLworld HI-Small |
| Data characteristics | Synthetic financial transactions |
| Dataset | 5,078,345 transactions |
| Labelled positives | 5,177 |
| Test partition | 1,015,882 transactions |
| Test positives | 1,798 |
| Training seeds | 42, 43, 44 |
| Observation proxies | Random removal, cross-bank, bank-silo, sender-local-silo, delayed history |
| Review capacities | 0.5%, 1%, 5% of test transactions |
| Classifiers | XGBoost, GraphSAGE, GIN |
| Additional baselines | Conventional fusion, stacking and gating |
| Evaluation | AP, ROC-AUC, calibration, fixed-budget recall, net gain, paired temporal-block intervals |

The v0.4 protocol uses chronological train/meta-fit/validation/test
partitions. Graph construction uses strictly earlier timestamp blocks
and bounded historical windows.

The observation proxies are controlled simulations, not actual bank
visibility records.

### Experimental coverage

| Study | Evaluations | Correctness checks |
| --- | ---: | ---: |
| v0.3 — Baseline observability study | 585 | 249 |
| v0.4 — CARE policy study | 4,554 | 69 |

Evaluation counts represent correlated experimental configurations,
not independent statistical repetitions.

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

At 50% random history removal, transaction-only XGBoost overtook both
tested GNNs. Historical XGBoost remained the strongest model in most
evaluated conditions.

### Fixed-budget policy study (v0.4)

Mean net change in labelled positive detections relative to the
historical XGBoost queue, at identical review capacities:

| Method | 0.5% | 1% | 5% |
| --- | ---: | ---: | ---: |
| CARE | +4.59 | +18.64 | +0.32 |
| Nonlinear stacking | +5.42 | +22.70 | -13.94 |
| Context stacking | -5.86 | +2.38 | +7.74 |
| Tuned historical XGBoost | -0.89 | +4.32 | +5.94 |

At the pre-specified primary capacity of 5%, CARE failed the
exploratory success criterion.

Its mean gain under held-out observation mechanisms was -2.37.
The post-hoc capacity-constrained pair oracle had a mean opportunity
of +194.02, indicating that the learned policy did not reliably
identify useful alert replacements.

Oracles use ground-truth labels and are diagnostic, not deployable
competitors.

### Key findings

- Historical tabular features provided a strong baseline under the
  evaluated observation mechanisms.
- Graph and tabular predictions exhibited label-informed complementarity.
- Complementarity alone did not guarantee reliable fixed-budget
  detection improvements.
- CARE produced descriptive gains at smaller review capacities but
  failed its primary evaluation criterion.
- Oracle opportunities substantially exceeded the gains achieved by
  the learned replacement policy.

These findings are conditional on the evaluated benchmark, models,
and experimental design. They do not establish general superiority
of tabular models over graph neural networks.

See [research findings](docs/findings.md) and
[archived results](artifacts/) for provenance, limitations, and analysis.

## Getting started

### Requirements

- Python 3.11 recommended
- Conda or another Python environment manager
- CPU-compatible execution environment
- IBM AMLworld HI-Small dataset for full experiments

No paid API or external inference service is required.

### Installation

```bash
git clone https://github.com/Dhruvg0/OBSERVE.git
cd OBSERVE

conda create -n observe python=3.11 -y
conda activate observe

python -m pip install -r requirements.txt
```

### Run tests

```bash
python -m pytest -q
```

### Software-validation fixture

Run a small synthetic fixture without downloading the AMLworld dataset:

```bash
python -m observe.study --epochs 1 --seeds 42 --repeats 1 --bootstrap 20 --max-rows 6000 --batch-size 128 --history-size 256 --bootstrap-block 256 --out results/smoke
```

The synthetic fixture validates software behaviour. It is not
scientific evidence for the reported findings.

## Reproducibility

### Reproduce the full experiment

Download `HI-Small_Trans.csv` from the
[IBM AMLworld dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
and place it in `Dataset/`.

The original dataset is not distributed with this repository.

```bash
python -m observe.study --csv Dataset/HI-Small_Trans.csv --out results/aml-v04
```

The recorded full v0.4 run took approximately 3 hours and 26 minutes
on CPU. Runtime varies with hardware and software configuration.

Repeat the same command to resume an interrupted run with compatible
local checkpoints.

Do not load checkpoints from untrusted sources.

See the [experiment guide](docs/experiment-guide.md) for configuration,
output definitions, and replication options.

### Reproduce the reported analysis without retraining

The archived reports allow the post-hoc analysis to be regenerated
without downloading the original dataset or retraining the models.

```bash
python analysis/analyze.py artifacts/v0.3-report.zip artifacts/v0.4-report.zip
```

### Experimental artifacts

| Artifact | Description |
| --- | --- |
| [v0.3 report](artifacts/v0.3-report.zip) | Baseline observability experiment |
| [v0.4 report](artifacts/v0.4-report.zip) | CARE fixed-budget policy experiment |
| [Analysis pipeline](analysis/analyze.py) | Post-hoc analysis and figure generation |
| [Derived results](analysis/derived/) | Processed experimental summaries |
| [Figures](analysis/figures/) | Research visualizations |

Exact numerical replication may depend on library versions,
hardware, and numerical execution settings.

## Repository structure

```text
OBSERVE/
├── observe/              # Core research implementation
│   ├── care.py           # CARE policy
│   ├── care_run.py       # CARE experimental pipeline
│   ├── data.py           # Dataset processing
│   ├── evaluation.py     # Evaluation metrics
│   ├── graph.py          # Temporal graph construction
│   ├── models.py         # Model architectures
│   ├── reporting.py      # Experimental reporting
│   ├── run.py            # Baseline experiments
│   ├── study.py          # Study orchestration
│   └── training.py       # Training pipeline
├── tests/                # Pipeline and policy correctness tests
├── notebooks/            # Notebook entry point
├── research/             # Research records and experimental registry
├── analysis/
│   ├── analyze.py        # Reproducible post-hoc analysis
│   ├── derived/          # Derived experimental results
│   └── figures/          # Research figures
├── artifacts/            # Archived experimental reports
├── docs/                 # Research and reproduction documentation
├── results/              # Local generated outputs
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Research limitations

- The evaluation uses a single synthetic financial transaction benchmark.
- External dataset validation has not been performed.
- The test partition was inspected during earlier research iterations.
- Observation mechanisms approximate incomplete evidence and do not
  represent verified institutional visibility constraints.
- Experimental configurations are correlated and must not be treated
  as independent statistical samples.
- CARE's empirical validation guard does not guarantee positive
  utility on unseen data.
- The task concerns transaction classification, not network-level
  money laundering adjudication.
- The results do not establish methodological novelty or general
  superiority over existing approaches.

## Research status

**Exploratory research — completed experimental study.**

The current repository documents the completed experimental investigation,
including its negative findings and methodological limitations.

The associated report is publicly archived on Zenodo but has not
undergone peer review.

The implementation is intended for research, reproducibility, and
educational purposes. It is not intended for production deployment or
real-world financial enforcement decisions.

## Documentation

- [Research findings](docs/findings.md)
- [Experiment guide](docs/experiment-guide.md)
- [Experimental artifacts](artifacts/)
- [Analysis pipeline](analysis/)
- [Contribution guidelines](docs/contributing.md)
- [Experiment registry](research/EXPERIMENT_REGISTRY.csv)

## Citation

If you use OBSERVE, its implementation, or its experimental findings
in your research, please cite the associated research report:

> Puri, D. (2026). When Complementary Models Fail to Improve Detection:
> Graph–Tabular Alert Reallocation under Partial Observability in
> Anti-Money Laundering. Zenodo.
> https://doi.org/10.5281/zenodo.25081053

### BibTeX

```bibtex
@techreport{puri2026observe,
  author      = {Puri, Dhruv},
  title       = {When Complementary Models Fail to Improve Detection:
                 Graph--Tabular Alert Reallocation under Partial
                 Observability in Anti-Money Laundering},
  year        = {2026},
  institution = {Independent research},
  type        = {Research report},
  doi         = {10.5281/zenodo.25081053},
  url         = {https://doi.org/10.5281/zenodo.25081053}
}
```

Machine-readable citation metadata is available in
[CITATION.cff](CITATION.cff).

### Dataset attribution

For the underlying benchmark, cite Altman et al.,
*Realistic Synthetic Financial Transactions for Anti-Money Laundering
Models*, NeurIPS 2023.

- [Original paper](https://papers.nips.cc/paper/2023/hash/5f38404edff6f3f642d6fa5892479c42-Abstract-Datasets_and_Benchmarks.html)
- [IBM AML Data repository](https://github.com/IBM/AML-Data)
- [AMLworld dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)

## Contributing

Contributions that improve reproducibility, implementation correctness,
documentation, or independent experimental validation are welcome.

See [contribution guidelines](docs/contributing.md).

Reported findings should be supported by experimental evidence,
and negative results should be preserved.

## Author

**Dhruv Puri**

Independent Researcher, India.

- [GitHub](https://github.com/Dhruvg0)
- [Research publication](https://doi.org/10.5281/zenodo.25081053)

## AI-assistance disclosure

OpenAI ChatGPT was used extensively to assist with research ideation,
literature screening, experimental design, generation and revision of
the Python implementation, analysis of saved outputs, mathematical
formulation, and manuscript drafting and editing.

The author directed the investigation, executed the full-dataset
experiments locally, and supplied the experimental archives.

Responsibility for the methodology, implementation, citations,
reported findings, and conclusions remains with the author.

Users are encouraged to independently verify the implementation
and experimental conclusions.

## License

The source code is released under the [MIT License](LICENSE).

The associated [research report](https://doi.org/10.5281/zenodo.25081053)
is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Third-party datasets and dependencies remain subject to their
respective licenses.

Copyright © 2026 Dhruv Puri.