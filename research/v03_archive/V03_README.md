# OBSERVE v0.3

**Observability-sensitive model selection for financial transaction classification**

A research toolkit for diagnosing model-ranking reversals under controlled loss of historical transaction evidence. This release consolidates the exploratory improvements requested after v0.2. It is not a novel AML algorithm, an independently reproduced published benchmark, or a production financial-crime system.

## Quick start (Windows / Conda)

Extract the archive into a fresh directory. Open PowerShell inside `observe-research`, and reuse the existing environment and `HI-Small_Trans.csv` file. Copy that CSV into `Dataset/` or substitute its absolute path. No additional dataset download is required.

```powershell
conda activate observe
python -m pip install -r requirements.txt
python -m pytest -q
```

Run the consolidated real-data experiment:

```powershell
python -m observe.run --csv "Dataset\HI-Small_Trans.csv" --max-rows 0 --epochs 5 --seeds 42 43 44 --repeats 2 --bootstrap 100 --out results/aml-v03
```

`--max-rows 0` means all input rows. The default experiment includes the complete observation grid, five baselines, all ablations, independent validation/test visibility draws, calibration and automatic reporting. It can take substantially longer and use more disk than v0.2; CPU and CUDA are supported, with GPU automatically used for the GNNs if PyTorch exposes CUDA. XGBoost remains CPU-based. Do not launch several runs simultaneously on a 16 GB laptop. If full-data ingestion exceeds memory, use a chronological prefix such as `--max-rows 2000000` in a **new output directory**, and report the reduction in scope. Input CSV reading and tabular fitting still require RAM; only graph snapshots are streamed. Full-scale resource use has not been measured here.

The final line prints a path to `results/aml-v03/report.zip`. **Upload only that ZIP for initial analysis.** Large per-event NPZ score archives remain under `seed-*` locally; retain them. The compact report includes labelled positive-case diagnostics, not all negative-event scores. If storage is tight, `--no-pairs` disables the NPZ archives (but not summary reports or positive-case records). For an interrupted run, repeat the exact command with `--resume`; completed seeds are reused, an incomplete seed is recomputed. Changing arguments requires a new output directory. Do not mix releases' outputs.

### Optional local smoke test

```powershell
python -m observe.run --max-rows 3000 --epochs 1 --seeds 42 43 --repeats 2 --levels .5 1 --batch-size 256 --history-size 512 --bootstrap 5 --bootstrap-block 128 --out results/local-smoke --cpu
```

The synthetic generator intentionally has much higher prevalence than real AML data. It verifies software behaviour only. The included `results/smoke/` is a recorded synthetic run from development, not a scientific result.

### Kaggle

Use `notebooks/run_observe.ipynb` as a template. Attach the AMLworld dataset and upload the repository ZIP as a separate Kaggle dataset, or extract the repository into an accessible working directory. GPU acceleration is optional. The Kaggle notebook is supplied but not executed on Kaggle during development. Use a persistent output mechanism for completed runs; local runtime files may disappear when a session ends.

## Experiment design

- Task: **transaction classification**, not labelled money-mule-ring or subgraph detection. Every candidate transaction remains observable in every paired view; only its historical context changes.
- Reference: preceding 8,192 reference transaction positions by default, not the entire past graph. Snapshots are frozen before each target block; equal timestamps remain in the same block. This sacrifices some within-block available history to avoid leakage and control memory. Current transaction endpoints/features are known, but its edge never enters its own history.
- Chronological train (50%), calibration (15%), validation (15%), test (20%) partitions; boundaries move to avoid splitting equal timestamps. Splits must each contain both classes. Report exact positive counts; fewer than 100 in any split triggers an exploratory warning, not a statistical adequacy guarantee.
- Event features: log received amount and same-bank flag, intentionally aligned with v0.2. They are minimal, not state-of-the-art AML features. Currency units are not normalized; cross-currency comparisons may be confounded. Graph features include outgoing/incoming counts and average log outgoing amount. No account IDs as predictive features, no future edges or labels, no random train/test shuffling. GNN message-passing topology is undirected and deduplicated.
- Models: event-only weighted logistic regression, event-only XGBoost, historical-feature XGBoost, native PyTorch GraphSAGE and GIN with two message-passing layers. Fixed training epochs and capped inverse-frequency positive weighting (default maximum 1000); not a claim of optimal tuning. All models share current event inputs. Trained on reference history, then frozen for every test view.

### Visibility conditions

| Condition | Meaning |
|---|---|
| `full` | All reference-window historical events |
| `random` | Randomly remove fraction of history, nested within one repeat |
| `cross_bank` | Randomly remove only interbank historical events |
| `bank_silo` | Randomly remove cross-silo events from a global graph, a proxy |
| `local_silo` | Each current event is scored from its sender's synthetic silo; history contains transactions incident to that silo only. Levels .25/.5/.75/1 correspond to up to 2/4/8/16 assigned groups, possibly empty groups. |
| `delay` | Omit the newest fraction of the reference history window (event-count lag, not real elapsed time) |
| `ablation` | Remove topology alone, history statistics alone, or both; no retraining |

Silo and delay experiments use synthetic observation mechanisms. The window is defined on reference event positions, which would not necessarily be observable in deployment. `visible_fraction` is the global retention-mask fraction, not actual per-silo visibility; `relative_history` and `mean_history_events` capture observed context across scored events. Do not describe this protocol as real federated AML, actual banking infrastructure or a guarantee of visibility completeness.

Validation uses full, 50% random removal and 50% cross-bank removal, independently of test masks. Compare a full-validation selection policy with a simple average-AP robust-selection baseline. The test oracle is a retrospective diagnostic upper bound, never used to select a deployable model. Both policies are established-style baselines, not novelty claims.

## Metrics and outputs

- `configuration.json`, `audit.json`: dataset SHA-256, package versions, settings, time boundaries, class counts and runtime.
- `metrics.csv`, `summary.csv`: raw-score AP/AUC, AP relative to prevalence, calibration Brier/ECE, calibrated AP, rounded-score AP, exact tie-aware expected review-budget precision/recall, validation-cutoff review rate, positive decision reversals, raw score dispersion, AP-delta intervals. Ranking metrics use raw scores, to avoid a calibration transform artificially creating or reversing ranks. Nonpositive fitted calibration slopes fall back to constant prevalence and are flagged. Equal-width ECE alone is inadequate for rare events; equal-count reliability bins are provided separately.
- `zero_history_diagnostics.csv`: score ties, logit dispersion, raw/calibrated/rounded AP and baseline comparisons for zero-history scenarios. These help distinguish numerical/calibration effects from genuine differences. Rounding to five decimal places is a sensitivity diagnostic, not a replacement metric.
- `selection_regret.csv`, `regret_summary.csv`: AP gap between the validation-selected model and retrospective best test model, per condition.
- `ranking_reversals.csv`, `ranking_reversal_summary.csv`: pairwise model-order reversals relative to full history. These are descriptive, not independent observations or significance tests.
- `calibration.csv`: equal-count bins, predicted vs empirical probabilities, with positive counts.
- `invariants.csv`: event-only models must be invariant to history removal; no-history ablation must numerically agree with total random history removal. A failed invariant stops the run.
- `seed-*/positive_cases.csv`: positive-event scores, validation cutoff outcomes and paired reversal flags.
- `seed-*/targets.npz`, `seed-*/scores-*.npz`, `seed-*/calibrators.json`: full paired raw prediction archives and calibration parameters. The label/event/block arrays align with each score array. Read with `numpy.load(..., allow_pickle=False)`.
- PNGs: per-condition mean AP curves with nonempty series; aggregation averages repeated masks within seed before reporting seed variability.
- `report.zip`: compact summary for sharing, automatically generated.

Paired block bootstrap resamples contiguous, complete snapshot blocks jointly across the observed/reference scores. It is conditional on fitted models and view; it may still miss account-level or laundering-ring dependence, and the percentile interval is not a network-wide confidence guarantee. A block size of 4,096 is a chosen sensitivity parameter, not a validated effective sample size. Replicates lacking positive events are excluded and insufficient valid draws are flagged with missing interval endpoints. Training seeds and observation repeats are not independent datasets. No publication claims should be made from nominal intervals alone, especially under multiple comparisons.

## Research decision gate

After the full suite runs, first verify input/split quality, all invariants, baseline lift, raw versus calibrated versus rounded AP, ablation outcomes, and model rankings on moderate (not merely zero) visibility changes. Then assess consistency across training seeds, observation repeats and sender-local views. If the anomaly is explained by ties or feature distribution changes, report that rather than invent an algorithm. If robust selection has no meaningful improvement, reject the hypothesis. A second independent dataset, stronger tuned AML baselines and independent full-text novelty verification remain prerequisites for a defensible publication. TransXion and Elliptic2 adapters are not included; their schemas, access and label units must be verified before implementing them. No real-dataset v0.3 results, external validation or peer-review acceptance are asserted.

## Source organization

- `observe/data.py`: input adapter, time partitions.
- `observe/graph.py`: bounded graph construction and view mechanisms.
- `observe/models.py`: native PyTorch GNNs.
- `observe/training.py`: five baselines, class weighting and calibration.
- `observe/evaluation.py`: rare-event metrics and efficient paired block bootstrap.
- `observe/reporting.py`: tables, ranking reversals, plots and compact ZIP.
- `observe/run.py`: CLI, validation selection, experiment orchestration and resume.
- `tests/`: regression checks; `research/`: decision records and actual execution logs.

Python 3.11 recommended on the user's existing environment. The included local test environment uses Python 3.13 (see configuration); compatible dependency ranges are provided, not exact cross-platform lockfiles. GPU floating-point reductions may be nondeterministic. Record the environment with every run.
