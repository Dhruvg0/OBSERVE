# Research findings and limitations

The archived v0.3 report records 585 evaluations. The archived v0.4 report records 4,554 fixed-budget method evaluations, all 69 recorded invariants passed, and 5,078,345 transactions. The 50/15/15/20 chronological v0.4 split contains 1,746 / 810 / 823 / 1,798 positives respectively. These are evaluations of shared observations and fitted models, not independent trials.

The original model-selection experiment did not show an improvement from robust validation selection. CARE subsequently failed its primary 5% capacity criterion. Smaller-capacity gains are secondary findings, not a replacement primary endpoint.

The graph-union, fixed-pair and capacity-constrained pair oracles have different feasible sets and must not be treated as interchangeable. At 5% capacity their mean gains were 181.35, 290.89 and 194.02 respectively; actual CARE mean gain was 0.32. See `analysis/derived/oracle_summary.csv` for the underlying means and `analysis/analyze.py` for calculation details.

Severe class imbalance, predetermined pair construction and validation-to-test utility mismatch are possible explanations for the failed policy. The experiments do not establish causal explanations. Independent data, untouched evaluation splits and stronger uncertainty analysis would be required for broader scientific claims.

## Archive policy

`artifacts/` contains curated reports from the completed v0.3 and v0.4 runs. Per-transaction positive-case files were omitted and private local paths in configuration JSON were replaced with relative paths. Numeric aggregate results are unchanged. Original archives, raw dataset, full predictions and checkpoints are not redistributed. The post-hoc analysis uses only the retained aggregate files.

The historical logs in `research/` describe developer smoke tests and earlier decisions; they are not a substitute for the real-data reports. The manuscript is deliberately excluded from this repository package.
