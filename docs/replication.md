# Replication and extension guide

## Repeat the reference analysis

From a fresh clone, install the packages in requirements.txt with Python 3.12. The four input ZIPs come from Dartmouth. The download cache is data/raw. Each zip is read in memory, and the parser takes the first monthly block. Return percentages are divided by 100. Missing-value markers, duplicate dates and missing required months trigger checks.

~~~bash
python -m workflows.reproduce
python -m unittest discover -s tests -v
~~~

The first command downloads missing inputs, checks the analysis-window hashes in manifests, fits both panels, rebuilds the market results through the recorded cutoff and compares CSV values and study estimates with the release. It uses a temporary output directory. Add --offline to require the existing cache. Numerical checks use a relative tolerance of 1e-7 and an absolute tolerance of 1e-9. Archive timestamps can change independently of historical return values. Store the four original input ZIPs privately before refreshing if you need exact historical replay.

For the publication build, install Times New Roman and Tectonic. Run `python -m workflows.reproduce --offline --paper`. This rebuilds the figure and table files from verified outputs and compiles paper/manuscript.tex. Tectonic may fetch packages on its first run. The report's discussion refers to the published sample. Review the prose and figures after changing a date, fee or model.

## Reproduce the compound growth comparison

Run `python -m analysis.growth` to rebuild [paired_growth.csv](../outputs/market/paired_growth.csv) from the two published monthly metrics files. This step works without downloading the original data. The full replay above checks the same calculation using freshly fitted models.

Each row compares the two ten-position strategies at a charge of ten basis points per unit of one-way turnover. Read the rows with `block_months=12` for the main estimates. The other rows vary only the bootstrap block length. The columns ending in `_pct` give compound annual growth in percent. Those ending in `_pp` give the difference (boosting minus momentum) and its 95% percentile limits in percentage points.

The code uses the same calendar indices for both strategies in each of 4,999 draws and compounds each path separately. The saved monthly returns include their original trading costs. The bootstrap measures uncertainty conditional on the historical positions. The annualized arithmetic mean differences in `study_results.json` answer a separate question.

## Run a different vintage

The data provider can revise older returns. To keep a new run separate from the paper's outputs, use the following directory structure. Run these commands from the repository root after saving the archived raw inputs. They refresh the raw cache. If a provider updates between downloads, compare both manifests and repeat with a common vintage.

~~~bash
python study.py --universe industries --refresh --output rerun
python study.py --universe characteristics --refresh --output rerun
python -m workflows.forecast --offline --study --output rerun/market
~~~

These commands retain the 1995–2025 evaluation window. Inspect the new manifests before comparing versions. A coverage error can occur if a new month has missing observations. The pipeline requires complete inputs. Check provider availability before changing the universe.

## Generate a dated forecast

~~~bash
python -m workflows.forecast --refresh
python -m workflows.forecast --offline --as-of 2024-11 --output rerun/forecast
~~~

The first command uses the latest common month across industries, five factors and momentum. The second illustrates a January 2025 target using observations through November 2024. A cutoff limits the input dates. The manifest fingerprints the underlying source snapshot, which can include later observations. A historical cutoff applied to a revised file remains a simulation.

To start a forward record, choose a fresh output directory for every run and preserve its inputs and publication time. Score a forecast only when all months in its horizon are complete. At a January refit, a six-month target starting the previous June is eligible. One starting in July still has an unavailable December outcome. The test suite checks this distinction.

## Extend a model

1. Add time-aligned probability estimates to analysis/market.py and include the new method in MODELS. Keep the historical rate available for paired comparisons. Predictor rows are indexed by observation month. The forecasting function shifts the index forward two months.
2. Extend the comparison list in analysis/diagnostics.py and the labels in exhibits.py. Declare the testing family before inspecting the new outcomes.
3. For a new allocation rule, specify its equity share in allocations. Extend risk_diagnostics and workflows/episodes.py with the same key. Verify how the rule treats cash, drift and entry cost.
4. For an additional cross-section, supply its own input mapping, coverage checks and benchmarks in study.py. Check comparability of size, sector concentration and liquidity. A different country or distinct investment universe would help measure transferability.
5. Keep the original results for comparison. Add a cutoff-invariance test and an example whose return can be calculated by hand before releasing new forecasts.
