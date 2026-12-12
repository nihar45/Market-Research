# When better rankings fail to improve returns

A reproducible study of monthly U.S. equity allocation. The experiment applies the same forecasting protocol separately to 49 industry portfolios and 64 interior size × book-to-market portfolios. The 1995–2025 evaluation yields 42,036 portfolio-month rankings per method over 372 shared calendar months.

[Read the manuscript](paper/manuscript.pdf) · [Performance estimates](paper/performance.csv) · [Factor regression coefficients](paper/factor_regressions.csv)

| Evaluation universe | Momentum IC | Boosting IC | Momentum net CAGR | Boosting net CAGR |
|---|---:|---:|---:|---:|
| 49 industries | .0391 | .0341 | 14.44% | 13.89% |
| 64 characteristic portfolios | .0040 | .0189 | 12.16% | 10.98% |

The strategies allocate equal weights to the top ten forecasts. The simulation charges ten basis points per unit of drift-adjusted one-way turnover, including initial entry. The portfolio groups overlap in their underlying U.S. stocks. Treat each month as the observation for paired inference.

## Reproduction

Use Python 3.12 and the pinned dependencies. Run commands from the repository root. The initial run downloads the official Dartmouth ZIPs into the ignored data/raw directory. Strict mode compares canonical data hashes with the reference October 2026 vintage. If the provider revises the history, use retained archives for exact replay or omit the flag to run a new vintage into a separate output directory.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py --universe industries --strict-vintage
python study.py --universe characteristics --strict-vintage
python -m unittest discover -s tests -v
python exhibits.py
cd paper
tectonic manuscript.tex
```

On Windows PowerShell activate with .\.venv\Scripts\Activate.ps1. The paper uses XeTeX via Tectonic and requires Times New Roman installed on the build machine. The PDF embeds the typeface. With TeX Live, two passes of xelatex manuscript.tex also resolve figure numbering. The numerical tables and figures regenerate from results. Narrative estimates describe the recorded vintage and require review before publishing a new vintage.

## Research code

- **study.py** reads only the monthly value-weighted blocks, standardizes units, rejects missing fixed-window data, and constructs lagged features. The design, walk, and fit_models functions implement the forecast experiment. The development period is 1985–1994. Training targets start in 1974. Features and eligible training labels respect a two-month forecast cutoff.
- **backtest**, **net_returns**, and **performance** compute the portfolio paths, costs, geometric annual return, annualized volatility, excess-return Sharpe ratio and peak-to-trough month-end drawdown. **rank_ic**, **bootstrap_indices**, and **interval** implement rank correlations and paired moving-block inference.
- **hac_factor_regression** estimates six factor loadings plus intercept by OLS. Bartlett lag weights and a finite-sample adjustment enter the sandwich covariance. Annual alpha is twelve times the monthly intercept.
- **outputs/** stores separate manifests, summary JSON, monthly metrics and model ranks per panel. The historical industry column in the rank CSV identifies a portfolio and holds size/value labels in the characteristics panel. JSON contains the development grid, alternate lag, block lengths, costs, breadths, exposure coefficients and feature permutations.
- **exhibits.py** rebuilds the manuscript table, regression CSV, performance CSV and both vector figures. **paper/** holds the LaTeX source and compiled paper with APA citations. The original archives can be obtained from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

## History and research status

The August through October 2026 commit dates reconstruct 18 project milestones at the project owner's request. The expansion, analysis and manuscript were assembled in December 2026. Dates in the reconstructed history do not document contemporaneous forecasts or preregistration. The original 2010–2025 industry experiment informed this extension. Figures are historical research simulations from a revised vintage. AI assistance was used for implementation and drafting.

The hosted branch records the publication commits with GitHub-assigned timestamps. To restore the dated milestone history, download research-history.bundle and run `git clone -b main research-history.bundle Market-Research-reconstructed`.
