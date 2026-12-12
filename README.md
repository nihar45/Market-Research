# Can market forecasts improve portfolio decisions?

[Read the paper](paper/manuscript.pdf) · [Abstract](ABSTRACT.md) · [Forecasts and evaluation](outputs/market) · [Replication guide](docs/replication.md)

A portfolio manager can get better at ranking stocks and still earn less. We test two decisions using U.S. market history from 1970 through 2025. Which groups of companies should an investor hold? When should the investor move money between equities and Treasury bills?

## What we found

The main evaluation covers **372 months from 1995 to 2025**. Each ranking method produced 42,036 forecasts across 49 industries and 64 portfolios grouped by company size and book-to-market equity.

| Ten holdings, rebalanced monthly | Momentum | Gradient boosting |
|---|---:|---:|
| Industry portfolio annual growth | 14.44% | 13.89% |
| Size and value portfolio annual growth | 12.16% | 10.98% |
| Size and value portfolio monthly turnover | 26.6% | 63.1% |

Boosting improved the average ranking of size and value portfolios, but the ten positions it selected earned less even before costs. The table includes a charge of 0.10% per dollar of one-way turnover. Keeping existing positions until they fell below fifteenth place cut trading in both groups. Only the industry strategy gained from that change.

The market timing experiment compares a simple trend, a risk limit and probabilities from two machine learning models. The trend rule had the smallest historical drawdown. Its estimated advantage over a static mix with similar stock exposure was uncertain. None of the nine probability comparisons reached the 5% threshold after correcting for multiple tests.

![Historical wealth and drawdowns for equities, the trend rule, the volatility target and the probability rule](paper/figures/allocation.png)

## Try a forecast

Use Python 3.12. The following commands install the research dependencies and download the public inputs from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). No API key is required.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m workflows.forecast --refresh
~~~

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The forecast appears under `forecasts/`. Each row estimates the probability that stocks will beat rolling Treasury bills over one, three or six months. The first holding month is two months after the most recent common input. For example, [the October 2026 snapshot](outputs/market/forecast_2026-12.csv) produces a December start. The file records both the input cutoff and the final outcome used to fit the model.

## Reproduce the study

Run `python -m workflows.reproduce` from the root. It rebuilds both panels and the market experiment in a temporary directory, runs the tests and compares results with the published files. The reference data come from the October 2026 vintage. The [guide](docs/replication.md) explains how to handle a later revision and rebuild the LaTeX paper.

| Folder | What to look for |
|---|---|
| [paper](paper) | Manuscript, figures, tables and full factor regressions |
| [analysis](analysis) | Market probabilities, trading rules, statistical comparisons |
| [workflows](workflows) | Forecasting, historical replay and market episodes |
| [outputs](outputs) | Historical rankings, monthly results and uncertainty estimates |
| [manifests](manifests) | Data provider links and file fingerprints |
| [tests](tests) | Checks for future information, return calculations and trading costs |

The original [cross-sectional model](study.py) and [figure builder](exhibits.py) remain available as standalone entry points. See the [data dictionary](docs/data.md) for field definitions and the [abstract](ABSTRACT.md) for the research summary.

## Research record

This working paper was assembled in December 2026 using revised historical data and AI assistance. Historical simulations omit the cost of trading the underlying stocks within each published portfolio. The [Git bundle](research-history.bundle) reconstructs 18 project milestones dated June through September 2026. The dates are illustrative. The hosted branch records when the work was published. To inspect the reconstruction locally, run `git clone -b main research-history.bundle Market-Research-milestones`.
