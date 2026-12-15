# Can Gradient Boosting Beat Momentum After Trading Costs?

[Read the paper](paper/manuscript.pdf) · [Abstract](ABSTRACT.md) · [Forecasts and evaluation](outputs/market) · [Replication guide](docs/replication.md)

If a model ranks 64 portfolios more accurately, should you trust it to pick the best ten? We compared gradient boosting with **12–2 momentum** over 372 months from January 1995 through December 2025. Momentum ranks portfolios by their compounded return over the prior eleven months, skipping the most recent month.

## What we found

Momentum had the higher compound annual growth rate in both groups after simulated trading costs. The intervals below show how uncertain the differences are.

| Ten equal positions, rebalanced monthly | Boosting | Momentum | Growth gap in percentage points | 95% interval |
|---|---:|---:|---:|---:|
| 49 U.S. industries | 13.89% | 14.44% | −0.55 | −4.12 to 3.45 |
| 64 size and value portfolios | 10.98% | 12.16% | −1.18 | −3.98 to 1.52 |

Each gap subtracts momentum’s growth rate from boosting’s. Both intervals include zero. The historical results leave considerable uncertainty about which strategy would earn more in another sample.

The size and value portfolios reveal why the rankings alone can mislead. Boosting raised the average rank correlation from 0.004 to 0.019. Its ten selections still earned 0.70 percentage points less per year before costs. Monthly turnover averaged 63.1% for boosting and 26.6% for momentum, widening the gap by another 0.48 points.

## How we tested it

1. **Separate training from evaluation.** We used 75,936 monthly portfolio returns from 1970 through 2025. We selected model settings using 1985–1994, then refitted gradient boosting and ridge regression each January with data available through the previous November.
2. **Make the same investment decision.** Each method ranked the two groups separately every month. We invested 10% in each of the ten highest-ranked portfolios and charged 0.10% per dollar of one-way turnover. Replacing 40% of the portfolio therefore cost 0.04%.
3. **Measure the uncertainty.** We resampled the same stretches of months for both strategies 4,999 times and recomputed their growth rates. The table uses twelve-month blocks. [Six- and twenty-four-month checks](outputs/market/paired_growth.csv) also gave intervals spanning zero.

The [exit-rule experiment](outputs/market/retention.csv) kept holdings until they fell below fifteenth place. That reduced trading in both groups and improved net growth only for industries. A separate test of market timing found that [none of nine probability forecasts](outputs/market/paired_losses.csv) beat the historical frequency of stocks outperforming Treasury bills at the 5% level after correction for multiple comparisons.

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

The December 2026 analysis uses the October 2026 data vintage. Historical simulations omit the cost of trading the underlying stocks within each published portfolio.
