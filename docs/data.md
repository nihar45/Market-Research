# Reading the data

Returns, probabilities, portfolio weights and turnover are decimals. A value of 0.01 represents one percent. A basis point is 0.0001. All months use YYYY-MM. The primary evaluation starts in January 1995 and ends in December 2025.

## Industry and characteristic rankings

Both outputs/industries and outputs/characteristics contain the following files.

- **industry_ranks.csv** lists one portfolio per target month. A rank of 1 is highest. The industry field in the characteristic file contains size and book-to-market identifiers. ME2 BM3 is the second size decile and third book-to-market decile.
- **monthly_metrics.csv** records the contemporaneous bill rate, lagged market sign, monthly Spearman correlation (ic), gross return, one-way turnover and net return at ten basis points (net10).
- **study_results.json** stores model settings, development scores, error statistics, annual growth, realized volatility, drawdown, subgroup results, block intervals, factor exposures, probability-free rank diagnostics and sensitivity to changing the delay and the number held.
- **data_manifest.json** identifies each source, the whole ZIP fingerprint and the fingerprint of the return subset used in this panel.

## Market experiment

| File in outputs/market | Unit and interpretation |
|---|---|
| predictions.csv | One row per target month and horizon. beat_bills equals 1 if compounded market wealth exceeds compounded bill wealth. The final incomplete windows are excluded. |
| forecast_2026-12.csv | Unscored model probabilities for a December 2026 start using data through October. Frequency uses completed training outcomes. Blend averages logistic and tree estimates. |
| inputs_2026-12.json | Fingerprints of the market forecast source files. |
| scores.csv | Brier score, AUC, accuracy, mean forecast and observed rate. Estimate, low and high describe loss relative to frequency using 12-month blocks. |
| calibration.csv | Count, average forecast and realized frequency in each occupied probability band. The lower bound is included. The last band includes 1. |
| paired_losses.csv | Difference in Brier loss and percentile intervals. Negative estimates favor the model. Holm p-values adjust nine tests separately for each block length. |
| allocations.csv | Performance by rule and cost. CAGR is geometric annual growth. Mean is the annualized arithmetic return. Sharpe uses excess returns. |
| allocation_paths.csv | Monthly equity share, turnover and net returns at ten basis points per unit traded. |
| risk_diagnostics.csv | Annualized arithmetic return difference from a constant mix matched to each rule's full-period equity exposure. The match is an after-the-fact comparison. |
| retention.csv | Holding ten positions with exit ranks of ten or fifteen, by fee, method and universe. |
| episodes.csv | Cumulative net returns and sums of equity weights in selected historical windows. These windows illustrate timing effects. |
| summer_2026.csv | Retrospective one-month examples following the main evaluation window. |

The factor regression file under paper contains annualized active alpha and its interval, a two-sided asymptotic p-value, fit and six monthly slopes. The regression uses the active net return relative to an equal-weight reference. Mkt-RF measures broad market risk, SMB size, HML value, RMW profitability, CMA investment and Mom momentum.
