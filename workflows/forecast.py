"""Run from project root with python -m workflows.forecast."""
import argparse
import json
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits

from workflows.episodes import summarize
from analysis.diagnostics import paired_losses, risk_diagnostics
from analysis.market import (allocations, evaluate, forecast, forward_spread, predictors,
                             turnover_experiment)
from study import ROOT, TEST_START, END, ingest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download the latest industry and factor files")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--as-of", help="Latest usable observation, YYYY-MM")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--study", action="store_true", help="Also run backtests, requiring complete evaluation data")
    args = parser.parse_args()
    returns, factors, manifest = ingest(ROOT / "data/raw", args.refresh, args.offline, end=None)
    cutoff = pd.Period(args.as_of, freq="M") if args.as_of else factors.index[-1]
    if cutoff > factors.index[-1] or cutoff < TEST_START - 2:
        parser.error(f"Last observation must be between {TEST_START-2} and {factors.index[-1]}")
    returns, factors = returns.loc[:cutoff], factors.loc[:cutoff]
    if args.study and cutoff < END:
        parser.error("The full study needs observations through December 2025")
    x = predictors(returns, factors)
    target = cutoff + 2
    default = ROOT / "outputs" / "market" if args.study else ROOT / "forecasts"
    out = args.output or default
    out.mkdir(exist_ok=True, parents=True)
    latest = [forecast(x, factors, pd.PeriodIndex([target]), h) for h in (1, 3, 6)]
    pd.concat(latest).to_csv(out / f"forecast_{target}.csv", float_format="%.10g")
    (out / f"inputs_{target}.json").write_text(json.dumps(manifest, indent=2))
    if not args.study:
        return
    # Freeze the evaluation sample before constructing multi-month labels.
    historical = factors.loc[:END]
    scores, calibration, predictions = [], [], []
    for h in (1, 3, 6):
        months = pd.period_range(TEST_START, END - (h - 1), freq="M")
        frame = forecast(x, historical, months, h)
        spread = forward_spread(historical, h)
        result, bins = evaluate(frame, spread)
        scores.append(result.assign(horizon=h))
        calibration.append(bins.assign(horizon=h))
        predictions.append(frame.assign(beat_bills=(spread.loc[months] > 0).astype(int)))
        if h == 1:
            paths, metrics = allocations(frame, historical)
            risk = risk_diagnostics(paths, historical.RF.loc[months].to_numpy())
            risk.to_csv(out / "risk_diagnostics.csv", index=False, float_format="%.10g")
            paths.to_csv(out / "allocation_paths.csv", float_format="%.10g")
            summarize(out)
            metrics.to_csv(out / "allocations.csv", index=False, float_format="%.10g")
    for name, rows in [("scores", scores), ("calibration", calibration), ("predictions", predictions)]:
        pd.concat(rows).to_csv(out / f"{name}.csv", index=name=="predictions", float_format="%.10g")
    paired_losses(pd.concat(predictions)).to_csv(out / "paired_losses.csv", index=False, float_format="%.10g")
    if cutoff >= pd.Period("2026-09", freq="M"):
        sample = pd.period_range("2026-06", "2026-09", freq="M")
        example = forecast(x, factors, sample, 1)
        example["market_minus_bills"] = factors.loc[sample, "Mkt-RF"]
        example.to_csv(out / "summer_2026.csv", float_format="%.10g")
    panels = []
    for name in ("industries", "characteristics"):
        ranks = pd.read_csv(out.parent / name / "industry_ranks.csv")
        panel, ff, _ = ingest(ROOT / "data/raw", False, args.offline, name)
        panels.append(turnover_experiment(ranks, panel, ff.RF).assign(panel=name))
    pd.concat(panels).to_csv(out / "retention.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
