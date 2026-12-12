"""Reproduce the Industry Rotation Lab study using the official French data downloads."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

# Large thread pools slow down these small, repeated model fits.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "industry": "49_Industry_Portfolios_CSV.zip",
    "factors": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "momentum": "F-F_Momentum_Factor_CSV.zip",
}
SOURCE_START, TRAIN_START, DEV_START, TEST_START, END = (
    pd.Period(date, freq="M") for date in ("1970-01", "1974-01", "1985-01", "1995-01", "2025-12")
)
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
STRATEGIES = ["momentum", "history", "ridge", "boosting", "equal"]
LABELS = {
    "momentum": "Momentum", "history": "Historical mean", "ridge": "Ridge",
    "boosting": "Gradient boosting", "equal": "Equal-weight universe",
}
GROUPS = {
    "Momentum and reversal": ["ret_1", "mom_3", "mom_6", "mom_11"],
    "Long-run active return": ["history_36"],
    "Risk and drawdown": ["vol_12", "beta_24", "downside_12", "drawdown_12", "idio_12"],
    "Industry by market state": ["mom_in_trend", "vol_in_stress"],
    "Broad market state": ["market_trend", "market_vol", "dispersion"],
}
FEATURES = [name for names in GROUPS.values() for name in names]
COSTS = [0, 5, 10, 25, 50]
SEED = 416
GRIDS = {
    "ridge": [{"alpha": value} for value in (10, 100, 1000, 10000)],
    "boosting": [
        {"max_leaf_nodes": leaves, "min_samples_leaf": minimum, "max_iter": iterations}
        for leaves, minimum, iterations in [(7, 100, 80), (7, 250, 160), (15, 100, 80), (15, 250, 160)]
    ],
}


def monthly_table(text: str, expected_marker: str | None = None) -> pd.DataFrame:
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r"^\s*\d{6}\s*,", line)), None)
    if start is None or start == 0:
        raise ValueError("Monthly CSV block was not found")
    if expected_marker and expected_marker not in "\n".join(lines[:start]):
        raise ValueError(f"Missing expected table marker {expected_marker}")
    stop = next(
        (i for i in range(start, len(lines)) if not re.match(r"^\s*\d{6}\s*,", lines[i])), len(lines)
    )
    frame = pd.read_csv(io.StringIO("\n".join(lines[start - 1:stop])), index_col=0)
    frame.columns = frame.columns.str.strip()
    frame.index = pd.PeriodIndex(frame.index.astype(str), freq="M")
    if frame.columns.has_duplicates or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Unexpected duplicate or unordered month or column")
    return frame.replace([-99.99, -999, -999.99], np.nan) / 100


def ingest(raw_dir: Path, refresh: bool, offline: bool, universe="industries", end=END) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if refresh and offline:
        raise ValueError("Choose either --offline or --refresh")
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    sources = {}
    files = dict(FILES)
    if universe == "characteristics":
        files["industry"] = "100_Portfolios_10x10_CSV.zip"
    for key, name in files.items():
        path = raw_dir / name
        url = SOURCE + name
        if refresh or not path.exists():
            if offline:
                raise FileNotFoundError(path)
            for attempt in range(3):
                try:
                    request = Request(url, headers={"User-Agent": "IndustryRotationLab/1.0 (academic replication)"})
                    with urlopen(request, timeout=35) as response:
                        candidate = response.read()
                    with ZipFile(io.BytesIO(candidate)) as zipped:
                        if len(zipped.namelist()) != 1 or zipped.testzip() is not None:
                            raise ValueError(f"Invalid archive from {url}")
                    break
                except (OSError, ValueError) as error:
                    if attempt == 2:
                        raise RuntimeError(f"Could not download {url}") from error
                    time.sleep(2 ** attempt)
            with tempfile.NamedTemporaryFile(dir=raw_dir, delete=False) as temp:
                temp.write(candidate)
            Path(temp.name).replace(path)
        archive = path.read_bytes()
        with ZipFile(io.BytesIO(archive)) as zipped:
            csv_names = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
            if len(csv_names) != 1:
                raise ValueError(f"Expected one CSV in {path}")
            payload = zipped.read(csv_names[0]).decode("latin1")
        frame = monthly_table(payload, "Average Value Weighted Returns -- Monthly" if key == "industry" else None)
        if key == "industry" and universe == "characteristics":
            columns = [f"ME{i} BM{j}" for i in range(2, 10) for j in range(2, 10)]
            frame = frame.loc[:, columns]
        elif key == "industry" and len(frame.columns) != 49:
            raise ValueError("Expected 49 industry portfolios")
        months = pd.period_range(SOURCE_START, frame.index[-1] if end is None else end, freq="M")
        used = frame.reindex(months).sort_index(axis=1)
        if not np.isfinite(used.to_numpy()).all():
            raise ValueError(f"Missing or nonfinite observations in the fixed coverage window for {key}")
        vintage = re.search(r"using the (\d{6}) CRSP database", payload)
        sources[key] = {
            "file": name, "url": url, "sha256_archive": hashlib.sha256(archive).hexdigest(),
            "sha256_analysis_slice": hashlib.sha256(used.to_csv(float_format="%.8f").encode()).hexdigest(),
            "crsp_database": vintage.group(1) if vintage else None,
            "source_start": str(frame.index[0]), "source_end": str(frame.index[-1]),
        }
        frames[key] = used
    if end is None:
        common_end = min(frame.index[-1] for frame in frames.values())
        frames = {key: frame.loc[:common_end] for key, frame in frames.items()}
    factor_data = frames["factors"].join(frames["momentum"]).loc[:, FACTORS + ["RF"]]
    if (frames["industry"] <= -1.0).any().any():
        raise ValueError("Unable to compound an industry return at or below -100%")
    return frames["industry"], factor_data, sources


def compounds(returns: pd.DataFrame | pd.Series, months: int):
    return np.expm1(np.log1p(returns).rolling(months).sum())


def design(returns: pd.DataFrame, factors: pd.DataFrame, lag: int = 2):
    market = factors["Mkt-RF"] + factors["RF"]
    active = returns.sub(returns.mean(axis=1), axis=0)
    beta = returns.rolling(24).cov(market).div(market.rolling(24).var(), axis=0)
    # Use the beta estimated strictly before each observation when constructing its residual.
    idio = returns - beta.shift(1).mul(market, axis=0)
    log_wealth = np.log1p(returns).cumsum()
    risk_drawdown = np.expm1(log_wealth - log_wealth.rolling(12).max())
    market_trend = compounds(market, 12)
    market_vol = market.rolling(12).std()
    breadth_dispersion = returns.std(axis=1).rolling(3).mean()
    raw = {
        "ret_1": returns, "mom_3": compounds(returns, 3), "mom_6": compounds(returns, 6),
        "mom_11": compounds(returns, 11), "history_36": active.rolling(36).mean(),
        "vol_12": returns.rolling(12).std(), "beta_24": beta,
        "downside_12": (returns.clip(upper=0).pow(2).rolling(12).mean()).pow(0.5),
        "drawdown_12": risk_drawdown, "idio_12": idio.rolling(12).std(),
    }
    transformed = {name: value.rank(axis=1, pct=True) - 0.5 for name, value in raw.items()}
    transformed["mom_in_trend"] = transformed["mom_11"].mul((market_trend < 0).astype(float), axis=0)
    transformed["vol_in_stress"] = transformed["vol_12"].mul(market_vol, axis=0)
    for name, values in {"market_trend": market_trend, "market_vol": market_vol, "dispersion": breadth_dispersion}.items():
        transformed[name] = pd.DataFrame(
            np.repeat(values.to_numpy()[:, None], len(returns.columns), axis=1),
            index=returns.index, columns=returns.columns,
        )

    months = pd.period_range(TRAIN_START, END, freq="M")
    x = np.stack([transformed[name].shift(lag).loc[months].to_numpy() for name in FEATURES], axis=-1)
    y = active.loc[months].to_numpy()
    momentum = raw["mom_11"].shift(lag).loc[months].to_numpy()
    history = raw["history_36"].shift(lag).loc[months].to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Incomplete balanced feature or target panel")
    state = market_trend.shift(lag).loc[months].to_numpy()
    return months, x, y, {"momentum": momentum, "history": history}, state


def estimator(name: str, params: dict):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**params))
    return HistGradientBoostingRegressor(
        **params, learning_rate=0.045, l2_regularization=1.0, early_stopping=False, random_state=SEED
    )


def walk(name, params, months, x, y, start, stop, lag, keep_fits=False):
    n_industries, n_features = x.shape[1:]
    results = []
    fits = []
    for year in range(start.year, stop.year + 1):
        first = max(start, pd.Period(f"{year}-01", freq="M"))
        last = min(stop, pd.Period(f"{year}-12", freq="M"))
        train_stop = int(months.get_loc(first - lag)) + 1
        prediction_slice = slice(int(months.get_loc(first)), int(months.get_loc(last)) + 1)
        model = estimator(name, params)
        model.fit(x[:train_stop].reshape(-1, n_features), y[:train_stop].ravel())
        eval_x = x[prediction_slice]
        predictions = model.predict(eval_x.reshape(-1, n_features)).reshape(-1, n_industries)
        predictions -= predictions.mean(axis=1, keepdims=True)
        results.append(predictions)
        if keep_fits:
            fits.append((model, eval_x))
    return np.concatenate(results), fits


def rank_ic(scores, target):
    a, b = rankdata(scores, axis=1), rankdata(target, axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    return np.divide(np.sum(a * b, axis=1), denom, out=np.zeros(len(a)), where=denom > 0)


def fit_models(panel, lag, selected=None, include_importance=False):
    months, x, y, baselines, state = panel
    dev_slice = (months >= DEV_START) & (months < TEST_START)
    test_slice = months >= TEST_START
    dev_rows = []
    if selected is None:
        selected = {}
        for name, settings in GRIDS.items():
            evaluations = []
            for params in settings:
                prediction, _ = walk(name, params, months, x, y, DEV_START, TEST_START - 1, lag)
                score = float(rank_ic(prediction, y[dev_slice]).mean())
                evaluations.append({"model": name, "params": params, "mean_ic": score})
            best = max(evaluations, key=lambda row: row["mean_ic"])
            selected[name] = best["params"]
            for row in evaluations:
                row["selected"] = row is best
            dev_rows.extend(evaluations)
        for name, values in baselines.items():
            dev_rows.append({"model": name, "params": {}, "mean_ic": float(rank_ic(values[dev_slice], y[dev_slice]).mean()), "selected": False})
    test_y = y[test_slice]
    scores = {name: value[test_slice] for name, value in baselines.items()}
    fit_details = {}
    for name, params in selected.items():
        scores[name], fit_details[name] = walk(
            name, params, months, x, y, TEST_START, END, lag, keep_fits=include_importance
        )
    importance = []
    if include_importance:
        rng = np.random.default_rng(SEED)
        for model_name, yearly_fits in fit_details.items():
            baseline_ic = rank_ic(scores[model_name], test_y).mean()
            for group, columns in GROUPS.items():
                if group == "Broad market state":
                    continue  # This group is constant across industries within a month.
                col_ids = [FEATURES.index(name) for name in columns]
                ic_values = []
                for _ in range(8):
                    shuffled_scores = []
                    for fit, original in yearly_fits:
                        copy = original.copy()
                        for month in range(len(copy)):
                            permutation = rng.permutation(copy.shape[1])
                            copy[month][:, col_ids] = original[month, permutation][:, col_ids]
                        shuffled_scores.append(fit.predict(copy.reshape(-1, len(FEATURES))).reshape(copy.shape[:2]))
                    ic_values.append(rank_ic(np.concatenate(shuffled_scores), test_y).mean())
                importance.append({"model": model_name, "group": group, "ic_drop": float(baseline_ic - np.mean(ic_values))})
    return {
        "months": months[test_slice], "target": test_y, "scores": scores, "state": state[test_slice],
        "selected": selected, "dev": dev_rows, "importance": importance,
    }


def orders(scores):
    # Input columns are alphabetical. Stable ordering makes cutoff ties reproducible.
    return np.argsort(-scores, axis=1, kind="stable")


def holdings(scores, k):
    rank = orders(scores)
    w = np.zeros_like(scores)
    np.put_along_axis(w, rank[:, :k], 1 / k, axis=1)
    return w


def backtest(weights, industry_returns):
    gross = np.sum(weights * industry_returns, axis=1)
    turnover = np.empty(len(weights))
    turnover[0] = 1.0  # Initial move from cash to fully invested.
    drifted = weights[:-1] * (1 + industry_returns[:-1]) / (1 + gross[:-1, None])
    turnover[1:] = 0.5 * np.sum(np.abs(weights[1:] - drifted), axis=1)
    return gross, turnover


def net_returns(gross, turnover, fee_bps):
    return (1 - turnover * fee_bps / 10000) * (1 + gross) - 1


def performance(values, rf):
    wealth = np.r_[1.0, np.cumprod(1 + values)]
    excess = values - rf
    return {
        "cagr": float(wealth[-1] ** (12 / len(values)) - 1),
        "mean": float(values.mean() * 12),
        "vol": float(values.std(ddof=1) * np.sqrt(12)),
        "sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(12)),
        "max_drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
        "terminal_wealth": float(wealth[-1]),
    }


def bootstrap_indices(n, block, draws=4999):
    rng = np.random.default_rng(SEED + block)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    return ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def interval(values, indices):
    low, high = np.quantile(values[indices].mean(axis=1), (0.025, 0.975))
    return {"estimate": float(values.mean()), "low": float(low), "high": float(high)}


def hac_factor_regression(active_net, factors, lag=6):
    x = np.column_stack([np.ones(len(factors)), factors])
    coefficients = np.linalg.lstsq(x, active_net, rcond=None)[0]
    residual = active_net - x @ coefficients
    scores = x * residual[:, None]
    meat = scores.T @ scores
    for step in range(1, lag + 1):
        covariance = scores[step:].T @ scores[:-step]
        meat += (1 - step / (lag + 1)) * (covariance + covariance.T)
    bread = np.linalg.inv(x.T @ x)
    covariance = (bread @ meat @ bread) * len(x) / (len(x) - x.shape[1])
    alpha, se = coefficients[0] * 12, np.sqrt(covariance[0, 0]) * 12
    return {
        "alpha": float(alpha), "low": float(alpha - 1.96 * se),
        "high": float(alpha + 1.96 * se), "p_value": float(2 * norm.sf(abs(alpha / se))),
        "r2": float(1 - np.sum(residual ** 2) / np.sum((active_net - active_net.mean()) ** 2)),
        "loadings": {name: float(value) for name, value in zip(FACTORS, coefficients[1:])},
    }


def analyze(result, returns, factors, include_details=True):
    months = result["months"]
    target = result["target"]
    industry_returns = returns.loc[months].to_numpy()
    rf = factors.loc[months, "RF"].to_numpy()
    rankings, economic, deciles, monthly = {}, {}, {}, {}
    for name, score in result["scores"].items():
        ic = rank_ic(score, target)
        ranking = orders(score)
        sorted_actual = np.take_along_axis(target, ranking, axis=1)
        row = {
            "ic": float(ic.mean()), "positive_ic_share": float(np.mean(ic > 0)),
            "top_minus_bottom": float((sorted_actual[:, :10] - sorted_actual[:, -10:]).mean() * 12),
        }
        if name in ("ridge", "boosting"):
            squared_error = np.sum((target - score) ** 2)
            row["r2_oos_zero"] = float(1 - squared_error / np.sum(target ** 2))
            row["rmse"] = float(np.sqrt(squared_error / target.size))
        rankings[name] = row
        monthly[name] = {"ic": ic}
        deciles[name] = [float(bucket.mean() * 12) for bucket in np.array_split(sorted_actual, 10, axis=1)[::-1]]

    for name in STRATEGIES:
        w = np.full_like(industry_returns, 1 / industry_returns.shape[1]) if name == "equal" else holdings(result["scores"][name], 10)
        gross, turnover = backtest(w, industry_returns)
        paths = {cost: net_returns(gross, turnover, cost) for cost in COSTS}
        monthly.setdefault(name, {}).update({"gross": gross, "turnover": turnover, "net10": paths[10]})
        economic[name] = {
            "monthly_turnover": float(turnover.mean()), "fees": {str(cost): performance(values, rf) for cost, values in paths.items()}
        }

    comparisons, subgroups = {}, {}
    for name in ("boosting", "ridge"):
        delta_ic = monthly[name]["ic"] - monthly["momentum"]["ic"]
        delta_return = (monthly[name]["net10"] - monthly["momentum"]["net10"]) * 12
        comparisons[name] = {
            str(block): {"ic": interval(delta_ic, index), "net_return": interval(delta_return, index)}
            for block in ([6, 12, 24] if include_details else [12])
            for index in [bootstrap_indices(len(months), block)]
        }
        selectors = {
            "1995–2009": months.year <= 2009, "2010–2025": months.year >= 2010,
            "Positive or flat prior market": result["state"] >= 0, "Negative prior market": result["state"] < 0,
        }
        subgroups[name] = {
            label: {"months": int(mask.sum()), "delta_ic": float(delta_ic[mask].mean()), "delta_return": float(delta_return[mask].mean())}
            for label, mask in selectors.items() if mask.any()
        }
    summary = {"rankings": rankings, "economic": economic, "deciles": deciles, "comparisons": comparisons, "subgroups": subgroups}
    if include_details:
        factor_values = factors.loc[months, FACTORS].to_numpy()
        summary["factor_regression"] = {
            name: hac_factor_regression(monthly[name]["net10"] - monthly["equal"]["net10"], factor_values)
            for name in STRATEGIES if name != "equal"
        }
        breadth_paths = {
            (name, k): net_returns(*backtest(holdings(score, k), industry_returns), 10)
            for name, score in result["scores"].items() for k in (5, 10, 15)
        }
        summary["breadth"] = [
            {"model": name, "k": k, **performance(path, rf)}
            for (name, k), path in breadth_paths.items()
        ]
        index = bootstrap_indices(len(months), 12)
        summary["breadth_comparisons"] = {
            name: {
                str(k): interval((breadth_paths[name, k] - breadth_paths["momentum", k]) * 12, index)
                for k in (5, 10, 15)
            }
            for name in ("boosting", "ridge")
        }
    return summary, monthly


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--refresh", action="store_true", help="Replace the cached ZIPs with the current official vintage")
    parser.add_argument("--offline", action="store_true", help="Fail if any official ZIP is missing in the cache")
    parser.add_argument("--strict-vintage", action="store_true", help="Require analysis-slice hashes to match the reference")
    parser.add_argument("--universe", choices=["industries", "characteristics"], default="industries")
    args = parser.parse_args()
    output = args.output / args.universe
    output.mkdir(parents=True, exist_ok=True)
    returns, factors, sources = ingest(args.raw_dir, args.refresh, args.offline, args.universe)
    reference = ROOT / "manifests" / (args.universe + ".json")
    if reference.exists():
        old = json.loads(reference.read_text(encoding="utf-8"))
        changed = [key for key, info in sources.items() if old[key]["sha256_analysis_slice"] != info["sha256_analysis_slice"]]
        if changed:
            message = "Official analysis-window values differ from the recorded reference for " + ", ".join(changed)
            if args.strict_vintage:
                raise ValueError(message)
            print("Warning: " + message, file=sys.stderr)
    elif args.strict_vintage:
        raise FileNotFoundError(reference)
    with threadpool_limits(limits=1):
        result = fit_models(design(returns, factors, 2), 2, include_importance=True)
        summary, monthly = analyze(result, returns, factors)
        delayed = fit_models(design(returns, factors, 3), 3, selected=result["selected"])
        delay_summary, _ = analyze(delayed, returns, factors, include_details=False)

    months = result["months"]
    summary.update({
        "metadata": {
            "train_start": str(TRAIN_START), "dev_start": str(DEV_START), "test_start": str(TEST_START),
            "test_end": str(END), "months": len(months), "industries": returns.shape[1], "feature_count": len(FEATURES),
            "test_predictions_per_model": int(result["target"].size),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "labels": LABELS, "sources": sources, "development": result["dev"], "selected": result["selected"],
        "importance": result["importance"], "extra_delay": {
            "rankings": delay_summary["rankings"], "economic": delay_summary["economic"],
            "comparisons": delay_summary["comparisons"]
        },
    })
    json_write(output / "study_results.json", summary)
    json_write(output / "data_manifest.json", sources)
    monthly_result = pd.DataFrame({
        "month": months.astype(str), "risk_free": factors.loc[months, "RF"].to_numpy(),
        "prior_market_up": result["state"] >= 0,
        **{f"{name}_{field}": values for name, metrics in monthly.items() for field, values in metrics.items()},
    })
    monthly_result.to_csv(output / "monthly_metrics.csv", index=False, float_format="%.12g")
    ranks = {}
    for name, scores in result["scores"].items():
        ordinal = np.argsort(orders(scores), axis=1) + 1
        ranks[f"{name}_rank"] = ordinal.ravel()
    rankings = pd.DataFrame({
        "month": np.repeat(months.astype(str), returns.shape[1]),
        "industry": np.tile(returns.columns, len(months)),
        **ranks,
    })
    rankings.to_csv(output / "industry_ranks.csv", index=False)
    print(f"Study complete: {len(months)} months × {returns.shape[1]} industries")
    for name in STRATEGIES:
        stats = summary["economic"][name]["fees"]["10"]
        rank = summary["rankings"].get(name, {}).get("ic", float("nan"))
        print(f"{LABELS[name]:<18} IC {rank:+.4f} | net CAGR {stats['cagr']:.2%} | Sharpe {stats['sharpe']:.3f}")


if __name__ == "__main__":
    main()
