"""Rolling market direction probabilities and funded portfolio experiments."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from study import SEED, bootstrap_indices, interval, performance, net_returns, backtest

MODELS = ["frequency", "logit", "trees", "blend"]


def predictors(industries, factors):
    market = factors["Mkt-RF"] + factors["RF"]
    log = np.log1p(market)
    total = log.cumsum()
    return pd.DataFrame({
        "last": market,
        "quarter": log.rolling(3).sum(),
        "year": log.rolling(12).sum(),
        "volatility": market.rolling(12).std(),
        "drawdown": total - total.rolling(12).max(),
        "breadth": industries.gt(0).mean(axis=1).rolling(3).mean(),
        "dispersion": industries.std(axis=1).rolling(3).mean(),
        "bill": factors.RF,
        "value": factors.HML.rolling(6).mean(),
        "size": factors.SMB.rolling(6).mean(),
    })


def forward_spread(factors, horizon):
    """At each row t compare the two buy-and-hold paths for t through t+h-1."""
    market = factors["Mkt-RF"] + factors.RF

    def growth(r):
        return np.exp(np.log1p(r).rolling(horizon).sum()).shift(1 - horizon)

    return growth(market) - growth(factors.RF)


def forecast(features, factors, targets, horizon):
    # Each row is indexed by the intended first holding month.
    values = features.copy()
    values.index = values.index + 2
    y = forward_spread(factors, horizon)
    records = []
    for year in targets.year.unique():
        dates = targets[targets.year == year]
        cutoff = pd.Period(f"{year}-01", freq="M") - 2
        last_start = cutoff - (horizon - 1)
        train = values.loc["1974-01":last_start]
        valid = y.reindex(train.index)
        if train.empty or valid.isna().any() or train.isna().any().any():
            raise ValueError("Incomplete training window")
        labels = valid.gt(0).astype(int)
        future = values.loc[dates]
        p = pd.DataFrame(index=dates)
        p["frequency"] = labels.mean()
        estimators = {
            "logit": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000)),
            "trees": ExtraTreesClassifier(n_estimators=160, min_samples_leaf=24,
                                          max_features="sqrt", random_state=SEED, n_jobs=1),
        }
        for name, model in estimators.items():
            p[name] = model.fit(train, labels).predict_proba(future)[:, 1]
        p["blend"] = (p.logit + p.trees) / 2
        p["input_end"] = (dates - 2).astype(str)
        p["last_training_outcome"] = str(cutoff)
        p["training_months"] = len(train)
        p["horizon"] = horizon
        records.append(p)
    return pd.concat(records).rename_axis("month")


def evaluate(frame, y):
    outcome = y.loc[frame.index].gt(0).astype(int).to_numpy()
    if y.loc[frame.index].isna().any():
        raise ValueError("Evaluation requires complete future returns")
    blocks = bootstrap_indices(len(frame), 12)
    rows, calibration = [], []
    for name in MODELS:
        p = frame[name].to_numpy()
        loss = (p - outcome)**2
        gap = interval(loss - (frame.frequency.to_numpy() - outcome)**2, blocks)
        rows.append(dict(method=name, n=len(p), fraction_up=outcome.mean(), brier=loss.mean(),
                         auc=roc_auc_score(outcome, p), accuracy=((p >= .5) == outcome).mean(),
                         mean_probability=p.mean(), **gap))
        for lower, upper in zip([0, .45, .55, .65, .75], [.45, .55, .65, .75, 1.01]):
            mask = (p >= lower) & (p < upper)
            if mask.any():
                calibration.append(dict(method=name, lower=lower, upper=min(upper, 1),
                                        n=mask.sum(), forecast=p[mask].mean(), observed=outcome[mask].mean()))
    return pd.DataFrame(rows), pd.DataFrame(calibration)


def allocations(frame, factors):
    """No borrowing. Costs apply to the amount moved between equity and bills."""
    market = factors["Mkt-RF"] + factors.RF
    sigma = market.rolling(12).std().shift(2).loc[frame.index] * np.sqrt(12)
    weights = {
        "equity": np.ones(len(frame)),
        "trend": (np.log1p(market).rolling(12).sum().shift(2).loc[frame.index] > 0).astype(float),
        "volatility": np.minimum(1, .12 / sigma),
        "probability": (frame.blend >= .5).astype(float),
    }
    rf = factors.RF.loc[frame.index].to_numpy()
    equity = market.loc[frame.index].to_numpy()
    paths = pd.DataFrame(index=frame.index)
    metrics = []
    for name, w in weights.items():
        w = np.asarray(w)
        gross = w * equity + (1 - w) * rf
        drift = w[:-1] * (1 + equity[:-1]) / (1 + gross[:-1])
        turnover = np.r_[w[0], np.abs(w[1:] - drift)]
        paths[name + "_weight"] = w
        paths[name + "_turnover"] = turnover
        paths[name + "_net"] = net_returns(gross, turnover, 10)
        for fee in (0, 10, 50):
            net = net_returns(gross, turnover, fee)
            metrics.append(dict(rule=name, bps=fee, mean_weight=w.mean(), turnover=turnover.mean(),
                                **performance(net, rf)))
    return paths, pd.DataFrame(metrics)


def band_weights(ranks, hold=10, keep=15):
    """Retain incumbents while in the top keep, fill remaining slots by rank."""
    if not 0 < hold <= keep <= ranks.shape[1]:
        raise ValueError("Require hold <= keep <= universe size")
    w = np.zeros(ranks.shape)
    owned = np.zeros(ranks.shape[1], dtype=bool)
    for i, row in enumerate(ranks):
        owned &= row <= keep
        eligible = np.argsort(row)
        buys = eligible[~owned[eligible]][:hold - owned.sum()]
        owned[buys] = True
        w[i, owned] = 1 / hold
    return w


def turnover_experiment(ranks, returns, rf):
    estimates = []
    for signal in ("momentum", "ridge", "boosting"):
        table = ranks.pivot(index="month", columns="industry", values=signal + "_rank")
        table.index = pd.PeriodIndex(table.index, freq="M")
        actual = returns.loc[table.index, table.columns].to_numpy()
        for keep in (10, 15):
            weights = band_weights(table.to_numpy(), keep=keep)
            gross, turnover = backtest(weights, actual)
            for fee in (0, 10, 25, 50):
                net = net_returns(gross, turnover, fee)
                estimates.append(dict(signal=signal, exit_rank=keep, bps=fee,
                                      turnover=turnover.mean(), **performance(net, rf.loc[table.index].to_numpy())))
    return pd.DataFrame(estimates)
