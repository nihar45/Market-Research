"""Companion comparisons that use paired calendar observations."""
import numpy as np
import pandas as pd

from study import bootstrap_indices, interval


def holm(p_values):
    """Return step-down adjusted p-values in the original hypothesis order."""
    order = np.argsort(p_values)
    scaled = np.asarray(p_values)[order] * np.arange(len(order), 0, -1)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted


def paired_losses(predictions):
    rows = []
    for horizon, sub in predictions.groupby("horizon"):
        for block in (6, 12, 24):
            draws = bootstrap_indices(len(sub), block)
            for signal in ("logit", "trees", "blend"):
                y = sub.beat_bills
                diff = ((sub[signal]-y)**2 - (sub.frequency-y)**2).to_numpy()
                centered = (diff - diff.mean())[draws].mean(axis=1)
                p_value = (1 + (np.abs(centered) >= abs(diff.mean())).sum()) / (len(draws)+1)
                rows.append(dict(horizon=horizon, method=signal, block=block, p_value=p_value,
                                 **interval(diff, draws)))
    out = pd.DataFrame(rows)
    out["holm_p"] = out.groupby("block").p_value.transform(holm)
    return out


def risk_diagnostics(paths, rf):
    """Compare with exposure-matched monthly rebalancing as an ex post diagnostic."""
    rows = []
    # Equity path includes an initial ten-basis-point trade.
    market = paths.equity_net.to_numpy(copy=True)
    market[0] = (1 + market[0]) / .999 - 1
    for signal in ("equity", "trend", "probability", "volatility"):
        share = paths[signal + "_weight"].to_numpy().mean()
        net = paths[signal + "_net"].to_numpy()
        gross = share * market + (1-share) * rf
        drift = share * (1+market[:-1]) / (1+gross[:-1])
        turnover = np.r_[share, np.abs(share - drift)]
        matched = (1+gross) * (1-.001*turnover) - 1
        difference = 12 * (net - matched)
        for start, end in (("1995", "2025"), ("1995","2009"), ("2010","2025")):
            mask = (paths.index.year >= int(start)) & (paths.index.year <= int(end))
            rows.append(dict(rule=signal, start=start, end=end, months=mask.sum(), weight=share,
                             **interval(difference[mask], bootstrap_indices(mask.sum(), 12))))
    return pd.DataFrame(rows)
