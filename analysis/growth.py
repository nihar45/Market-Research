"""Paired growth comparisons for the monthly top-ten portfolios."""
from pathlib import Path

import numpy as np
import pandas as pd

from study import ROOT, bootstrap_indices


def cagr(returns):
    """Geometric annual growth from monthly returns along the last axis."""
    return np.expm1(12 * np.log1p(returns).mean(axis=-1))


def paired_growth(frame, block):
    """Keep both strategies on the same resampled calendar, in percentage points."""
    pair = frame[["boosting_net10", "momentum_net10"]].to_numpy().T
    if not np.isfinite(pair).all() or (pair <= -1).any():
        raise ValueError("Expected finite monthly returns above -100%")
    boosting, momentum = 100 * cagr(pair)
    indices = bootstrap_indices(pair.shape[1], block)
    gaps = 100 * (cagr(pair[0, indices]) - cagr(pair[1, indices]))
    lo, hi = np.quantile(gaps, [0.025, 0.975])
    return dict(block_months=block, boosting_pct=boosting, momentum_pct=momentum,
                difference_pp=boosting - momentum, lower_pp=lo, upper_pp=hi)


def growth_table(outputs: Path):
    rows = []
    expected = pd.period_range("1995-01", "2025-12", freq="M")
    for panel in ("industries", "characteristics"):
        frame = pd.read_csv(outputs / panel / "monthly_metrics.csv")
        if not pd.PeriodIndex(frame.month, freq="M").equals(expected):
            raise ValueError(f"Missing, repeated or out-of-order months in {panel}")
        for block in (6, 12, 24):
            rows.append(dict(panel=panel, **paired_growth(frame, block)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    growth_table(ROOT / "outputs").to_csv(
        ROOT / "outputs/market/paired_growth.csv", index=False, float_format="%.8f"
    )
