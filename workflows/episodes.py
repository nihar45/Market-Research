"""Compound selected net return windows from a previously generated allocation path."""
from pathlib import Path

import pandas as pd

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "market"
WINDOWS = [("2000-03", "2002-10"), ("2007-10", "2009-03"),
           ("2020-02", "2020-04"), ("2022-01", "2022-12")]


def summarize(directory=OUTPUT):
    paths = pd.read_csv(directory / "allocation_paths.csv", index_col="month")
    records = []
    for first, last in WINDOWS:
        part = paths.loc[first:last]
        for rule in ("equity", "trend", "volatility", "probability"):
            records.append({
                "first": first, "last": last, "rule": rule, "months": len(part),
                "equity_months": part[rule + "_weight"].sum(),
                "net_return": (1 + part[rule + "_net"]).prod() - 1,
            })
    pd.DataFrame(records).to_csv(directory / "episodes.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    summarize()
