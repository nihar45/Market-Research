"""Build manuscript exhibits from the frozen monthly predictions and backtests."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})
paper = ROOT / "paper"
panels = {"industries": "Industries", "characteristics": "Size and book-to-market"}
methods = {"momentum": "Momentum", "boosting": "Boosting", "ridge": "Ridge", "history": "Historical mean", "equal": "Equal weight"}
palette = ["#303030", "#245878", "#a34a28", "#666c3e", "#79707e"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
rolling, charts = plt.subplots(2, 1, figsize=(8, 4.1), sharex=True, layout="constrained")
rows, factors = [], []
for (key, label), axis, chart in zip(panels.items(), axes, charts):
    path = ROOT / "outputs" / key
    data = pd.read_csv(path / "monthly_metrics.csv", parse_dates=["month"])
    stats = json.loads((path / "study_results.json").read_text())
    for (model, name), color in zip(methods.items(), palette):
        risk = stats["economic"][model]["fees"]["10"]
        rank = stats["rankings"].get(model, {}).get("ic", np.nan)
        turn = stats["economic"][model]["monthly_turnover"]
        rows.append(dict(panel=label, model=name, rank_ic=rank, turnover=turn, **risk))
        axis.plot(data.month, (1 + data[model+"_net10"]).cumprod(), label=name, color=color, lw=1)
        if model in ("ridge", "boosting"):
            change = data[model+"_ic"] - data.momentum_ic
            chart.plot(data.month, change.rolling(36).mean(), color=color, label=name, lw=1)
        if model != "equal":
            reg = stats["factor_regression"][model]
            factors.append(dict(panel=label, model=name, **{k:v for k,v in reg.items() if k!="loadings"}, **reg["loadings"]))
    axis.set(title=label, yscale="log", ylabel="Wealth per initial dollar")
    chart.set(ylabel="Mean IC difference", title=label)
    chart.axhline(0, color="black", lw=.6)
    for ax in (chart, axis):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
axes[0].legend(fontsize=7, frameon=False)
charts[0].legend(fontsize=8, frameon=False)
fig.savefig(paper/"figures"/"wealth.pdf")
rolling.savefig(paper/"figures"/"rank_stability.pdf")
pd.DataFrame(rows).to_csv(paper/"performance.csv", index=False)
pd.DataFrame(factors).to_csv(paper/"factor_regressions.csv", index=False)
with (paper/"performance.tex").open("w") as f:
    print('\\begin{tabular}{lrrrrr}\\hline\nSignal & Mean IC & CAGR (\\%) & Sharpe & Drawdown (\\%) & Turnover (\\%)\\\\\\hline\n\\multicolumn{6}{l}{\\itshape Panel A. Industries}\\\\\n', file=f)
    for r in rows:
        value = "--" if np.isnan(r["rank_ic"]) else f"{r['rank_ic']:.3f}"
        print(f"{r['model']} & {value} & {100*r['cagr']:.2f} & {r['sharpe']:.2f} & {100*r['max_drawdown']:.1f} & {100*r['turnover']:.1f}",r"\\",file=f)
        if r["model"]=="Equal weight" and r["panel"]=="Industries":
            print(r"\hline\multicolumn{6}{l}{\itshape Panel B. Size and book-to-market}\\",file=f)
    print(r"\hline\end{tabular}", file=f)
