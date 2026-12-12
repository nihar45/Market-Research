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

# Regenerate market exhibits from the same rows used by the tests.
market = ROOT / "outputs" / "market"
losses = pd.read_csv(market / "paired_losses.csv")
losses = losses[losses.block == 12]
paths = pd.read_csv(market / "allocation_paths.csv", parse_dates=["month"])
scores = pd.read_csv(market / "scores.csv")
allocation = pd.read_csv(market / "allocations.csv")
names = {"frequency": "Historical rate", "logit": "Logistic", "trees": "Randomized trees", "blend": "Mean of models"}
rules = {"equity": "Equity", "trend": "Trend", "volatility": "Risk target", "probability": "Probability"}
fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True, layout="constrained")
for (key, name), color in zip(rules.items(), palette):
    wealth = (1 + paths[key + "_net"]).cumprod()
    axes[0].plot(paths.month, wealth, lw=1.1, label=name, color=color)
    axes[1].plot(paths.month, 100*(wealth / wealth.cummax().clip(lower=1)-1), lw=1, color=color)
axes[0].legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
axes[0].set_ylabel("Wealth per dollar")
axes[1].set_ylabel("Drawdown (%)")
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
fig.savefig(paper / "figures" / "allocation.pdf")
fig.savefig(paper / "figures" / "allocation.png", dpi=155)

fig, ax = plt.subplots(figsize=(6.2, 3.35), layout="constrained")
for i, row in enumerate(losses.itertuples()):
    ax.plot([row.low, row.high], [i,i], color=palette[i % 3], lw=1.7)
    ax.scatter(row.estimate, i, color=palette[i % 3], s=20)
ax.axvline(0, ls="--", lw=.75, color="#222222")
ax.set_yticks(range(len(losses)), [f"{row.horizon}m    {names[row.method]}" for row in losses.itertuples()])
ax.set_xlabel("Brier score difference from the historical rate")
ax.invert_yaxis()
ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig(paper / "figures" / "uncertainty.pdf")

with (paper / "direction.tex").open("w") as f:
    print(r"\begin{tabular}{lrrrrr}\toprule Method & Months & Brier & AUC & Accuracy & Mean $p$\\\midrule", file=f)
    for h, block in scores.groupby("horizon"):
        print(r"\multicolumn{6}{l}{\itshape", str(h), r"month horizon}\\", file=f)
        for row in block.itertuples():
            print(f"{names[row.method]} & {row.n} & {row.brier:.4f} & {row.auc:.3f} & "
                  f"{100*row.accuracy:.1f} & {100*row.mean_probability:.1f}", r"\\", file=f)
    print(r"\bottomrule\end{tabular}",file=f)
with (paper / "allocation.tex").open("w") as f:
    print(r"\begin{tabular}{lrrrrr}\toprule Rule & Equity & CAGR & Volatility & Sharpe & Drawdown\\\midrule", file=f)
    for row in allocation[allocation.bps == 10].itertuples():
        print(f"{rules[row.rule]} & {100*row.mean_weight:.1f} & {100*row.cagr:.2f} & "
              f"{100*row.vol:.2f} & {row.sharpe:.2f} & {100*row.max_drawdown:.1f}", r"\\", file=f)
    print(r"\bottomrule\end{tabular}",file=f)
with (paper / "exposures.tex").open("w") as f:
    print(r"\begin{tabular}{lrrrrr}\toprule Signal & $\alpha$ (\%) & 95\% interval & Market & Mom & $R^2$\\\midrule", file=f)
    for name in panels.values():
        print(r"\multicolumn{6}{l}{\itshape", name, r"}\\", file=f)
        for row in factors:
            if row["panel"] == name:
                print(f"{row['model']} & {100*row['alpha']:.2f} & [{100*row['low']:.2f}, {100*row['high']:.2f}] "
                      f"& {row['Mkt-RF']:.3f} & {row['Mom']:.3f} & {row['r2']:.3f}",r"\\",file=f)
    print(r"\bottomrule\end{tabular}",file=f)
