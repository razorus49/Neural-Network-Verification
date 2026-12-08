import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("results/results.csv")

for col in ["ibp_naive", "ibp"]:
    df[col] = df[col].astype(str) == "True"

# 1. Percentage proven robust against eps.
g = df.groupby("eps")
summary = pd.DataFrame({
    "IBP (naive)": g["ibp_naive"].mean() * 100,
    "IBP (margin)": g["ibp"].mean() * 100,
    "MILP proved robust": g["milp"].apply(lambda s: (s == "robust").mean() * 100),
    "MILP not refuted": g["milp"].apply(lambda s: (s != "not_robust").mean() * 100),
})


fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(summary.index, summary["MILP proved robust"], "o-", color="C0", label="MILP: proved robust")
ax.plot(summary.index, summary["IBP (margin)"], "s-", color="C1", label="IBP: proved robust (margin)")
ax.plot(summary.index, summary["IBP (naive)"], "s:", color="C1", alpha=0.6, label="IBP: proved robust (naive)")
ax.fill_between(summary.index, summary["MILP proved robust"], summary["MILP not refuted"],
                color="C0", alpha=0.15, label="MILP timeouts (unknown)")
ax.set_xlabel("ε (L∞ radius, pixel units)")
ax.set_ylabel("% of test images")
ax.set_ylim(0, 102)
ax.set_title("Images proved robust: the gap is the cost of abstraction")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("results/robustness_vs_eps.png", dpi=150)
print(summary.round(1).to_string())


# 2. Timing table (markdown, paste into the README).
timing = df.groupby("eps").agg(
    ibp_median_ms=("ibp_time", lambda s: 1000 * s.median()),
    milp_median_s=("milp_time", "median"),
    milp_max_s=("milp_time", "max"),
    timeouts=("milp", lambda s: int((s == "timeout").sum())),
    mean_binaries=("n_binaries", "mean"),
).round(3)
table = timing.to_markdown()
open("results/timing.md", "w").write(table + "\n")
print(table)


# 3. One counterexample: original, perturbed, and the perturbation.
files = sorted(glob.glob("results/cex_*.npz"))
if files:
    d = np.load(files[0])
    eps = float(d["eps"])
    fig, axes = plt.subplots(1, 3, figsize=(8, 3))
    axes[0].imshow(d["x0"].reshape(14, 14), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"original: {int(d['label'])}")
    axes[1].imshow(d["x_adv"].reshape(14, 14), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"perturbed: predicted {int(d['adv_class'])}")
    axes[2].imshow((d["x_adv"] - d["x0"]).reshape(14, 14), cmap="RdBu", vmin=-eps, vmax=eps)
    axes[2].set_title(f"difference (±{eps})")
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    fig.savefig("results/counterexample.png", dpi=150)
    print(f"Counterexample figure from {files[0]}")
