"""Figures for the paper, drawn from small result files (no model, no GPU; run it on any machine with matplotlib).

  python replication/figures.py heat <folder with <model>_poly_heat.json> <out folder>
      one heat map per model: how many of their first 20 (below the diagonal) and first 100 neurons (above it) two
      separate searches share. Typed, spoken and other-dataset searches are separated by lines. Board R10.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"voxtral": "Voxtral Mini 3B", "minicpmo45": "MiniCPM-o 4.5", "gemma3n": "Gemma 3n E4B", "qwen3omni": "Qwen3-Omni 30B-A3B",
         "qwen25omni7b": "Qwen2.5-Omni-7B", "phi4mm": "Phi-4-multimodal", "kimiaudio": "Kimi-Audio 7B", "qwen25omni3b": "Qwen2.5-Omni-3B"}


def heat(src, out):
    files = [src / f"{m}_poly_heat.json" for m in NAMES if (src / f"{m}_poly_heat.json").exists()]
    fig, axes = plt.subplots(4, 2, figsize=(11, 21.5), constrained_layout=True)
    for ax in axes.flat[len(files):]:
        ax.axis("off")
    for ax, f in zip(axes.flat, files):
        d = json.loads(f.read_text())
        s20, s100 = np.array(d["shared"]["20"]) / 20, np.array(d["shared"]["100"]) / 100
        n = len(d["searches"])
        m = np.where(np.tri(n, k=-1, dtype=bool), s20, s100)
        np.fill_diagonal(m, np.nan)
        im = ax.imshow(m * 100, vmin=0, vmax=100, cmap="viridis")
        lab = [x.replace(".v1", "") for x in d["searches"]]
        ax.set_xticks(range(n), lab, rotation=90, fontsize=7)
        ax.set_yticks(range(n), lab, fontsize=7)
        kinds = ["spoken" if x.endswith(".v1") else "typed" if len(x) == 2 else "data" for x in d["searches"]]
        for i in range(1, n):
            if kinds[i] != kinds[i - 1]:
                ax.axhline(i - 0.5, color="white", lw=1.5)
                ax.axvline(i - 0.5, color="white", lw=1.5)
        for k in dict.fromkeys(kinds):
            ax.text(np.mean([i for i, x in enumerate(kinds) if x == k]), -1.0, {"data": "other datasets"}.get(k, k), ha="center", fontsize=8)
        ax.set_title(NAMES[d["model"]], fontsize=11, pad=14)
    fig.colorbar(im, ax=axes, shrink=0.35, label="neurons in common, %  (below the diagonal: first 20; above: first 100)")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "heat_searches.pdf")
    print(f"wrote {out / 'heat_searches.pdf'} ({len(files)} models)")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "heat":
        raise SystemExit(__doc__)
    heat(Path(sys.argv[2]), Path(sys.argv[3]))
