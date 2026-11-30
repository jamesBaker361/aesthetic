# The write-up of the CelebA-HQ CASL sweep (casl_faces.py, scripts/casl_faces_sweep.sh), from {root}/*/results.csv
# and {root}/*/grids/. -> {out_dir}/:
#   final.csv / final.tex   each stage-2 "{run} {snapshot}" (--picks, default {root}/best_configs.txt) x attribute x
#                           k: at the attribute's best alpha (highest EPR among the alphas whose |target change| is
#                           at least --min_target, else among all), EPR, EPR_real, the signed target change, dCLIP,
#                           and over every alpha the largest dCLIP; dL_clip; the "Recon." EPR_real (k = 0)
#   sweep.csv / sweep.tex   every stage-1 config x snapshot at k = 1, averaged over Smiling and Blond_Hair as
#                           casl_faces_summary.py does: best-alpha EPR, |target change|, dCLIP, dL_clip, fire rate
#   curves_{run}_s{step}.png EPR, signed target change and dCLIP against alpha: a row per k, a line per attribute
#   grids_{run}_s{step}.png the first test image per attribute: real | reconstruction | each alpha (k = 1)
# Run (after STAGE=2): sbatch runpycpu_chip.sh casl_faces_report.py   (or locally: --root casl_faces)
import argparse
import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default="evaluation/casl_faces")
parser.add_argument("--out_dir", type=str, default=None, help="default {root}/report")
parser.add_argument("--picks", type=str, default=None, help="'{run} {snapshot}' lines, default {root}/best_configs.txt")
parser.add_argument("--min_target", type=float, default=0.5)
parser.add_argument("--stage1_attrs", type=str, nargs="+", default=["Smiling", "Blond_Hair"])
parser.add_argument("--tile", type=int, default=256, help="casl_faces.py's grid tile size")

ATTRS = ["Smiling", "Young", "Beards", "Big_Nose", "Blond_Hair"]
NAMES = {"Big_Nose": "Big Nose", "Blond_Hair": "Blond Hair"}
BLOCKS = {"down_blocks.2.attentions.1": "down.2.1", "mid_block.attentions.0": "mid.0"}
PIPES = {("turbo", "noise"): "Turbo, noise", ("turbo", "invert"): "Turbo, inversion",
         ("base", "invert"): "Base, inversion"}


def best_alpha(edits: pd.DataFrame, keys: list, min_target: float) -> pd.DataFrame:
    '''Per keys group, the row with the highest EPR among those with d_target >= min_target (else among all).'''
    ok = edits["d_target"] >= min_target
    pool = edits[ok | ~ok.groupby([edits[c] for c in keys]).transform("any")]
    return pool.loc[pool.groupby(keys)["EPR"].idxmax()]


def fmt(v, d=3):
    return "--" if pd.isna(v) else f"{v:.{d}f}"


def config_label(r) -> str:
    return (f"{PIPES.get((r.model, r.start), r.model)} & {BLOCKS.get(r.block, r.block)} & {r.lr:g} & "
            f"{r.lambda_clip:g}:{r.lambda_recon:g}")


def final_table(df: pd.DataFrame, picks: list, min_target: float, out_dir: str):
    rows = []
    for run, step in picks:
        d = df[(df["run"] == run) & (df["step"] == step)]
        assert len(d), f"no rows for {run} s{step}"
        edits = d[(d["k"] > 0) & (d["alpha"] > 0)]
        best = best_alpha(edits, ["attribute", "k"], min_target).set_index(["attribute", "k"])
        dclip_max = edits.groupby(["attribute", "k"])["d_clip"].max()
        recon = d[d["k"] == 0].groupby("attribute")["EPR_real"].first()
        for (attr, k), r in best.iterrows():
            rows.append({"run": run, "step": step, "attribute": attr, "k": k, "alpha": r["alpha"], "EPR": r["EPR"],
                         "EPR_real": r["EPR_real"], "EPR_recon": recon.get(attr, np.nan), "d_target": r["d_target"],
                         "d_target_signed": r["d_target_signed"], "d_clip": r["d_clip"],
                         "d_clip_max": dclip_max[(attr, k)], "dL_clip": r["dL_clip"], "fire": r["fire"]})
    out = pd.DataFrame(rows)
    out["order"] = out["attribute"].map({a: n for n, a in enumerate(ATTRS)})
    out = out.sort_values(["run", "step", "order", "k"]).drop(columns="order")
    out.to_csv(os.path.join(out_dir, "final.csv"), index=False)
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{CASL-Steer on CelebA-HQ with unconditional SDXL, per attribute and number of steered "
             r"latents \(k\), at each attribute's best \(\alpha\) (highest EPR among the \(\alpha\) that change the "
             rf"target logit by at least {min_target:g} on average). EPR \(\uparrow\) is against the reconstruction; "
             r"EPR\textsubscript{real} against the real image, with the reconstruction's own (``Recon.'') beside it; "
             r"\(\Delta f_c\) is the mean signed target-logit change; \(\Delta\)CLIP the change in CLIP ViT-L/14 "
             r"score with the target text at that \(\alpha\) and its largest over every \(\alpha\); "
             r"\(\Delta\mathcal{L}_{\text{CLIP}}\) the fall in the training CLIP loss (\(>0\): it fell).}",
             r"\label{table:casl_faces}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{|l|c|c|ccc|c|cc|c|c|}", r"\hline",
             r"    Attribute & \(k\) & \(\alpha\) & EPR & EPR\textsubscript{real} & Recon. & \(\Delta f_c\) & "
             r"\(\Delta\)CLIP & max \(\Delta\)CLIP & \(\Delta\mathcal{L}_{\text{CLIP}}\) & fires (\%) \\"]
    for (run, step), g in out.groupby(["run", "step"], sort=False):
        c = df[df["run"] == run].iloc[0]
        lines += [r"\hline", rf"    \multicolumn{{11}}{{|l|}}{{\textit{{{config_label(c).replace(' & ', ', ')}, "
                             rf"{step:,} steps}}}} \\", r"\hline"]
        for r in g.itertuples():
            lines.append(f"    {NAMES.get(r.attribute, r.attribute)} & {r.k} & {r.alpha:g} & {fmt(r.EPR)} & "
                         f"{fmt(r.EPR_real)} & {fmt(r.EPR_recon)} & {r.d_target_signed:+.3f} & {r.d_clip:+.4f} & "
                         f"{r.d_clip_max:+.4f} & {fmt(r.dL_clip, 4)} & {100 * r.fire:.1f} \\\\")
    lines += [r"\hline", r"\end{tabular}}", r"\end{table*}"]
    with open(os.path.join(out_dir, "final.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def sweep_table(df: pd.DataFrame, attrs: list, min_target: float, out_dir: str):
    edits = df[(df["k"] == 1) & (df["alpha"] > 0) & df["attribute"].isin(attrs)]
    keys = ["run", "step"]
    best = best_alpha(edits, keys + ["attribute"], min_target)
    out = best.groupby(keys).agg(EPR=("EPR", "mean"), d_target=("d_target", "mean"), d_clip=("d_clip", "mean"),
                                 dL_clip=("dL_clip", "mean"), n_attrs=("attribute", "nunique"))
    out = out.join(edits.groupby(keys).agg(d_clip_max=("d_clip", "max"), fire=("fire", "mean"))).reset_index()
    config = df.drop_duplicates("run").set_index("run")[["model", "start", "block", "lr", "lambda_clip",
                                                         "lambda_recon"]]
    out = out.join(config, on="run").sort_values(["model", "start", "block", "lr", "lambda_clip", "step"])
    out.to_csv(os.path.join(out_dir, "sweep.csv"), index=False)
    top = out["EPR"].max()
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{The stage-1 sweep: CASL-Steer (\(k = 1\)) on {' and '.join(NAMES.get(a, a) for a in attrs)}"
             r", averaged over the two, at each attribute's best \(\alpha\) (as Table~\ref{table:casl_faces}); "
             r"\(|\Delta f_c|\) is the mean absolute target-logit change, fires the share of patches on which the "
             r"steered latent is active. The best EPR is in \textbf{bold}.}",
             r"\label{table:casl_faces_sweep}", r"\resizebox{\columnwidth}{!}{%",
             r"\begin{tabular}{|llcc|r|cccc|c|}", r"\hline",
             r"    Pipeline & Block & lr & \(\lambda_{\text{CLIP}}:\lambda_{\text{rec}}\) & Steps & EPR & "
             r"\(|\Delta f_c|\) & \(\Delta\)CLIP & max \(\Delta\)CLIP & fires (\%) \\", r"\hline"]
    for r in out.itertuples():
        e = fmt(r.EPR)
        e = "\\textbf{" + e + "}" if r.EPR == top else e
        lines.append(f"    {config_label(r)} & {r.step:,} & {e} & "
                     f"{fmt(r.d_target)} & {r.d_clip:+.4f} & {r.d_clip_max:+.4f} & {100 * r.fire:.1f} \\\\")
    lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    with open(os.path.join(out_dir, "sweep.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def curves(df: pd.DataFrame, run: str, step: int, out_dir: str):
    d = df[(df["run"] == run) & (df["step"] == step) & (df["k"] > 0)].sort_values("alpha")
    ks = sorted(d["k"].unique())
    fig, axes = plt.subplots(len(ks), 3, figsize=(15, 3.3 * len(ks)), squeeze=False)
    colors = dict(zip(ATTRS, plt.cm.tab10.colors))
    for row, k in zip(axes, ks):
        for attr, g in d[d["k"] == k].groupby("attribute"):
            for ax, col in zip(row, ["EPR", "d_target_signed", "d_clip"]):
                ax.plot(g["alpha"], g[col], marker="o", ms=3, color=colors.get(attr), label=NAMES.get(attr, attr))
        for ax, title, ref in zip(row, ["EPR", "signed target-logit change", "dCLIP (ViT-L/14)"], [1, 0, 0]):
            ax.axhline(ref, color="gray", lw=0.8)
            ax.set_title(f"{title}, k = {k}")
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("alpha")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle(f"{run}, {step:,} steps")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"curves_{run}_s{step}.png"), dpi=150)
    plt.close(fig)


def grids(df: pd.DataFrame, root: str, run: str, step: int, tile: int, out_dir: str):
    alphas = sorted(df[(df["run"] == run) & (df["k"] == 1) & (df["alpha"] > 0)]["alpha"].unique())
    rows = []
    for attr in ATTRS:
        path = os.path.join(root, run, "grids", f"{attr}_s{step}.jpg")
        if os.path.exists(path):
            img = Image.open(path).convert("RGB")
            rows.append((attr, img.crop((0, 0, img.width, tile))))  # its first test image
    if not rows:
        print(f"  ! no grids for {run} s{step}")
        return
    width = max(r.width for _, r in rows)
    fig, axes = plt.subplots(len(rows), 1, figsize=(width / tile * 1.3, len(rows) * 1.45), squeeze=False)
    labels = ["real", "recon."] + [f"alpha {a:g}" for a in alphas]
    for ax, (attr, img) in zip(axes[:, 0], rows):
        ax.imshow(img)
        ax.set_yticks([])
        ax.set_ylabel(NAMES.get(attr, attr), rotation=0, ha="right", va="center")
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    top = axes[0, 0]
    top.set_xticks([tile * (n + 0.5) for n in range(rows[0][1].width // tile)])
    top.set_xticklabels(labels[:rows[0][1].width // tile], fontsize=8)
    top.xaxis.set_ticks_position("top")
    top.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"grids_{run}_s{step}.png"), dpi=150)
    plt.close(fig)


def main(args):
    out_dir = args.out_dir or os.path.join(args.root, "report")
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.root, "*", "results.csv")))
    assert paths, f"no results.csv under {args.root}"
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    picks_path = args.picks or os.path.join(args.root, "best_configs.txt")
    with open(picks_path) as f:
        picks = [(l.split()[0], int(l.split()[1])) for l in f if l.strip()]
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    sweep = sweep_table(df, args.stage1_attrs, args.min_target, out_dir)
    print(sweep.drop(columns=["model", "start", "block", "lr", "lambda_clip", "lambda_recon"]).to_string(index=False))
    final = final_table(df, picks, args.min_target, out_dir)
    print(final.to_string(index=False))
    for run, step in picks:
        curves(df, run, step, out_dir)
        grids(df, args.root, run, step, args.tile, out_dir)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    matplotlib.use("Agg")  # not on import: the notebook plots inline
    main(parser.parse_args())
