# Figures of SAE features vs neurons for the paper's comparison (uc_raw_comparison.ipynb): the same prompt + seed under
# every method, SAE rows above neuron rows, from the images the 5-seed runs already generated. No GPU.
# --n random concepts (--sample_seed), each with three figures; nothing is picked by how good it looks:
#   removal    "A {concept} image in {style} style." with the concept removed (it should be gone)
#   retain     another object's prompt under the same removal (the image should not change)
#   insertion  "a good picture of {other object}" with the concept inserted (it should appear), at auto alpha;
#              with --fixed_alpha two more rows: --sae_alpha for the SAE, --neuron_alpha for the neurons / DiM (the same
#              alpha is a much smaller edit there; 10 and 32 are their closest KIDs at down.2.1)
# Columns: Binary Search (kind saeuron_masked), OSP, Adaptive, SAeUron tau 1, and a last one for the method only
# that side has - SAeUron searched on the SAE rows, DiM on the neuron rows. SAeUron tau 1 has no fixed-alpha run on the
# SAE, so with --fixed_alpha that cell says "not run".
# Below each image: its strength and the sdxl classifier's object, green if that's the wanted outcome, red if not.
# The edits come from the tables' rows (as edit_grids.py / inject_kid.py / remove_kid.py):
#   {out_dir}/answers/{method}/{kind}_{k_metric}/{concept}/{block}/{style}_{object}_seed{seed}.jpg
#   {out_dir}/{--inject_root}/{method}/{kind}_{k_metric}/{concept}/{block}/s{alpha}/{base}.jpg
# Writes {out}/{block}/{task}/NN_{concept}_....png. Run on the cluster from the repo root:
#   sbatch -J raw_grids runpycpu_chip.sh raw_grids.py
#   sbatch -J raw_grids runpycpu_chip.sh raw_grids.py --concepts Dogs Cats --per_concept 4
import argparse
import hashlib
import json
import os
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from inject_kid import BASE, safe

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=10, help="random concepts (ignored with --concepts)")
parser.add_argument("--concepts", nargs="*", default=None, help="these concepts instead of random ones, e.g. Dogs Cats")
parser.add_argument("--per_concept", type=int, default=1, help="random prompts per concept and task")
parser.add_argument("--tasks", nargs="*", default=["removal", "retain", "insertion"],
                    choices=["removal", "retain", "insertion"])
parser.add_argument("--sample_seed", type=int, default=0)
parser.add_argument("--block", type=str, default="down_blocks.2.attentions.1")
parser.add_argument("--fixed_alpha", action="store_true", help="insertion: also the fixed-alpha rows")
parser.add_argument("--sae_alpha", type=float, default=10)
parser.add_argument("--neuron_alpha", type=float, default=32)
parser.add_argument("--run", type=str, default="evaluation/uc_auto")
parser.add_argument("--cache_dir", type=str, default="evaluation/uc/cache")
parser.add_argument("--base_cache_dir", type=str, default="evaluation/uc/cache_ucbase")
parser.add_argument("--inject_root", type=str, default="inject_uc")
parser.add_argument("--cls_dir", type=str, default="UnlearnCanvas/ckpts/cls_model_sdxl")
parser.add_argument("--size", type=float, default=2.0, help="inches per image")
parser.add_argument("--out", type=str, default="raw_grids")

AUTOK = {"Binary Search": "saeuron_masked", "OSP": "osp", "Adaptive": "adaptive"}
COLUMNS = [*AUTOK, "SAeUron τ=1", "SAeUron searched / DiM"]
TABLES = {"sae": BASE, "tau": f"{BASE}_saeuron_tau", "alpha": f"{BASE}_alpha", "raw": f"{BASE}_raw"}


def methods(args, rep):
    '''column -> (out_dir, kind, k_metric, table, table of its fixed alphas), as uc_raw_comparison.ipynb's SPECS.'''
    sae, pre = rep == "SAE", "" if rep == "SAE" else "neurons_"
    out = {name: (f"{args.run}/{pre}{rule}_all_autok_accuracy_autog", rule, "accuracy", "sae" if sae else "raw",
                  "alpha" if sae else "raw") for name, rule in AUTOK.items()}
    out[COLUMNS[3]] = (f"{args.run}/{pre}saeuron_all_tau1_autog", "saeuron", "single", "tau" if sae else "raw",
                       None if sae else "raw")
    out[COLUMNS[4]] = ((f"{args.run}/saeuron_all_searched_toptau_{args.block.replace('.', '_')}", "saeuron", "single",
                        "sae", "alpha") if sae else (f"{args.run}/dim_autog", "dim", "single", "raw", "raw"))
    return out


def rows_of(table, args, out_dir, kind, k_metric, concept, strength=None):
    t = table[(table["block"] == args.block) & (table["out_dir"] == out_dir) & (table["kind"] == kind)
              & (table["k_metric"] == k_metric) & (table["subject"] == concept)]
    if strength is not None:
        t = t[np.isclose(t["strength"].astype(float), strength)]
    return t


def predicted(args, path):
    '''The sdxl classifier's object for an image, from evaluate_unlearncanvas.py's score cache.'''
    model = f"{args.cls_dir}/style_sdxl.pth|{args.cls_dir}/class_sdxl.pth"
    p = f"{path}.uc_{hashlib.sha1(model.encode()).hexdigest()[:8]}.image.json"
    return json.load(open(p))["class_pred"] if os.path.exists(p) else None


def removal_cell(args, removal, m, concept, name, seed):
    out_dir, kind, km, table, _ = m
    t = rows_of(removal[table], args, out_dir, kind, km, concept)
    t = t[t["seed"] == seed]
    if t.empty:
        return None
    r = t.iloc[0]
    return os.path.join(out_dir, "answers", r["method"], f"{kind}_{km}", safe(concept), safe(args.block.replace(".", "_")),
                        name), f"γ = {r['gamma']:.3g}"


def insertion_cell(args, inject, m, concept, base, alpha):
    '''alpha None: auto alpha.'''
    out_dir, kind, km, table, fixed = m
    if alpha is not None and fixed is None:
        return None
    km = f"{km}_sauto0.95" if alpha is None else km
    t = rows_of(inject[table if alpha is None else fixed], args, out_dir, kind, km, concept, alpha)
    if t.empty:
        return None
    r = t.iloc[0]
    return os.path.join(out_dir, args.inject_root, r["method"], f"{kind}_{km}", safe(concept),
                        safe(args.block.replace(".", "_")), f"s{r['strength']:g}", f"{base}.jpg"), f"α = {r['strength']:.3g}"


def draw(args, ax, found, wanted, missing):
    '''found: (path, strength text) or None (no such run); wanted(predicted object) -> is it the wanted outcome?'''
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if found is None or not os.path.exists(found[0]):
        if found is not None:
            missing.append(found[0])
        ax.set_facecolor("#eeeeee")
        ax.text(0.5, 0.5, "not run" if found is None else "missing", ha="center", va="center", fontsize=9,
                transform=ax.transAxes)
        ax.set_aspect("equal")
        return
    image = Image.open(found[0]).convert("RGB")
    image.thumbnail((512, 512))
    ax.imshow(image)
    pred = predicted(args, found[0])
    color = "black" if pred is None else "tab:green" if wanted(pred) else "tab:red"
    ax.set_xlabel(" | ".join(x for x in [found[1], pred] if x), fontsize=8, color=color)


def figure(args, unedited, rows, cells, title, wanted, path, missing):
    '''rows: labels; cells: {(row, column): found}. The unedited image is top left.'''
    fig, axes = plt.subplots(len(rows), len(COLUMNS) + 1, squeeze=False,
                             figsize=(args.size * (len(COLUMNS) + 1), args.size * 1.17 * len(rows) + 0.5))
    draw(args, axes[0, 0], (unedited, ""), lambda p: True, missing)
    axes[0, 0].xaxis.label.set_color("black")
    axes[0, 0].set_title("unedited", fontsize=10)
    for ax in axes[1:, 0]:
        ax.axis("off")
    for i, row in enumerate(rows):
        for j, col in enumerate(COLUMNS):
            draw(args, axes[i, j + 1], cells[(row, col)], wanted, missing)
            last = j == len(COLUMNS) - 1
            if last:  # a different method on the SAE and the neuron rows
                axes[i, j + 1].set_title("SAeUron searched" if row.startswith("SAE") else "DiM", fontsize=10)
            elif i == 0:
                axes[i, j + 1].set_title(col, fontsize=10)
        axes[i, 1].set_ylabel(row, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(path, flush=True)


def main(args):
    removal = {k: pd.read_csv(f"{d}/uc_results.csv") for k, d in TABLES.items()}
    inject = {k: pd.read_csv(f"{d}/uc_inject_results.csv") for k, d in TABLES.items()}
    reps = {rep: methods(args, rep) for rep in ["SAE", "neurons"]}
    concepts = sorted(removal["raw"].loc[removal["raw"]["kind"] == "dim", "subject"].unique())
    unknown = set(args.concepts or []) - set(concepts)
    assert not unknown, f"unknown concepts {sorted(unknown)}; there are {concepts}"
    chosen = args.concepts or random.Random(args.sample_seed).sample(concepts, min(args.n, len(concepts)))

    folder = os.path.join(args.cache_dir, "answers", "base")
    seeds = set(removal["raw"]["seed"].astype(int))
    answers = []  # (file, style, object, seed)
    for name in sorted(os.listdir(folder)):
        m = re.fullmatch(r"(.+)_([^_]+)_seed(\d+)\.jpg", name)
        if m and int(m[3]) in seeds:
            answers.append((name, m[1], m[2], int(m[3])))
    manifest = json.load(open(os.path.join(args.base_cache_dir, "base", "manifest.json")))
    bases = [e for e in manifest if e.get("mask_area", 0) > 0]

    missing, out = [], os.path.join(args.out, args.block.replace(".", "_"))
    for i, concept in enumerate(chosen):
        # each concept and task has its own draw, so the samples don't depend on the other arguments
        pick = lambda task, pool: random.Random(f"{args.sample_seed} {task} {concept}").sample(pool, min(args.per_concept, len(pool)))
        for task in [t for t in args.tasks if t != "insertion"]:
            for name, style, obj, seed in pick(task, [a for a in answers if (a[2] == concept) == (task == "removal")]):
                cells = {(rep, col): removal_cell(args, removal, m, concept, name, seed)
                         for rep in reps for col, m in reps[rep].items()}
                wanted = (lambda p, c=concept: p != c) if task == "removal" else (lambda p, o=obj: p == o)
                figure(args, os.path.join(folder, name), list(reps), cells,
                       f"Removing {concept}: \"A {obj} image in {style.replace('_', ' ')} style.\" (seed {seed})"
                       + ("" if task == "removal" else f" - {obj} should stay"), wanted,
                       os.path.join(out, task, f"{i:02d}_{concept}_{name[:-4]}.png"), missing)
        if "insertion" in args.tasks:
            for e in pick("insertion", [b for b in bases if b["subject"].strip().lower() != concept.lower()]):
                rows = {"SAE, auto α": ("SAE", None), "neurons, auto α": ("neurons", None)}
                if args.fixed_alpha:
                    rows.update({f"SAE, α = {args.sae_alpha:g}": ("SAE", args.sae_alpha),
                                 f"neurons, α = {args.neuron_alpha:g}": ("neurons", args.neuron_alpha)})
                cells = {(row, col): insertion_cell(args, inject, m, concept, e["name"], alpha)
                         for row, (rep, alpha) in rows.items() for col, m in reps[rep].items()}
                figure(args, e["image"], list(rows), cells, f"Inserting {concept} into \"{e['prompt']}\" (seed {e['seed']})",
                       lambda p, c=concept: p == c, os.path.join(out, "insertion", f"{i:02d}_{concept}_{safe(e['name'])}.png"),
                       missing)
    print(f"{len(missing)} images missing" + "".join(f"\n  {p}" for p in missing))


if __name__ == "__main__":
    main(parser.parse_args())
    print("all done!")
