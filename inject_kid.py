# Insertion KID and pooled FID from the Inception features evaluate_unlearncanvas.py already cached ({image}.fid.npy):
# no images are generated and no GPU is needed. The tables' own insertion FID is per object and seed, ~18 images
# against their ~18 bases, which inflates it once the images really change.
# One setting = out_dir x block x kind x k_metric (x strength for the fixed alphas; auto alpha / alpha = -gamma have one
# strength per object). Its edits are pooled over the objects: the inserted objects are the bases' own 20 objects, so
# a perfect insertion would leave the pooled distribution close to the bases'.
#   kid    per seed_rep (then mean +- std in the notebook): squared MMD with KID's kernel (x.y / d + 1)^3 (Binkowski et
#          al. 2018), x 1000. Every edit comes from one of only ~20 bases per seed, so the usual estimator's independent
#          samples don't hold: each of its three terms only averages pairs of images from DIFFERENT bases, which keeps
#          it free of the small-sample bias. Can be slightly negative. Objects count equally.
#   fid    one number per setting, all seeds pooled (seed_rep "all"): ~1800 edits, but only ~100 different bases, so
#          still inflated - compare settings, not published values
# The images are found from the rows of {outputs_dir}/uc_inject_results.csv, as edit_grids.py:
#   {out_dir}/{--inject_root}/{method}/{kind}_{k_metric}/{object}/{block}/s{strength}/{base}.jpg
# (the per-image inject_results files don't keep every block). Writes {outputs_dir}/uc_inject_kid.csv; n_expected is the
# table's image count - a setting whose n_images differs is listed, and its numbers shouldn't be used.
# --per_concept: instead, the KID of every inserted concept on its own -> {outputs_dir}/uc_inject_kid_per_concept.csv
# (auto alpha and alpha = -gamma only): its ~19 edits of a seed against the same ~19 bases. All of them hold ONE concept
# while the bases hold 19 others, so here a perfect insertion moves away from the bases too: it measures how far the
# images moved, not only how broken they are.
# Run on the cluster from the repo root:
#   sbatch -J inject_kid runpycpu_chip.sh inject_kid.py
#   sbatch -J inject_kid runpycpu_chip.sh inject_kid.py --per_concept
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BASE = "evaluation/outputs_sdxlcls_ucbase_seeds5"
parser = argparse.ArgumentParser()
parser.add_argument("--outputs_dirs", nargs="*", default=[BASE, f"{BASE}_saeuron_tau", f"{BASE}_alpha", f"{BASE}_raw"])
parser.add_argument("--base_cache_dir", type=str, default="evaluation/uc/cache_ucbase")
parser.add_argument("--inject_root", type=str, default="inject_uc")
parser.add_argument("--per_concept", action="store_true", help="one KID per inserted concept (see above)")
parser.add_argument("--threads", type=int, default=16, help="--per_concept: feature files read at once")

SETTING = ["out_dir", "method", "block", "kind", "k_metric", "alpha"]


def safe(s: str) -> str:
    return s.strip().replace(" ", "_").replace("/", "_")  # evaluate_sae_features.safe


def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a @ b.T / a.shape[1] + 1.0) ** 3


def kid(x: np.ndarray, x_base: np.ndarray, x_weight: np.ndarray, y: np.ndarray) -> float:
    '''
    Squared MMD between the edits x and the bases y (one row per base; x_base: each edit's row in y), over pairs of
    different bases only: k(x, x') and k(x, y) of one base are dependent, and y holds each base once.
    '''
    other = x_base[:, None] != x_base[None, :]
    w_xx = np.outer(x_weight, x_weight) * other
    w_xy = x_weight[:, None] * (x_base[:, None] != np.arange(len(y))[None, :])
    w_yy = 1.0 - np.eye(len(y))
    return float((kernel(x, x) * w_xx).sum() / w_xx.sum() + (kernel(y, y) * w_yy).sum() / w_yy.sum()
                 - 2 * (kernel(x, y) * w_xy).sum() / w_xy.sum())


def fid(a: np.ndarray, b: np.ndarray) -> float:
    '''pytorch-fid's distance without its 2048 x 2048 matrix root: tr sqrt(S_a S_b) = the sum of the singular values
    of A B^T, A and B the centred features / sqrt(n - 1).'''
    ma, mb = a.mean(0), b.mean(0)
    A, B = (a - ma) / np.sqrt(len(a) - 1), (b - mb) / np.sqrt(len(b) - 1)
    return float(((ma - mb) ** 2).sum() + (A ** 2).sum() + (B ** 2).sum()
                 - 2 * np.linalg.svd(A @ B.T, compute_uv=False).sum())


def load_feature(image: str):
    path = f"{image}.fid.npy"
    return np.load(path).astype(np.float64).reshape(-1) if os.path.exists(path) else None


def load_setting(args, rows: pd.DataFrame, bases: dict) -> pd.DataFrame:
    '''One row per edit of the setting: object, base, seed_rep, feature.'''
    out = []
    for r in rows.drop_duplicates(["subject", "strength"]).itertuples():
        folder = os.path.join(r.out_dir, args.inject_root, r.method, f"{r.kind}_{r.k_metric}", safe(r.subject),
                              safe(r.block.replace(".", "_")), f"s{r.strength:g}")
        reps = set(rows.loc[(rows["subject"] == r.subject) & (rows["strength"] == r.strength), "seed_rep"])
        for name, base in bases.items():
            if base["seed_rep"] in reps:
                feature = load_feature(os.path.join(folder, f"{name}.jpg"))
                if feature is not None:
                    out.append({"subject": r.subject, "base": name, "seed_rep": base["seed_rep"], "feature": feature})
    return pd.DataFrame(out, columns=["subject", "base", "seed_rep", "feature"])


def score_setting(args, rows: pd.DataFrame, bases: dict) -> list:
    edits = load_setting(args, rows, bases)
    out = []
    for rep, t in edits.groupby("seed_rep"):
        names = sorted(set(t["base"]))
        x, y = np.stack(list(t["feature"])), np.stack([bases[n]["feature"] for n in names])
        weight = 1.0 / t.groupby("subject")["base"].transform("size").to_numpy()
        out.append({"seed_rep": rep, "kid": 1000 * kid(x, t["base"].map(names.index).to_numpy(), weight, y),
                    "n_images": len(t), "n_bases": len(names), "n_objects": t["subject"].nunique(),
                    "n_expected": int(rows.loc[rows["seed_rep"] == rep, "n_images"].sum())})
    if len(edits):
        x, y = np.stack(list(edits["feature"])), np.stack([bases[n]["feature"] for n in edits["base"]])
        out.append({"seed_rep": "all", "fid": fid(x, y), "n_images": len(edits), "n_bases": edits["base"].nunique(),
                    "n_objects": edits["subject"].nunique(), "n_expected": int(rows["n_images"].sum())})
    return out


def score_concepts(args, pool, rows: pd.DataFrame, bases: dict) -> list:
    '''One row per concept x seed_rep of a setting; rows: one per concept x seed_rep.'''
    out = []
    for r in rows.itertuples():
        folder = os.path.join(r.out_dir, args.inject_root, r.method, f"{r.kind}_{r.k_metric}", safe(r.subject),
                              safe(r.block.replace(".", "_")), f"s{r.strength:g}")
        names = [n for n, b in bases.items() if b["seed_rep"] == r.seed_rep]
        found = list(pool.map(load_feature, [os.path.join(folder, f"{n}.jpg") for n in names]))
        names, found = [n for n, f in zip(names, found) if f is not None], [f for f in found if f is not None]
        value = np.nan
        if len(found) >= 2:
            x, y = np.stack(found), np.stack([bases[n]["feature"] for n in names])
            value = 1000 * kid(x, np.arange(len(x)), np.ones(len(x)), y)
        out.append({"subject": r.subject, "seed_rep": r.seed_rep, "strength": r.strength, "kid": value,
                    "n_images": len(found), "n_expected": int(r.n_images)})
    return out


def main_per_concept(args, bases: dict):
    with ThreadPoolExecutor(args.threads) as pool:
        for outputs_dir in args.outputs_dirs:
            path = os.path.join(outputs_dir, "uc_inject_results.csv")
            if not os.path.exists(path):
                print(f"!! {path} missing - skipped")
                continue
            table = pd.read_csv(path)
            table = table[table["k_metric"].str.contains("_snegg|_sauto")]
            keys = SETTING[:-1]
            assert not table.duplicated([*keys, "subject", "seed_rep"]).any(), f"{path}: several strengths per concept"
            out = []
            for key, rows in table.groupby(keys):
                out += [{**dict(zip(keys, key)), **s} for s in score_concepts(args, pool, rows, bases)]
                print(f"  {outputs_dir}: {len(out)}/{len(table)} rows", flush=True)
            dst = os.path.join(outputs_dir, "uc_inject_kid_per_concept.csv")
            pd.DataFrame(out).to_csv(dst, index=False)
            print(f"wrote {len(out)} rows to {dst} ({sum(s['n_images'] != s['n_expected'] for s in out)} with missing images)")


def main(args):
    manifest = json.load(open(os.path.join(args.base_cache_dir, "base", "manifest.json")))
    bases = {}
    for e in manifest:
        feature = load_feature(e["image"])
        if feature is not None:  # no feature: SAM3 found no subject in it, so it has no edits
            bases[e["name"]] = {"seed_rep": e.get("seed_rep", 0), "feature": feature}
    print(f"{len(bases)} of {len(manifest)} base images with features")

    if args.per_concept:
        # _alpha's auto alpha / alpha = -gamma rows are the seeds5 ones
        args.outputs_dirs = [d for d in args.outputs_dirs if d != f"{BASE}_alpha"]
        return main_per_concept(args, bases)

    done = {}  # the tables share settings (auto alpha is in both the seeds5 and the _alpha ones)
    for outputs_dir in args.outputs_dirs:
        path = os.path.join(outputs_dir, "uc_inject_results.csv")
        if not os.path.exists(path):
            print(f"!! {path} missing - skipped")
            continue
        table = pd.read_csv(path)
        searched = table["k_metric"].str.contains("_snegg|_sauto|_sgrid")
        table["alpha"] = table["strength"].where(~searched).map(lambda a: "per object" if pd.isna(a) else f"{a:g}")
        out, bad = [], 0
        groups = list(table.groupby(SETTING))
        for i, (key, rows) in enumerate(groups):
            if key not in done:
                done[key] = score_setting(args, rows, bases)
                if i % 20 == 0:
                    print(f"  {outputs_dir}: {i}/{len(groups)} settings", flush=True)
            wrong = [s for s in done[key] if s["n_images"] != s["n_expected"]]
            if wrong or not done[key]:
                bad += 1
                print(f"  ! {key}: " + (", ".join(f"seed_rep {s['seed_rep']}: {s['n_images']} of {s['n_expected']}"
                                                  for s in wrong) or "no") + " images with features")
            out += [{**dict(zip(SETTING, key)), **s} for s in done[key]]
        dst = os.path.join(outputs_dir, "uc_inject_kid.csv")
        pd.DataFrame(out).to_csv(dst, index=False)
        print(f"wrote {len(out)} rows to {dst}" + (f" ({bad} settings with missing images)" if bad else ""))


if __name__ == "__main__":
    main(parser.parse_args())
    print("all done!")
