# Removal KID from the Inception features evaluate_unlearncanvas.py already cached ({image}.fid.npy), next to the removal
# tables' FID: no images are generated and no GPU is needed. The insertion one is inject_kid.py.
# One number per edit (out_dir x block x rule x concept) and answer seed, edited images against the unedited ones of the
# same prompts, x 1000:
#   kid         all 1000 prompts, as the tables' fid
#   kid_retain  the 950 prompts without the concept, as fid_retain: the damage to images that shouldn't change
# Squared MMD with KID's kernel (inject_kid.py), without the pairs of an edited image and its own unedited one: they are
# dependent, so an edit that changes nothing would score below 0. Can be slightly negative.
# Every edit's fid_retain is recomputed from the same features and compared with the table's: a later run that
# regenerated a folder would leave features that aren't the table's. The edits that differ are listed (and stale = 1).
# The edits are those of {outputs_dir}/uc_results.csv; the images are evaluate_unlearncanvas.py's (edit_dir):
#   {out_dir}/answers/{method}/{kind}_{k_metric}/{object}/{block}/{style}_{object}_seed{seed}.jpg
# Runs with several gammas (the _fixedg ones) have another folder level: not supported, so skipped.
# Writes {outputs_dir}/uc_remove_kid_{block}.csv after every out_dir; a rerun (or a requeued job) only computes the
# edits it doesn't have, --overwrite all of them. One job per block, on the cluster from the repo root:
#   for b in down_blocks.2.attentions.1 mid_block.attentions.0 up_blocks.0.attentions.0 up_blocks.0.attentions.1; do
#     sbatch -J remove_kid runpycpu_chip.sh remove_kid.py --blocks $b; done
import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from inject_kid import BASE, fid, kernel, load_feature, safe

parser = argparse.ArgumentParser()
# _alpha's removal edits are the seeds5 ones
parser.add_argument("--outputs_dirs", nargs="*", default=[BASE, f"{BASE}_saeuron_tau", f"{BASE}_raw"])
parser.add_argument("--blocks", nargs="*", default=["down_blocks.2.attentions.1"])
parser.add_argument("--cache_dir", type=str, default="evaluation/uc/cache")
parser.add_argument("--threads", type=int, default=16, help="feature files read at once")
parser.add_argument("--fid_tolerance", type=float, default=0.1, help="recomputed vs table fid_retain")
parser.add_argument("--overwrite", action="store_true")

EDIT = ["out_dir", "method", "block", "kind", "k_metric", "subject", "seed"]


def mean_off_diagonal(k: np.ndarray) -> float:
    return float((k.sum() - np.trace(k)) / (len(k) * (len(k) - 1)))


def paired_kid(k_xx, k_yy, k_xy) -> float:
    '''Squared MMD; row i of x and y is the same prompt and seed, and such pairs are left out of every term.'''
    return 1000 * (mean_off_diagonal(k_xx) + mean_off_diagonal(k_yy) - 2 * mean_off_diagonal(k_xy))


def load_features(pool, images: list) -> list:
    return list(pool.map(load_feature, images))


def load_answers(args, pool, seeds) -> dict:
    '''{seed: names, objects, features, kernel} of the unedited answer images.'''
    folder = os.path.join(args.cache_dir, "answers", "base")
    names = {seed: [] for seed in seeds}
    for name in sorted(os.listdir(folder)):
        m = re.fullmatch(r"(.+)_([^_]+)_seed(\d+)\.jpg", name)
        if m and int(m[3]) in names:
            names[int(m[3])].append((name, m[2]))
    answers = {}
    for seed, found in names.items():
        features = load_features(pool, [os.path.join(folder, n) for n, _ in found])
        missing = sum(f is None for f in features)
        print(f"seed {seed}: {len(found)} unedited images, {missing} without features", flush=True)
        assert found and not missing, f"{folder}: seed {seed} is incomplete"
        y = np.stack(features)
        answers[seed] = {"names": [n for n, _ in found], "objects": np.array([o for _, o in found]), "features": y,
                         "kernel": kernel(y, y)}
    return answers


def score_edit(args, pool, r, answers: dict) -> dict:
    a = answers[r.seed]
    folder = os.path.join(r.out_dir, "answers", r.method, f"{r.kind}_{r.k_metric}", safe(r.subject),
                          safe(r.block.replace(".", "_")))
    features = load_features(pool, [os.path.join(folder, n) for n in a["names"]])
    n = sum(f is not None for f in features)
    out = {**{c: getattr(r, c) for c in EDIT}, "n_images": n, "n_expected": int(r.n_images)}
    if n != len(features) or n != r.n_images:
        print(f"  ! {folder} seed {r.seed}: {n} of {int(r.n_images)} images with features", flush=True)
        return out
    x, y = np.stack(features), a["features"]
    k_xx, k_xy = kernel(x, x), kernel(x, y)
    keep = np.flatnonzero(a["objects"] != r.subject)
    assert 0 < len(keep) < len(x), f"{r.subject}: no such object in the answer set"
    sub = np.ix_(keep, keep)
    recomputed = fid(x[keep], y[keep])
    stale = not abs(recomputed - r.fid_retain) <= args.fid_tolerance
    if stale:
        print(f"  ! {folder} seed {r.seed}: fid_retain {recomputed:.2f}, the table has {r.fid_retain:.2f}", flush=True)
    return {**out, "kid": paired_kid(k_xx, a["kernel"], k_xy),
            "kid_retain": paired_kid(k_xx[sub], a["kernel"][sub], k_xy[sub]),
            "fid_retain": recomputed, "fid_retain_table": r.fid_retain, "stale": int(stale)}


def main(args):
    answers = {}
    with ThreadPoolExecutor(args.threads) as pool:
        for outputs_dir in args.outputs_dirs:
            path = os.path.join(outputs_dir, "uc_results.csv")
            if not os.path.exists(path):
                print(f"!! {path} missing - skipped")
                continue
            table = pd.read_csv(path)
            table = table[(table["kind"] != "base") & (table["concept_type"] == "object")]
            for block in args.blocks:
                edits = table[table["block"] == block]
                swept = edits.duplicated(EDIT, keep=False)
                if swept.any():
                    print(f"  ! {outputs_dir}: {swept.sum()} rows at several gammas skipped")
                    edits = edits[~swept]
                dst = os.path.join(outputs_dir, f"uc_remove_kid_{block.replace('.', '_')}.csv")
                out = []
                if os.path.exists(dst) and not args.overwrite:
                    old = pd.read_csv(dst)
                    out = old[old["kid"].notna()].to_dict("records") if "kid" in old else []
                done = {tuple(r[c] for c in EDIT) for r in out}
                print(f"{outputs_dir} {block}: {len(edits)} edits, {len(done)} done", flush=True)
                for out_dir, rows in edits.groupby("out_dir"):
                    todo = [r for r in rows.itertuples() if tuple(getattr(r, c) for c in EDIT) not in done]
                    for r in todo:
                        if r.seed not in answers:
                            answers.update(load_answers(args, pool, [r.seed]))
                        out.append(score_edit(args, pool, r, answers))
                    if todo:
                        pd.DataFrame(out).to_csv(dst + ".tmp", index=False)
                        os.replace(dst + ".tmp", dst)
                    print(f"  {out_dir}: {len(todo)} edits scored", flush=True)
                if out:
                    t = pd.DataFrame(out).reindex(columns=EDIT + ["kid", "stale"])
                    print(f"{dst}: {len(t)} rows, {int(t['kid'].isna().sum())} with missing images, "
                          f"{int(t['stale'].sum())} whose features aren't the table's", flush=True)


if __name__ == "__main__":
    main(parser.parse_args())
    print("all done!")
