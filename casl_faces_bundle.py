# Everything casl_faces.ipynb reads from evaluation/casl_faces, as one file, so only that file needs syncing (no
# .npz, grids or cache): every run's results.csv rows, config.json, training loss log (train/{attr}.json) and the
# snapshots' latent rankings (train/{attr}_s{step}.npz's latents and column norms, not W), and best_configs.txt.
# -> --out (gzipped JSON). collect / load are what the notebook calls.
# Run: sbatch runpycpu_chip.sh casl_faces_bundle.py   (then copy evaluation/casl_faces/casl_faces_data.json.gz)
import argparse
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default="evaluation/casl_faces")
parser.add_argument("--out", type=str, default=None, help="default {root}/casl_faces_data.json.gz")


def collect(root: str) -> dict:
    '''{"results": rows, "configs": {run: config}, "train": {run: {attr: log}}, "latents": rows, "picks": [[run,
    step]]} from casl_faces.py's out_dirs under root.'''
    paths = sorted(glob.glob(os.path.join(root, "*", "results.csv")))
    assert paths, f"no results.csv under {root}"
    results = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    data = {"results": json.loads(results.to_json(orient="records")), "configs": {}, "train": {}, "latents": [],
            "picks": []}
    for p in sorted(glob.glob(os.path.join(root, "*", "config.json"))):
        with open(p) as f:
            data["configs"][os.path.basename(os.path.dirname(p))] = json.load(f)
    for p in sorted(glob.glob(os.path.join(root, "*", "train", "*.json"))):
        run, attr = p.split(os.sep)[-3], os.path.basename(p)[:-5]
        with open(p) as f:
            d = json.load(f)
        log = np.asarray(d["log"], dtype=np.float64).reshape(-1, 3)
        data["train"].setdefault(run, {})[attr] = {"clip": log[:, 0].tolist(), "recon": log[:, 1].tolist(),
                                                   "t": log[:, 2].astype(int).tolist(),
                                                   "skipped": d.get("skipped", 0)}
    for p in sorted(glob.glob(os.path.join(root, "*", "train", "*_s*.npz"))):
        run = p.split(os.sep)[-3]
        attr, step = os.path.basename(p)[:-4].rsplit("_s", 1)
        with np.load(p) as d:
            data["latents"].append({"run": run, "attribute": attr, "step": int(step),
                                    "latents": d["latents"].tolist(), "scores": d["scores"].tolist()})
    picks = os.path.join(root, "best_configs.txt")
    if os.path.exists(picks):
        with open(picks) as f:
            data["picks"] = [[l.split()[0], int(l.split()[1])] for l in f if l.strip()]
    return data


def load(path: str) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def main(args):
    data = collect(args.root)
    out = args.out or os.path.join(args.root, "casl_faces_data.json.gz")
    with gzip.open(out, "wt") as f:
        json.dump(data, f)
    print(f"{len(data['results'])} result rows, {len(data['configs'])} configs, "
          f"{sum(len(v) for v in data['train'].values())} training logs, {len(data['latents'])} snapshots, "
          f"{len(data['picks'])} picks -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(parser.parse_args())
