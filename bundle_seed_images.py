# Bundles images of scripts/uc_seeds.sh's runs - Binary Search / OSP / adaptive (auto gamma, auto alpha) vs SAeUron (searched
# gamma) - for uc_seed_images.ipynb: the same prompt + seed under every method, at every block, with each image's
# sdxl-classifier prediction, picked to show where the methods differ (not only at random).
#   removal     target prompts "A {concept} image in {style} style." (any of the 5 eval seeds). Per block, each method's
#               edit is "removed" if the classifier no longer says the concept. Categories:
#                 search_only  SAeUron removed it, no cheap method did      (the UA gap)
#                 cheap_only   a cheap method removed it, SAeUron didn't
#                 all          every method removed it                     (compare image quality / FID)
#                 random
#   collateral  other objects' prompts edited with the concept's removal (--eval_scope all, IRA): "kept" if the
#               classifier still says the prompt's own object. --collateral_pool random candidates per block:
#                 search_breaks  SAeUron lost the other object, every cheap method kept it   (the IRA / FID gap)
#                 cheap_breaks   a cheap method lost it, SAeUron kept it
#   insertion   base copies (all 5 seed_reps, own-subject bases skipped) with the concept inserted, at alpha = -gamma
#               and auto alpha; "inserted" if the classifier says the concept. Categories on alpha = -gamma:
#               search_only, cheap_only, all, random
# The edits are found from {--outputs}'s tables (gamma / alpha per object x block x method), the paths as edit_grids.py:
#   removal    {out_dir}/answers/{method}/{kind}_{k_metric}/{concept}/{block}/[g{gamma}/]{style}_{object}_seed{seed}.jpg
#   insertion  {out_dir}/{--inject_root}/{method}/{kind}_{k_metric}/{concept}/{block}/s{alpha}/{base}.jpg
# Writes {out}/... (repo-relative paths kept), {out}/index.json (one entry per shown sample, every image's prediction)
# and {out}_bundle.tar.gz. Run on the cluster from the repo root:
#   python bundle_seed_images.py
#   python bundle_seed_images.py --n 5 --blocks down_blocks.2.attentions.1 --sample_seed 1
# then download images_seeds_bundle.tar.gz, untar it in the repo root and open uc_seed_images.ipynb.
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import tarfile

import numpy as np
import pandas as pd

BLOCKS = ["down_blocks.2.attentions.1", "mid_block.attentions.0", "up_blocks.0.attentions.0",
          "up_blocks.0.attentions.1"]

parser = argparse.ArgumentParser()
parser.add_argument("--blocks", nargs="*", default=BLOCKS)
parser.add_argument("--n", type=int, default=3, help="samples per category x block")
parser.add_argument("--sample_seed", type=int, default=0)
parser.add_argument("--collateral_pool", type=int, default=600,
                    help="random non-target candidates per block checked for the collateral categories")
parser.add_argument("--target", type=float, default=0.95, help="scripts/uc_seeds.sh's TARGET (auto alpha)")
parser.add_argument("--run", type=str, default="evaluation/uc_auto")
parser.add_argument("--outputs", type=str, default="evaluation/outputs_sdxlcls_ucbase_seeds5")
parser.add_argument("--cache_dir", type=str, default="evaluation/uc/cache")
parser.add_argument("--base_cache_dir", type=str, default="evaluation/uc/cache_ucbase")
parser.add_argument("--inject_root", type=str, default="inject_uc")
parser.add_argument("--cls_dir", type=str, default="UnlearnCanvas/ckpts/cls_model_sdxl")
parser.add_argument("--out", type=str, default="images_seeds")
args = parser.parse_args()

AUTOK = {"Binary Search": "saeuron_masked", "OSP": "osp", "adaptive": "adaptive"}  # name -> --rules (= the rows' kind)
CHEAP, SEARCHED = list(AUTOK), "SAeUron"
METHODS = [*CHEAP, SEARCHED]
AUTO = f"_sauto{args.target:g}"
# the sdxl classifiers' score cache next to each image, as evaluate_unlearncanvas.uc_kind
MODEL_ID = f"{args.cls_dir}/style_sdxl.pth|{args.cls_dir}/class_sdxl.pth"
UC_KIND = "uc_" + hashlib.sha1(MODEL_ID.encode()).hexdigest()[:8]
spec = importlib.util.spec_from_file_location("uc_const", "UnlearnCanvas/machine_unlearning/evaluation/constants/const.py")
const = importlib.util.module_from_spec(spec)
spec.loader.exec_module(const)
CLASSES = list(const.class_available)
rng = random.Random(args.sample_seed)


def autok_dir(rule):
    return f"{args.run}/{rule}_all_autok_accuracy_autog"


def saeuron_dir(block):
    return f"{args.run}/saeuron_all_searched_toptau_{block.replace('.', '_')}"


def is_(d, kind, metric=None, suffix=None):
    def f(t):
        ok = (t["out_dir"] == d) & (t["kind"] == kind)
        if metric is not None:
            ok &= t["k_metric"] == metric
        if suffix is not None:
            ok &= t["k_metric"].astype(str).str.endswith(suffix)
        return ok
    return f


def removal_settings(block):
    s = {name: is_(autok_dir(rule), rule, "accuracy") for name, rule in AUTOK.items()}
    s[SEARCHED] = is_(saeuron_dir(block), "saeuron")
    return s


def insertion_settings(block):
    s = {}
    for name, rule in AUTOK.items():
        s[(name, "α = −γ")] = is_(autok_dir(rule), rule, "accuracy_snegg")
        s[(name, "auto α")] = is_(autok_dir(rule), rule, f"accuracy{AUTO}")
    s[(SEARCHED, "α = −γ")] = is_(saeuron_dir(block), "saeuron", suffix="_snegg")
    s[(SEARCHED, "auto α")] = is_(saeuron_dir(block), "saeuron", suffix=AUTO)
    return s


def setting_rows(table, settings, block):
    """key -> {concept: its row at this block} (gamma / alpha don't depend on the seed: one row per concept)."""
    t = table[(table["block"] == block) & (table["kind"] != "base")]
    out = {}
    for key, f in settings.items():
        rows = t[f(t)].drop_duplicates("subject")
        out[key] = {r["subject"]: r for _, r in rows.iterrows()}
        if not out[key]:
            print(f"! {block}: no rows for {key}")
    return out


def find(folder, name, value):
    """{folder}/{name} or {folder}/{x}{number}/{name}; several: the number closest to value (as edit_grids.py)."""
    found = glob.glob(os.path.join(glob.escape(folder), name)) + glob.glob(os.path.join(glob.escape(folder), "*", name))
    if len(found) <= 1 or value is None or pd.isna(value):
        return found[0] if found else None

    def number(p):
        m = re.fullmatch(r"[a-z]+(-?[\d.e+-]+)", os.path.basename(os.path.dirname(p)))
        return float(m.group(1)) if m else np.inf
    return min(found, key=lambda p: abs(number(p) - float(value)))


def edit_folder(r, root, block):
    return os.path.join(r["out_dir"], root, r["method"], f"{r['kind']}_{r['k_metric']}",
                        r["subject"].strip().replace(" ", "_").replace("/", "_"), block.replace(".", "_"))


def predict(path, concept):
    """The sdxl classifier's object prediction for an image and its probability of concept (None if not scored)."""
    p = f"{path}.{UC_KIND}.image.json"
    if not path or not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {"pred": d["class_pred"], "p_concept": float(d["class_probs"][CLASSES.index(concept)])}


def edit(r, root, block, name, value_col, concept, ok):
    """One method's image of a sample: path, strength, prediction and ok(prediction)."""
    if r is None:
        return None
    path = find(edit_folder(r, root, block), name, r[value_col])
    pred = predict(path, concept)
    return {"path": path, "value": None if pd.isna(r[value_col]) else float(r[value_col]),
            "pred": pred and pred["pred"], "p_concept": pred and pred["p_concept"],
            "ok": None if pred is None else bool(ok(pred["pred"]))}


def sample(cands, cats, entry):
    """n of each category (each candidate once per block, categories in order), as index entries."""
    out, used = [], set()
    for cat, test in cats:
        pool = [c for c in cands if c["key"] not in used and test(c)]
        for c in rng.sample(pool, min(args.n, len(pool))):
            used.add(c["key"])
            out.append(entry(c, cat))
    return out, {cat: sum(test(c) for c in cands) for cat, test in cats}


def outcome_cats(get):
    """search_only / cheap_only / all / random on get(candidate) -> {method: ok}."""
    def known(c):
        return all(get(c).get(m) is not None for m in METHODS)
    return [("search_only", lambda c: known(c) and get(c)[SEARCHED] and not any(get(c)[m] for m in CHEAP)),
            ("cheap_only", lambda c: known(c) and not get(c)[SEARCHED] and any(get(c)[m] for m in CHEAP)),
            ("all", lambda c: known(c) and all(get(c)[m] for m in METHODS)),
            ("random", lambda c: True)]


removal_table = pd.read_csv(os.path.join(args.outputs, "uc_results.csv"))
inject_table = pd.read_csv(os.path.join(args.outputs, "uc_inject_results.csv"))
answer_dir = os.path.join(args.cache_dir, "answers", "base")
answers = []  # (object, style, seed, file)
for p in sorted(glob.glob(os.path.join(answer_dir, "*_seed*.jpg"))):
    m = re.fullmatch(r"(.+)_([^_]+)_seed(\d+)\.jpg", os.path.basename(p))
    if m and m.group(2) in CLASSES:
        answers.append((m.group(2), m.group(1), int(m.group(3)), os.path.basename(p)))
seeds = sorted(set(removal_table["seed"].dropna().astype(int))) if "seed" in removal_table else []
answers = [a for a in answers if a[2] in seeds]
manifest = json.load(open(os.path.join(args.base_cache_dir, "base", "manifest.json")))
bases = [e for e in manifest if e.get("mask_area", 0) > 0]
print(f"{len(answers)} answer prompts (seeds {seeds}), {len(bases)} usable base copies, classifier cache {UC_KIND}")

index, counts = [], {}
for block in args.blocks:
    # ---- removal: target prompts
    rem = setting_rows(removal_table, removal_settings(block), block)
    concepts = sorted(set().union(*[set(v) for v in rem.values()]))
    cands = []
    for obj, style, seed, name in answers:
        if obj not in concepts:
            continue
        e = {m: edit(rem[m].get(obj), "answers", block, name, "gamma", obj, lambda p, c=obj: p != c) for m in METHODS}
        cands.append({"key": name, "concept": obj, "object": obj, "style": style, "seed": seed, "name": name, "edits": e})
    print(f"{block} removal: {len(cands)} target prompts")

    def removal_entry(c, cat, task="removal"):
        return {"task": task, "block": block, "category": cat, "concept": c["concept"], "object": c["object"],
                "style": c["style"], "seed": c["seed"],
                "prompt": f"A {c['object']} image in {c['style'].replace('_', ' ')} style.",
                "unedited": os.path.join(answer_dir, c["name"]),
                "edits": {m: {"": e} for m, e in c["edits"].items() if e}}

    ok = lambda c: {m: (e or {}).get("ok") for m, e in c["edits"].items()}
    picked, counts[(block, "removal")] = sample(cands, outcome_cats(ok), removal_entry)
    index += picked

    # ---- collateral: other objects' prompts under the concept's removal
    pool = [(concept, a) for concept in concepts for a in answers if a[0] != concept]
    cands = []
    for concept, (obj, style, seed, name) in rng.sample(pool, min(args.collateral_pool, len(pool))):
        e = {m: edit(rem[m].get(concept), "answers", block, name, "gamma", concept, lambda p, o=obj: p == o)
             for m in METHODS}
        cands.append({"key": (concept, name), "concept": concept, "object": obj, "style": style, "seed": seed,
                      "name": name, "edits": e})
    known = lambda c: all(c["edits"][m] and c["edits"][m]["ok"] is not None for m in METHODS)
    cats = [("search_breaks", lambda c: known(c) and not c["edits"][SEARCHED]["ok"] and all(c["edits"][m]["ok"] for m in CHEAP)),
            ("cheap_breaks", lambda c: known(c) and c["edits"][SEARCHED]["ok"] and not all(c["edits"][m]["ok"] for m in CHEAP))]
    picked, counts[(block, "collateral")] = sample(cands, cats, lambda c, cat: removal_entry(c, cat, "collateral"))
    index += picked
    print(f"{block} collateral: {len(cands)} candidates")

    # ---- insertion: base copies
    ins = setting_rows(inject_table, insertion_settings(block), block)
    concepts = sorted(set().union(*[set(v) for v in ins.values()]))
    cands = []
    for concept in concepts:
        for b in bases:
            if b["subject"].strip().lower() == concept.strip().lower():
                continue
            e = {key: edit(ins[key].get(concept), args.inject_root, block, f"{b['name']}.jpg", "strength", concept,
                           lambda p, c=concept: p == c) for key in ins}
            cands.append({"key": (concept, b["name"]), "concept": concept, "base": b, "edits": e})
    print(f"{block} insertion: {len(cands)} (concept, base) pairs")

    def insertion_entry(c, cat):
        b = c["base"]
        edits = {}
        for (m, setting), e in c["edits"].items():
            if e:
                edits.setdefault(m, {})[setting] = e
        return {"task": "insertion", "block": block, "category": cat, "concept": c["concept"],
                "base": b["name"], "base_subject": b["subject"], "seed": b["seed"], "seed_rep": b.get("seed_rep", 0),
                "prompt": b["prompt"], "unedited": b["image"], "edits": edits}

    ok = lambda c: {m: (c["edits"][(m, "α = −γ")] or {}).get("ok") for m in METHODS}
    picked, counts[(block, "insertion")] = sample(cands, outcome_cats(ok), insertion_entry)
    index += picked

# ---- copy
copied = []


def copy(path):
    if path and os.path.exists(path):
        dest = os.path.join(args.out, path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(path, dest)
        copied.append(dest)
    elif path:
        print(f"! missing {path}")


for entry in index:
    copy(entry["unedited"])
    for settings in entry["edits"].values():
        for e in settings.values():
            copy(e["path"])
os.makedirs(args.out, exist_ok=True)
info = {"blocks": args.blocks, "methods": METHODS, "cheap": CHEAP, "searched": SEARCHED, "seeds": seeds,
        "n": args.n, "sample_seed": args.sample_seed, "collateral_pool": args.collateral_pool, "uc_kind": UC_KIND,
        # how many candidates fell in each category (insertion / removal: all of them; collateral: of the pool)
        "counts": [{"block": b, "task": t, **c} for (b, t), c in counts.items()],
        "samples": index}
info_path = os.path.join(args.out, "index.json")
json.dump(info, open(info_path, "w"), indent=1, default=str)
copied.append(info_path)
with tarfile.open(f"{args.out}_bundle.tar.gz", "w:gz") as tar:
    for dest in sorted(set(copied)):
        tar.add(dest)
print(pd.DataFrame(info["counts"]).set_index(["block", "task"]).fillna("").to_string())
print(f"{len(index)} samples, {len(set(copied))} files -> {args.out}/ and {args.out}_bundle.tar.gz")
