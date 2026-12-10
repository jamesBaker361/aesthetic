'''
Trims slurm logs in place, small enough to sync: per file
  - tqdm / progress bars: each line keeps only its last carriage-return refresh, and a run of progress lines of the same
    bar keeps only the last (ANSI cursor codes dropped)
  - a line repeated more than --max_repeat times is kept once, at its first place, tagged [x N]
  - known noise is dropped outright (NOISE): Python warnings and the source line printed under them, wandb's banner,
    nvidia-smi's table, model / pipeline loading bars, the diffusers float32-cast warning, the environment dump and
    the one-line-per-argument listing (the Namespace(...) line keeps every argument); runs of blank lines -> one.
    Tracebacks, errors and everything the scripts print themselves are kept. --keep_noise turns this off
  - very frequent line templates (same line with the numbers ignored, e.g. a training loss every 20 steps) seen more
    than --thin_over times keep every --thin-th one and the last. --thin 1 turns this off
Rewrites the logs themselves, skipping any modified in the last --skip_recent minutes (a running job's log); with
--out DIR it writes trimmed copies to DIR/{the log's path} instead and leaves the logs alone.
Run on the cluster from the repo root (it's light, but through the wrapper):
  sbatch runpycpu_chip.sh trim_logs.py                        (every log in slurm_chip)
  sbatch runpycpu_chip.sh trim_logs.py slurm_chip/seeds_autok  (only these)
then sync slurm_chip as usual: get -r slurm_chip
'''
import argparse
import os
import re
import time
from collections import Counter

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# tqdm ("desc:  45%|####   | 9/20 [00:01<00:02, 4.2it/s]") and this repo's "name 25440/41167" counters
PROGRESS = re.compile(r"\d+%\|.*\||\d+/\d+ \[[\d:?]+<|^\s*\S+ \d+/\d+\s*$")
DIGITS = re.compile(r"\d+(\.\d+)?")
NOISE = re.compile("|".join([
    r"^\S+\.py:\d+: \w*Warning: ",          # Python warnings (the indented source line under one goes too)
    r"^wandb:",
    r"^[|+][-=+| ]",                           # nvidia-smi's table
    r"^\|.*\|\s*$",
    r"^(Running on|Allocated GPUs|version$|nvcc: |Copyright|Built on|Cuda compilation|Build cuda)",
    r"^(gcc|Copyright \(C\)|This is free software|warranty; not even)",
    r"^(Loading pipeline components|Loading weights|Loading checkpoint shards|Fetching \d+ files)",
    r"There are modules in \w+ that should be kept in float",
    # print_details' environment dump, and print_args' one line per argument (the Namespace(...) line keeps them all)
    r"^(SLURM|SBATCH)\w* ", r" doesnt exist$", r"^torch\.cuda\.", r"^GPU (Name|Memory)", r"^(Torch|CUDA version|CUDA available): ",
    r"^Conv2d works on ", r"^\w+ +(: [^=]+)?= args\.\w+$",
]))

parser = argparse.ArgumentParser()
parser.add_argument("paths", nargs="*", default=["slurm_chip"],
                    help="log files or folders (their *.out / *.err, recursively); default: all of slurm_chip")
parser.add_argument("--out", default=None, help="write trimmed copies to {out}/{path} instead of trimming in place")
parser.add_argument("--skip_recent", type=float, default=10.0,
                    help="in place: skip logs modified in the last this many minutes (running jobs)")
parser.add_argument("--max_repeat", type=int, default=2, help="lines seen more often are kept once")
parser.add_argument("--keep_noise", action="store_true", help="don't drop the NOISE lines")
parser.add_argument("--thin", type=int, default=10, help="frequent templates: keep every this many-th line")
parser.add_argument("--thin_over", type=int, default=100, help="templates seen more often than this are thinned")


def bar_key(line: str):
    '''Lines of one progress bar share this: the line with its numbers and bar characters removed.'''
    m = PROGRESS.search(line)
    if not m:
        return None
    return DIGITS.sub("N", line[:m.start()]).strip() or DIGITS.sub("N", line).split("|")[0].strip()


def drop_noise(lines: list) -> list:
    out, after_warning = [], False
    for line in lines:
        if after_warning and line.startswith("  ") and line.strip():
            after_warning = False  # the source line Python prints under a warning
            continue
        after_warning = False
        if NOISE.search(line):
            after_warning = "Warning: " in line
            continue
        if not line.strip() and out and not out[-1].strip():
            continue  # runs of blank lines -> one
        out.append(line)
    return out


def trim(text: str, max_repeat: int, keep_noise: bool = False) -> str:
    lines = []
    for raw in ANSI.sub("", text).split("\n"):
        parts = [p for p in raw.split("\r") if p.strip()]
        lines.append(parts[-1].rstrip() if parts else "")
    if not keep_noise:
        lines = drop_noise(lines)
    counts = Counter(lines)
    out, seen, last_key = [], set(), None
    for line in lines:
        n = counts[line]
        if n > max_repeat and line.strip():
            if line in seen:
                continue
            seen.add(line)
            line = f"{line} [x {n}]"
        key = bar_key(line)
        if key is not None and key == last_key and out:
            while not out[-1].strip():  # blank lines between a bar's refreshes
                out.pop()
            out[-1] = line  # same bar: keep its latest state
        else:
            out.append(line)
        if line.strip():
            last_key = key
    return "\n".join(out)


def thin(text: str, every: int, over: int) -> str:
    if every <= 1:
        return text
    lines = text.split("\n")
    keys = [DIGITS.sub("N", l) if l.strip() else None for l in lines]
    counts = Counter(k for k in keys if k is not None)
    last = {k: i for i, k in enumerate(keys)}
    seen, out = Counter(), []
    for i, (line, k) in enumerate(zip(lines, keys)):
        if k is not None and counts[k] > over:
            seen[k] += 1
            if (seen[k] - 1) % every and last[k] != i:
                continue
        out.append(line)
    return "\n".join(out)


def logs(paths):
    for p in paths:
        if os.path.isfile(p):
            yield p
        for root, _, files in os.walk(p):
            for f in sorted(files):
                if f.endswith((".out", ".err")):
                    yield os.path.join(root, f)


def main():
    args = parser.parse_args()
    args.in_place = args.out is None
    before = after = n = 0
    for path in logs(args.paths):
        if args.in_place and time.time() - os.path.getmtime(path) < 60 * args.skip_recent:
            print(f"skipped {path}: modified in the last {args.skip_recent:g} min")
            continue
        text = open(path, encoding="utf-8", errors="replace").read()
        small = thin(trim(text, args.max_repeat, args.keep_noise), args.thin, args.thin_over)
        dest = path if args.in_place else os.path.join(args.out, os.path.relpath(path))
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(small)
        before, after, n = before + os.path.getsize(path) if not args.in_place else before + len(text.encode()), \
            after + len(small.encode()), n + 1
    print(f"{n} logs: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB"
          + ("" if args.in_place else f" in {args.out}/"))


if __name__ == "__main__":
    main()
