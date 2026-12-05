'''
Trimmed copies of slurm logs, small enough to sync: per file
  - tqdm / progress bars: each line keeps only its last carriage-return refresh, and a run of progress lines of the same
    bar keeps only the last (ANSI cursor codes dropped)
  - a line repeated more than --max_repeat times (warnings) is kept once, at its first place, tagged [x N]
Writes {--out}/{the log's path} (default slurm_trim/...), so a log still being written is never touched; --in_place
rewrites the logs themselves instead, skipping any modified in the last --skip_recent minutes (a running job's log).
Run on the cluster from the repo root (it's light, but through the wrapper):
  sbatch runpycpu_chip.sh trim_logs.py                        (every log in slurm_chip)
  sbatch runpycpu_chip.sh trim_logs.py slurm_chip/seeds_autok  (only these)
then sync the trimmed copies instead of slurm_chip: get -r slurm_trim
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

parser = argparse.ArgumentParser()
parser.add_argument("paths", nargs="*", default=["slurm_chip"],
                    help="log files or folders (their *.out / *.err, recursively); default: all of slurm_chip")
parser.add_argument("--out", default="slurm_trim", help="trimmed copies go to {out}/{path}")
parser.add_argument("--in_place", action="store_true", help="rewrite the logs themselves instead")
parser.add_argument("--skip_recent", type=float, default=10.0,
                    help="--in_place: skip logs modified in the last this many minutes (running jobs)")
parser.add_argument("--max_repeat", type=int, default=5, help="lines seen more often are kept once")


def bar_key(line: str):
    '''Lines of one progress bar share this: the line with its numbers and bar characters removed.'''
    m = PROGRESS.search(line)
    if not m:
        return None
    return DIGITS.sub("N", line[:m.start()]).strip() or DIGITS.sub("N", line).split("|")[0].strip()


def trim(text: str, max_repeat: int) -> str:
    lines = []
    for raw in ANSI.sub("", text).split("\n"):
        parts = [p for p in raw.split("\r") if p.strip()]
        lines.append(parts[-1].rstrip() if parts else "")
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
    before = after = n = 0
    for path in logs(args.paths):
        if args.in_place and time.time() - os.path.getmtime(path) < 60 * args.skip_recent:
            print(f"skipped {path}: modified in the last {args.skip_recent:g} min")
            continue
        text = open(path, encoding="utf-8", errors="replace").read()
        small = trim(text, args.max_repeat)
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
