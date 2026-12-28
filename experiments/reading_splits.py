"""Read the published passage exclusions and reproduce both reading panels on CPU."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from r7_data import norm, sha


SPLITS = Path(__file__).resolve().parent / "splits"
EARLY = {
    "patch6_q3_0_256.jsonl": 256,
    "render6_q3_0_160.jsonl": 160,
    "panel7_q3_0_448.jsonl": 448,
    "gen8_q15.jsonl": 384,
}
MISMATCH_SHA256 = "dd259184e0ce69f41beb226b10d4030dc7b04d451920c9c8c39d752ca787d759"


def reference(panel):
    """Rows in sampling order, before the two students' stances are compared."""
    with (SPLITS / f"r{panel + 9}_students.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def exclusions(panel):
    """Only the passage digest is used. Keep live generation outputs separate."""
    if panel not in (1, 2):
        raise ValueError("Expected panel 1 or 2")
    seen = set()
    for name, size in EARLY.items():
        with (SPLITS / name).open(encoding="utf8") as f:
            keys = [json.loads(line)["digest"] for line in f]
        if len(keys) != size:
            raise ValueError(f"Expected {size} rows in {name}")
        seen.update(keys)
    if panel == 2:
        # All Panel 1 questions are excluded, including those with agreeing students.
        seen.update(row["digest"] for row in reference(1))
    if len(seen) != {1: 896, 2: 2048}[panel]:
        raise ValueError(f"Unexpected number of excluded passages for panel {panel}")
    return seen


def sample_panel(panel, mn="data/mnli.jsonl", b="data/boolq.jsonl"):
    """Run the original passage sampling procedure on validation data in source order."""
    old = exclusions(panel)
    if panel == 1:
        with Path(mn).open(encoding="utf8") as f:
            excluded = old | {sha(json.loads(line)["premise"]) for line in f}
        source = Path("mnli_mismatch7.jsonl").read_bytes()
        if hashlib.sha256(source).hexdigest() != MISMATCH_SHA256:
            raise ValueError("Expected the mismatched validation export from r7_fetch.py")
        seed, n = 121310, 576
    else:
        excluded = old
        source = Path(mn).read_bytes()
        seed, n = 121311, 1152

    # Keep the first usable hypothesis for each passage and label.
    by = defaultdict(dict)
    for r in map(json.loads, source.splitlines()):
        d = sha(r["premise"])
        if d not in excluded and r["label"] in (0, 1, 2) and norm(r["hypothesis"]):
            by[d].setdefault(r["label"], r)

    rng = random.Random(seed)
    out = []
    for i, d in enumerate(rng.sample(sorted(k for k, x in by.items() if len(x) == 3), n)):
        r = by[d][i % 3]
        out.append(dict(task="n", index=i, id=r["row_idx"], digest=d, label=i % 3,
                        y=int(i % 3 != 0), p=r["premise"], q=r["hypothesis"].strip()))

    # Continue the same RNG stream, drawing BoolQ Yes rows before No rows.
    data = {}
    with Path(b).open(encoding="utf8") as f:
        for j, r in enumerate(map(json.loads, f)):
            d = sha(r["passage"])
            if d not in old:
                lab = int(not r["answer"])
                data.setdefault(d, dict(task="b", id=j, digest=d, label=lab, y=lab,
                                        p=r["passage"], q=r["question"]))
    used = {r["digest"] for r in out}
    for lab in (0, 1):
        pool = sorted(k for k, r in data.items() if r["label"] == lab and k not in used)
        for d in rng.sample(pool, n // 2):
            out.append(dict(data[d], index=len(out)))
    if len({r["digest"] for r in out} - old) != 2 * n:
        raise ValueError("Repeated or previously used passage in the reading panel")
    return out


def check(panel, resample):
    prior = exclusions(panel)
    rows = reference(panel)
    size, retained = {1: (1152, 204), 2: (2304, 381)}[panel]
    fresh = {r["digest"] for r in rows} - prior
    if len(rows) != size or len(fresh) != size:
        raise ValueError(f"Panel {panel} has missing, duplicate or previously used passages")
    kept = 0
    for i, row in enumerate(rows):
        opposed = row["q15"] != row["m7"]
        if int(row["index"]) != i or int(row["opposed"]) != opposed:
            raise ValueError(f"Unexpected index or stance flag at panel {panel}, row {i}")
        kept += opposed
    if kept != retained:
        raise ValueError(f"Unexpected number of opposing answers in panel {panel}")
    print(f"Panel {panel} | {len(prior)} prior passages | {size} sampled | {kept} opposing pairs")
    if resample:
        sampled = sample_panel(panel)
        if len(sampled) != len(rows):
            raise ValueError(f"Sample size differs for panel {panel}")
        for i, (actual, saved) in enumerate(zip(sampled, rows)):
            for field in ("index", "task", "id", "digest", "label", "y"):
                if str(actual[field]) != saved[field]:
                    raise ValueError(f"Panel {panel}, row {i} differs in {field}. Check source order.")
        print(f"Panel {panel} | all {size} rows match the saved order and labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resample", action="store_true",
                        help="Rebuild both panels from the MultiNLI and BoolQ validation exports.")
    args = parser.parse_args()
    for number in (1, 2):
        check(number, args.resample)
