# Usage: python adaptive_test_report.py check|speed <result directory>
"""Reads the result files of slurm/adaptive_test.sbatch (the quick GPU test of adaptive draft length).

check   Compares output token ids of the 16-request runs at temperature 0. Greedy speculative decoding
        must give the text of direct decoding; the runs still drift apart at some point because the
        passes are batched differently and the logits round differently, and after the first differing
        token the texts are unrelated. So the test is relative: the adaptive run (forced through every
        switch) must agree with direct decoding about as far as S3R does. Prints "CHECK PASSED" when
        its mean agreeing prefix is at least 70% of S3R's and no answer differs from direct decoding in
        its first 16 tokens unless S3R's does too.
speed   One line per share and arm: engine seconds, change against S3R, what the adaptive runs chose.
"""
import json
import sys
from pathlib import Path

import numpy as np


def prefix(a, b):
    n = min(len(a), len(b))
    d = np.flatnonzero(np.asarray(a[:n]) != np.asarray(b[:n]))
    return int(d[0]) if len(d) else n


def check(out):
    f = {p.name: json.loads(p.read_text())["output_token_ids"] for p in sorted(out.glob("grid-b016-*-tokens.json"))}
    ref = next(v for k, v in f.items() if "-full-" in k)
    rows = {}
    for name, toks in f.items():
        if "-full-" in name:
            continue
        rows[name] = np.array([prefix(r, t) for r, t in zip(ref, toks)])
        lens = [len(t) for t in toks]
        print(f"{name}: tokens agreeing with direct decoding before the first difference, per answer: {rows[name].tolist()}"
              f"  (answer lengths {min(lens)} to {max(lens)}, direct {min(map(len, ref))} to {max(map(len, ref))})")
    s3r = next(v for k, v in rows.items() if "-k06-" in k)
    ok = True
    for name, r in rows.items():
        if "-k06-" in name:
            continue
        early = int(((r < 16) & (s3r >= 16)).sum())
        good = r.mean() >= 0.7 * s3r.mean() and early == 0
        ok &= bool(good)
        print(f"{name}: mean agreeing prefix {r.mean():.0f} tokens (S3R {s3r.mean():.0f}); answers that differ within "
              f"16 tokens where S3R does not: {early}  ->  {'ok' if good else 'NOT OK'}")
    for p in sorted(out.glob("grid-b016-*.json")):
        if p.name.endswith("-tokens.json"):
            continue
        d = json.loads(p.read_text())
        print(f"{d['name']}: {d.get('engine_seconds', float('nan')):.1f} s, {d.get('iterations')} iterations, "
              f"accepted/proposed {d.get('spec_accepted')}/{d.get('spec_proposed')}, direct steps {sum(d.get('per_request_plain_steps', []))}")
    print("CHECK PASSED" if ok and len(rows) >= 2 else "CHECK FAILED")


ARMS = [("s3r", "-k06-", ""), ("s3r-r2", "-k06-", "-r2"), ("s3r8", "-k08-", "-a2-8-nocost"), ("plain", "-full-", ""),
        ("adapt", "-k08-", "-a2-8-c1"), ("fb1", "-k08-", "-a2-8p-c1"), ("fb2", "-k08-", "-a2-8p-c2")]
LABEL = {"s3r": "S3R (draft 6)", "s3r-r2": "S3R again", "s3r8": "draft 6, engine built for 8", "plain": "direct decoding only",
         "adapt": "adaptive 2-8", "fb1": "adaptive 2-8 or direct (first costs)", "fb2": "adaptive 2-8 or direct (refitted costs)"}


def speed(out):
    runs = {}
    for p in sorted(out.glob("replay-*.json")):
        d = json.loads(p.read_text())
        if "engine_seconds" not in d:
            continue
        stem = p.stem
        g = int(stem.split("-g")[1].split("-")[0])
        tail = stem.split(f"-g{g}", 1)[1]
        arm = next((a for a, mode, t in ARMS if mode in stem + "-" and tail == t), None)
        if arm is None:
            continue
        hist = None
        z = out / f"{stem}-spec.npz"
        if z.exists():
            dr = np.load(z)["drafted"]
            hist = np.bincount(dr, minlength=9)[:9]
        runs[(g, arm)] = dict(d, hist=hist)
    shares = sorted({g for g, _ in runs})
    if not shares:
        print("no finished replay runs"); return
    print(f"{'share':>5} {'arm':40} {'seconds':>8} {'vs S3R':>7} {'iter':>7} {'accept':>6} {'direct':>7}  rounds per draft length 1..8")
    tot = {}
    for g in shares:
        base = runs.get((g, "s3r"), {}).get("engine_seconds")
        for arm, _, _ in ARMS:
            d = runs.get((g, arm))
            if d is None:
                continue
            sec = d["engine_seconds"]
            tot.setdefault(arm, {})[g] = sec
            acc = d.get("spec_accepted", 0) / max(d.get("spec_proposed", 0), 1)
            plain = sum(d.get("per_request_plain_steps", []))
            gen = sum(d.get("output_tokens", []))
            h = "" if d["hist"] is None else " ".join(str(int(x)) for x in d["hist"][1:])
            rel = "" if not base else f"{100 * (base / sec - 1):+6.1f}%"
            print(f"{g:5d} {LABEL[arm]:40} {sec:8.1f} {rel:>7} {d.get('iterations', 0):7d} {acc:6.3f} {plain:7d}  {h}"
                  + (f"  ({100 * plain / max(gen, 1):.0f}% of tokens direct)" if plain else ""))
    print("\nOver the shares that have both runs (positive = faster than S3R): sum of seconds, and the slowest share")
    for arm, _, _ in ARMS[1:]:
        both = [g for g in shares if g in tot.get(arm, {}) and g in tot.get("s3r", {})]
        if not both:
            continue
        a, b = np.array([tot[arm][g] for g in both]), np.array([tot["s3r"][g] for g in both])
        print(f"  {LABEL[arm]:40} shares {both}: total {100 * (b.sum() / a.sum() - 1):+5.1f}%, slowest share {100 * (b.max() / a.max() - 1):+5.1f}%, "
              f"per share {', '.join(f'{100 * (y / x - 1):+.1f}' for x, y in zip(a, b))}")
    for name in ("cost1.json", "cost2.json"):
        if (out / name).exists():
            c = json.loads((out / name).read_text())
            print(f"{name}: " + ", ".join(f"{k} {v:.4g}" for k, v in c["coef"].items()) + f"; plain {c.get('plain')}; "
                  f"predicted/measured {c['check']['predicted_over_measured']:.3f}; {'; '.join(c.get('notes', []))}")


if __name__ == "__main__":
    {"check": check, "speed": speed}[sys.argv[1]](Path(sys.argv[2]))
