# Usage: python adaptive_test_report.py check|speed|exp <result directory> [more directories for exp]
"""Reads the result files of slurm/adaptive_test.sbatch (the quick GPU test of adaptive draft length).

check   Compares output token ids of the 16-request runs at temperature 0. Greedy speculative decoding
        must give the text of direct decoding; the runs still drift apart at some point because the
        passes are batched differently and bfloat16 logits round differently, and after the first
        differing token the texts are unrelated. The direct-decoding run records, for every token, by
        how many logits it led the second choice. A first difference is a rounding tie if the other
        run picked exactly that second choice and the lead was small (at most 1.5 times the largest
        lead among S3R's own first differences, and at least 0.5). Prints "CHECK PASSED" when every
        first difference of the adaptive runs is a rounding tie and their mean agreeing prefix is at
        least 70% of S3R's.
speed   One line per share and arm: engine seconds, change against S3R, what the adaptive runs chose.
exp     The experiment (stage exp; one or more result directories): per batch and GPU count the rollout
        time and the GPU seconds of S3R and of adaptive draft length with direct decoding, then a summary
        by GPU count.
"""
import json
import sys
from pathlib import Path

import numpy as np


def prefix(a, b):
    n = min(len(a), len(b))
    d = np.flatnonzero(np.asarray(a[:n]) != np.asarray(b[:n]))
    return int(d[0]) if len(d) else n


def bf16_step(x):
    """Spacing of bfloat16 numbers (8 significant bits) around x."""
    return 2.0 ** (np.floor(np.log2(max(abs(x), 1e-6))) - 7)


def check(out):
    files = {p.name: json.loads(p.read_text()) for p in sorted(out.glob("grid-b016-*-tokens.json"))}
    direct = next(v for k, v in files.items() if "-full-" in k)
    ref = direct["output_token_ids"]
    # direct decoding's own record of every token: index -> (highest logit, lead, id, id)
    margin = [{int(m[0]): m[1:] for m in req} for req in direct.get("token_margin", [])]
    have_margin = len(margin) == len(ref) and all(margin)
    if have_margin:
        lead = np.array([m[1] for req in margin for m in req.values()])
        top = np.array([m[0] for req in margin for m in req.values()])
        print(f"direct decoding, all {len(lead)} tokens: lead of the chosen token over the second choice (logits): median "
              f"{np.median(lead):.2f}; share of tokens with a lead of at most 0.125 / 0.25 / 0.5: {np.mean(lead <= 0.125):.1%} / "
              f"{np.mean(lead <= 0.25):.1%} / {np.mean(lead <= 0.5):.1%}; highest logit median {np.median(top):.1f} "
              f"(bfloat16 spacing there {bf16_step(np.median(top)):.3f})")
    rows, calls = {}, {}
    for name, d in files.items():
        if "-full-" in name:
            continue
        toks = d["output_token_ids"]
        rows[name] = np.array([prefix(r, t) for r, t in zip(ref, toks)])
        lens = [len(t) for t in toks]
        print(f"{name}: tokens agreeing with direct decoding before the first difference, per answer: {rows[name].tolist()}"
              f"  (answer lengths {min(lens)} to {max(lens)}, direct {min(map(len, ref))} to {max(map(len, ref))})")
        if not have_margin:
            continue
        # the first differing token of each answer: was it direct decoding's second choice, and by how much
        # did direct decoding prefer its own token?
        calls[name] = []
        for a, (r, t, fd) in enumerate(zip(ref, toks, rows[name])):
            if fd >= min(len(r), len(t)) or fd not in margin[a]:
                continue
            top1, lead1, i0, i1 = margin[a][fd]
            second = i1 if r[fd] == i0 else i0
            calls[name].append(dict(answer=a, at=int(fd), lead=float(lead1 if r[fd] == i0 else 0.0), top=float(top1),
                                    second=bool(t[fd] == second)))
        c = calls[name]
        print(f"{name}: first difference per answer as answer@token:lead[*]  (* = NOT direct decoding's second choice): "
              + " ".join(f"{x['answer']}@{x['at']}:{x['lead']:.3f}{'' if x['second'] else '*'}" for x in c))
    # runs that kept a record of every round: the round in which each answer first differs
    for name, d in files.items():
        log = d.get("verify_log") or []
        if name not in rows or not any(log):
            continue
        own = [dict() for _ in log]   # the run's own logit record: index -> every (highest logit, lead, id, id) seen there
        for a, req in enumerate(d.get("token_margin") or []):
            for m in req:
                own[a].setdefault(int(m[0]), []).append(m[1:])
        for a, fd in enumerate(rows[name]):
            fd = int(fd)
            if fd >= len(ref[a]):
                continue
            rnd = next((v for v in log[a] if v[1] <= fd < v[1] + len(v[3])), None)
            lead_d = margin[a].get(fd) if have_margin else None
            line = f"{name}: answer {a} first differs at token {fd}: direct decoding {ref[a][fd]}, this run {d['output_token_ids'][a][fd]}"
            if lead_d:
                line += f"; direct decoding's two best there {lead_d[2]}/{lead_d[3]}, lead {lead_d[1]:.3f}"
            if rnd is None:
                line += "; produced by a direct step"
            else:
                it, start, drafts, verified = rnd
                line += (f"; round verified at iteration {it}: drafted {drafts} from token {start}, kept {verified}, "
                         f"direct decoding has {ref[a][start:start + len(drafts) + 1]}")
            if fd in own[a]:
                line += "; this run's own passes at that token (lead, two best): " + ", ".join(f"{m[1]:.3f} {m[2]}/{m[3]}" for m in own[a][fd])
            print(line)
    s3r = next(v for k, v in rows.items() if "-k06-" in k)
    # S3R as the authors run it, at any draft length: runs without the adaptive setting
    plain_s3r = [k for k in rows if "-a" not in k.split("-t512")[1]]
    ok = True
    if have_margin:
        base = [x for k in plain_s3r for x in calls[k]]
        base_lead = max([x["lead"] for x in base], default=0.0)
        limit = max(1.5 * base_lead, 0.5)
        print(f"S3R runs ({len(plain_s3r)}): {len(base)} first differences, {sum(x['second'] for x in base)} of them direct decoding's "
              f"second choice, largest lead {base_lead:.3f} logits. A difference counts as a rounding tie if the token is direct "
              f"decoding's second choice and the lead is at most {limit:.3f}.")
    for name, r in rows.items():
        if name in plain_s3r:
            continue
        if have_margin:
            bad = [x for x in calls[name] if not (x["second"] and x["lead"] <= limit)]
            good = r.mean() >= 0.7 * s3r.mean() and not bad
            print(f"{name}: mean agreeing prefix {r.mean():.0f} tokens (S3R {s3r.mean():.0f}); first differences that are not "
                  f"rounding ties: {len(bad)} of {len(calls[name])}"
                  + (" (" + ", ".join(f"answer {x['answer']} token {x['at']} lead {x['lead']:.2f}" for x in bad) + ")" if bad else "")
                  + f"  ->  {'ok' if good else 'NOT OK'}")
        else:
            early = int(((r < 16) & (s3r >= 16)).sum())
            good = r.mean() >= 0.7 * s3r.mean() and early == 0
            print(f"{name}: mean agreeing prefix {r.mean():.0f} tokens (S3R {s3r.mean():.0f}); answers that differ within "
                  f"16 tokens where S3R does not: {early}  ->  {'ok' if good else 'NOT OK'} (no logit record: cruder test)")
        ok &= bool(good)
    for p in sorted(out.glob("grid-b016-*.json")):
        if p.name.endswith("-tokens.json"):
            continue
        d = json.loads(p.read_text())
        print(f"{d['name']}: {d.get('engine_seconds', float('nan')):.1f} s, {d.get('iterations')} iterations, "
              f"accepted/proposed {d.get('spec_accepted')}/{d.get('spec_proposed')}, direct steps {sum(d.get('per_request_plain_steps', []))}, "
              f"KV pool {d.get('kv_capacity_tokens')} tokens, most answers paused at once {d.get('max_offloaded_requests')}")
    print("CHECK PASSED" if ok and len(rows) > len(plain_s3r) else "CHECK FAILED")


ARMS = [("s3r", "-k06-", ""), ("s3r-r2", "-k06-", "-r2"), ("s3r8", "-k08-", "-a2-8-nocost"), ("plain", "-full-", ""),
        ("adapt", "-k08-", "-a2-8-c1"), ("fb1", "-k08-", "-a2-8p-c1"), ("fb2", "-k08-", "-a2-8p-c2"),
        ("adapt3", "-k08-", "-a2-8-c3"), ("fb3", "-k08-", "-a2-8p-c3")]
LABEL = {"s3r": "S3R (draft 6)", "s3r-r2": "S3R again", "s3r8": "draft 6, engine built for 8", "plain": "direct decoding only",
         "adapt": "adaptive 2-8", "fb1": "adaptive 2-8 or direct (first costs)", "fb2": "adaptive 2-8 or direct (refitted costs)",
         "adapt3": "adaptive 2-8 (costs incl. direct step)", "fb3": "adaptive 2-8 or direct (direct step measured)"}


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
    for name in ("cost1.json", "cost2.json", "cost3.json"):
        if (out / name).exists():
            c = json.loads((out / name).read_text())
            print(f"{name}: " + ", ".join(f"{k} {v:.4g}" for k, v in (c.get("model") or c["coef"]).items()) + f"; plain {c.get('plain')}; "
                  f"predicted/measured {c['check']['predicted_over_measured']:.3f}; {'; '.join(c.get('notes', []))}")


def exp(*dirs):
    """The experiment (stage exp of the job): S3R against adaptive draft length with direct decoding."""
    runs = {}       # (batch, n, share, arm) -> summary
    for out in dirs:
        for p in sorted(Path(out).glob("replay-*.json")):
            d = json.loads(p.read_text())
            if "engine_seconds" not in d or d.get("lengths", "forced") != "forced":
                continue
            b = int(p.stem.split("-b")[1][:2])
            if d.get("mode") == "pillar" and d.get("stride") == 6 and not d.get("adaptive") and p.stem.endswith(("-k06", f"-g{d.get('shard', 0)}")):
                arm = "s3r"
            elif d.get("adaptive") == "2-8+plain" and p.stem.endswith("-x"):
                pl = d.get("placement") or "rr"     # adaptive draft length on S3R's split, or with another placement
                arm = "grass" if pl == "rr" else f"grass:{pl}"
            else:
                continue
            c = d.get("adaptive_cost")
            d["state"] = "" if arm == "s3r" else "no costs yet" if c is None else "measured" if c.get("plain_measured") else "first"
            # Until Dec 1, 6 PM the costs were fitted on S3R runs and the method's own runs together, which
            # gave wrong costs of the direct step (fit_live_cost.py, own_runs). Those runs are left out.
            src = (c or {}).get("source", "")
            if arm == "grass" and c is not None and "own_runs_only" not in c and "-a2-8p-" in src:
                d["state"] = "mixed fit"
            d["dir"] = str(out)
            runs[(b, int(d.get("shards", 1)), int(d.get("shard", 0)), arm)] = d     # a later directory replaces an earlier one
    if not runs:
        print("no finished runs of the experiment"); return
    print("Adaptive draft length with direct decoding (GRASS run) against S3R, same share on the same GPU in the same job.")
    print("Positive = faster than S3R. 'first' = shares on which the costs were still being learned: no step costs")
    print("yet (the run drafts 6 as S3R) or the direct step not yet measured (the run takes direct steps to measure it).")
    print("Rollout time of a batch on N GPUs = its slowest share. GPU seconds = sum over the shares.\n")
    per_n = {}
    for b, n in sorted({(b, n) for b, n, _, _ in runs}, key=lambda x: (x[1], x[0])):
        both = [g for g in range(n) if (b, n, g, "s3r") in runs and (b, n, g, "grass") in runs
                and runs[(b, n, g, "grass")]["state"] != "mixed fit" and runs[(b, n, g, "s3r")]["dir"] == runs[(b, n, g, "grass")]["dir"]]
        left_out = [g for g in range(n) if runs.get((b, n, g, "grass"), {}).get("state") == "mixed fit"]
        if left_out:
            print(f"batch {b}, {n:2d} GPU(s): shares {left_out} left out, their costs came from a fit on both engine builds (to be rerun)")
        if not both:
            continue
        s = np.array([runs[(b, n, g, "s3r")]["engine_seconds"] for g in both])
        a = np.array([runs[(b, n, g, "grass")]["engine_seconds"] for g in both])
        state = [runs[(b, n, g, "grass")]["state"] for g in both]
        direct = sum(sum(runs[(b, n, g, "grass")].get("per_request_plain_steps", [])) for g in both)
        tokens = sum(sum(runs[(b, n, g, "grass")].get("output_tokens", [])) for g in both)
        first = [g for g, st in zip(both, state) if st != "measured"]

        def acc(arm):   # share of drafted tokens that were accepted, over the shares
            rs = [runs[(b, n, g, arm)] for g in both]
            return sum(r.get("spec_accepted", 0) for r in rs) / max(sum(r.get("spec_proposed", 0) for r in rs), 1)

        complete = len(both) == n
        line = (f"batch {b}, {n:2d} GPU(s): {len(both):2d} of {n} shares; "
                + (f"rollout {s.max():6.1f} s -> {a.max():6.1f} s ({100 * (s.max() / a.max() - 1):+5.1f}%); " if complete else "rollout incomplete; ")
                + f"GPU seconds {s.sum():7.1f} -> {a.sum():7.1f} ({100 * (s.sum() / a.sum() - 1):+5.1f}%); "
                + f"{100 * direct / max(tokens, 1):4.1f}% of tokens direct; drafts accepted {acc('s3r'):.3f} -> {acc('grass'):.3f}"
                + (f"; first: shares {first}" if first else ""))
        print(line)
        e = per_n.setdefault(n, dict(roll=[], gpu=[], share=[], share_first=[], nodes=set()))
        if complete:
            e["roll"].append(100 * (s.max() / a.max() - 1)); e["gpu"].append(100 * (s.sum() / a.sum() - 1))
        for x, y, st in zip(s, a, state):
            (e["share"] if st == "measured" else e["share_first"]).append(100 * (x / y - 1))
        e["nodes"].update(runs[(b, n, g, "s3r")].get("node", "?") for g in both)
    print("\nBy GPU count (mean over complete batches; shares: mean and standard error of the per-share change)")
    for n, e in sorted(per_n.items()):
        def ms(v):
            v = np.array(v)
            return "none" if not len(v) else f"{v.mean():+5.1f}% +- {v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float('nan'):.1f} ({len(v)} shares)"
        roll = f"rollout {np.mean(e['roll']):+5.1f}% (per batch {', '.join(f'{x:+.1f}' for x in e['roll'])}); GPU seconds {np.mean(e['gpu']):+5.1f}%" if e["roll"] else "no complete batch yet"
        print(f"  {n:2d} GPU(s): {roll}; shares with measured costs {ms(e['share'])}; first shares {ms(e['share_first'])}; nodes {', '.join(sorted(e['nodes']))}")
    other = sorted({a for *_, a in runs if a.startswith("grass:")})
    if other:
        print("\nAdaptive draft length with another placement (e.g. group-aware scheduling: 'both independently') against")
        print("S3R of the same job. The shares differ between placements, so only the rollout time (slowest share) compares.")
        for b, n in sorted({(b, n) for b, n, _, _ in runs}, key=lambda x: (x[1], x[0])):
            for arm in other:
                s3r = [runs.get((b, n, g, "s3r")) for g in range(n)]
                oth = [runs.get((b, n, g, arm)) for g in range(n)]
                if not any(oth):
                    continue
                if all(s3r) and all(oth):
                    t0 = max(r["engine_seconds"] for r in s3r); t1 = max(r["engine_seconds"] for r in oth)
                    fb = sorted({str(r.get("joint_fallback")) for r in oth if r.get("joint_fallback")})
                    first = [g for g, r in enumerate(oth) if r["state"] != "measured"]
                    print(f"batch {b}, {n:2d} GPU(s), {arm[6:]}: rollout {t0:6.1f} s -> {t1:6.1f} s ({100 * (t0 / t1 - 1):+5.1f}%)"
                          + (f"; first/learning shares {first}" if first else "") + (f"; JOINT FALLBACK: {'; '.join(fb)}" if fb else ""))
                else:
                    print(f"batch {b}, {n:2d} GPU(s), {arm[6:]}: {sum(map(bool, oth))} of {n} shares done")


if __name__ == "__main__":
    if sys.argv[1] == "exp":
        exp(*sys.argv[2:])
    else:
        {"check": check, "speed": speed}[sys.argv[1]](Path(sys.argv[2]))
