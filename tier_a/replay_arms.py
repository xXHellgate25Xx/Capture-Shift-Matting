"""PLAN Q: re-run a run_arms experiment from its result JSON into tagged prediction folders
(tasks.md 2026-11-24).

WHY
    run_arms wrote every arm to `<spectrum>_pred_<arm>`, so each experiment overwrote the
    previous one's predictions and PLAN P could not rescore them against the blurred truth.
    This replays the arms with the settings the original JSON recorded, into
    `<spectrum>_pred_q_<name>_<arm>`, and checks that the replay reproduces the original.

WHAT IT DOES
    1. Reads the original JSON(s) (a second file supplies arms the first lacks, e.g. C2's
       random arm on Tier A lives in tier_a_stage2_corr_blur_random.json).
    2. Verifies the test-time checkpoint against the sha256 the original recorded.
    3. Runs run_arms.py with the recorded spectrum, truth, ttt checkpoint, graft point, inner
       LR, inner loss, warmup, seq_chunk and seed, plus --checkpoint/--variant from the
       command line (the originals did not record the base), and --pred-tag q_<name>.
    4. capacity is not re-run when the original's capacity rows equal its stock rows exactly
       (true for every PLAN Q file): it is added as a copy of stock, marked "not run".
    5. Reproduction: per arm, the largest relative difference of per-clip MAD (sharp truth)
       from the original; "ok" if <= --tol (1e-3). Stored under "reproduction", and the
       analysis is recomputed with capacity in place.

USAGE
    python replay_arms.py --orig D:/.../tier_a_stage2_corr_blur.json D:/.../tier_a_stage2_corr_blur_random.json
        --name corr --arms stock,arm2,arm6a_ascent,arm6b_shuffled,arm6c_stats,arm6e_random
        --out D:/.../tier_a_q_corr_blur.json [--checkpoint ... --variant ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

from run_arms import REPO, analyse

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", nargs="+", required=True, help="original run_arms JSON(s)")
    ap.add_argument("--name", required=True, help="tag suffix: folders <spectrum>_pred_q_<name>_<arm>")
    ap.add_argument("--arms", required=True, help="comma-separated arms to re-run")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    origs = []
    for p in args.orig:
        with open(p, encoding="utf-8") as fh:
            origs.append(json.load(fh))
    js = origs[0]
    for k in ("spectrum", "truth_root", "graft_point", "inner_lr", "inner_loss"):
        if any(o.get(k) != js.get(k) for o in origs[1:]):
            raise SystemExit(f"--orig files disagree on {k}")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    ref = {}
    for a in arms + ["stock", "capacity"]:
        src = next((o for o in origs if a in o["arms"]), None)
        if src is not None:
            ref[a] = {r["clip"]: r["mad"] for r in src["arms"][a]["rows"]}
    missing = [a for a in arms if a not in ref]
    if missing:
        raise SystemExit(f"arms not in any --orig file: {missing}")
    cap_copy = ("capacity" in ref and "stock" in ref
                and all(ref["capacity"][c] == ref["stock"][c] for c in ref["stock"]))

    ttt = js.get("ttt_checkpoint") or {}
    if any(a != "stock" for a in arms):
        if not ttt.get("path"):
            raise SystemExit("the original records no ttt checkpoint")
        got = sha256(ttt["path"])
        if ttt.get("sha256") and got != ttt["sha256"]:
            raise SystemExit(f"ttt checkpoint changed since the original run: {ttt['path']}")
        print(f"[replay] ttt checkpoint sha256 ok: {ttt['path']}")

    tag = f"q_{args.name}"
    cmd = [sys.executable, os.path.join(HERE, "run_arms.py"),
           "--spectrum", js["spectrum"], "--truth", js["truth_root"],
           "--graft-point", js["graft_point"], "--inner-lr", str(js["inner_lr"]),
           "--inner-loss", js["inner_loss"], "--configs", ",".join(arms),
           "--warmup", str(js.get("warmup", 10)), "--seq-chunk", str(js.get("seq_chunk", 1)),
           "--seed", str(js.get("seed", 0)), "--checkpoint", args.checkpoint,
           "--variant", args.variant, "--pred-tag", tag, "--out", args.out]
    if ttt.get("path"):
        cmd[2:2] = ["--ttt-checkpoint", ttt["path"]]
    print("[replay] " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if args.dry_run:
        return 0
    subprocess.run(cmd, check=True)

    with open(args.out, encoding="utf-8") as fh:
        new = json.load(fh)
    repro = {}
    for a in arms:
        rows = {r["clip"]: r["mad"] for r in new["arms"][a]["rows"]}
        worst = max(abs(rows[c] / ref[a][c] - 1) for c in ref[a])
        repro[a] = {"max_rel": worst, "ok": worst <= args.tol}
    if cap_copy and "capacity" not in new["arms"] and "stock" in new["arms"]:
        new["arms"]["capacity"] = {"arm": "capacity (= stock exactly in the original; not run)",
                                   "rows": new["arms"]["stock"]["rows"]}
    with open(os.path.join(js["spectrum"], "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    fg_of = {c["source_clip"]: c["foreground_clip"] for c in man["clips"]
             if c.get("foreground_clip")}
    new["analysis"] = analyse(new["arms"], fg_of)
    new.update({"replay_of": args.orig, "reproduction": repro, "tol": args.tol})
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(new, fh, indent=1)
    bad = [a for a, r in repro.items() if not r["ok"]]
    print("[replay] reproduction: " + ", ".join(f"{a} {r['max_rel']:.1e}" for a, r in repro.items())
          + (f"  NOT REPRODUCED: {bad}" if bad else "  all ok"))
    print(f"[replay] verdict {new['analysis'].get('verdict')}; "
          f"{new['analysis'].get('c2_rule') or new['analysis'].get('four_control_rule') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
