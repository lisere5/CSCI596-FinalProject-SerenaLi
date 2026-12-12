#!/usr/bin/env python3
"""Score the policy selector (src/selector.h) against measured sweep timings.

Usage (from the repo root, CPU only, no GPU needed):
    python3 analysis/eval_selector.py results/sweep_full_15933752.csv

For each case in the sweep CSV it regenerates the same input with
gen_config (deterministic seed), asks select_policy which policy to use,
and compares that choice with the measured fastest policy.
Also scores simple fixed strategies for comparison.
Writes results/selector_eval.csv.
"""
import csv, os, subprocess, sys, tempfile
from collections import defaultdict

SHMEM_BYTES = 101376  # A40 opt-in max shared memory per block (matches the sweep GPU)

def build(tmp):
    for exe, src in [("gen_config", "src/gen_config.c"), ("select_policy", "src/select_policy.c")]:
        subprocess.run(["cc", "-O2", "-o", os.path.join(tmp, exe), src, "-lm"], check=True)

def main():
    sweep = sys.argv[1] if len(sys.argv) > 1 else "results/sweep_full_15933752.csv"
    times = defaultdict(dict)  # (config, N, NHBIN) -> {policy: median_ms}
    for r in csv.DictReader(open(sweep)):
        if r["status"] == "ok":
            times[(r["config"], int(r["N"]), int(r["NHBIN"]))][r["policy"]] = float(r["median_ms"])

    tmp = tempfile.mkdtemp(prefix="selector_eval_")
    build(tmp)

    def posfile(cfg, n):
        if cfg == "posd":
            return "pos.d"
        path = os.path.join(tmp, f"{cfg}_{n}.d")
        if not os.path.exists(path):
            subprocess.run([os.path.join(tmp, "gen_config"), cfg, str(n), path], check=True)
        return path

    fixed = {
        "always global": lambda t, nh: "global",
        "always twopass": lambda t, nh: "twopass",
        "shared if fits, else global": lambda t, nh: "shared" if "shared" in t else "global",
        "shared if fits, else twopass": lambda t, nh: "shared" if "shared" in t else "twopass",
    }
    score = {name: [0, 0.0, 0.0] for name in ["selector"] + list(fixed)}  # [n_best, sum_regret, max_regret]
    rows = []
    for key in sorted(times):
        cfg, n, nh = key
        t = times[key]
        best = min(t, key=t.get)
        out = subprocess.run([os.path.join(tmp, "select_policy"), posfile(cfg, n), str(nh), str(SHMEM_BYTES)],
                             check=True, capture_output=True, text=True).stdout.split()
        info = dict(kv.split("=", 1) for kv in out)
        choices = {"selector": info["policy"], **{k: f(t, nh) for k, f in fixed.items()}}
        for name, ch in choices.items():
            regret = t[ch] / t[best] - 1  # fraction slower than the best policy
            s = score[name]
            s[0] += ch == best
            s[1] += regret
            s[2] = max(s[2], regret)
        rr = t[info["policy"]] / t[best] - 1
        rows.append([cfg, n, nh, info["policy"], info["spread"], best, f"{t[info['policy']]:.4f}",
                     f"{t[best]:.4f}", f"{100 * rr:.2f}"])
        if info["policy"] != best:
            print(f"miss: {cfg} N={n} NHBIN={nh}: chose {info['policy']} ({t[info['policy']]:.3f} ms), "
                  f"best {best} ({t[best]:.3f} ms), {100 * rr:.1f}% slower, spread={info['spread']}")

    out = "results/selector_eval.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["config", "N", "NHBIN", "selected", "spread_est", "best", "selected_ms", "best_ms", "regret_pct"])
        w.writerows(rows)

    ncase = len(times)
    print(f"\n{ncase} cases from {sweep}")
    print(f"{'strategy':32s} {'picks best':>11s} {'mean slower':>12s} {'worst case':>11s}")
    for name, (nb, sr, mr) in score.items():
        print(f"{name:32s} {nb:5d}/{ncase:<5d} {100 * sr / ncase:10.1f}% {100 * mr:10.1f}%")
    print(f"\nper-case results: {out}")

if __name__ == "__main__":
    main()
