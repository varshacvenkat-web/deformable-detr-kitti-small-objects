"""Combine results from several seeds for the 4 ablation runs.

Seed 42 lives in runs/<run>/, other seeds in runs/<run>_s<seed>/.
Writes results_seeds.csv (one row per run per seed) and
results_summary.csv (mean and +/- half-range per run), and prints a table.

Usage:  python collect_seeds.py            # seeds 42 and 43
        python collect_seeds.py 42 43 44   # any list of seeds
"""
import csv, json, os, sys

RUNS = [("baseline", "Baseline"), ("quarter", "+ 1/4 grid"),
        ("sizeloss", "+ size-aware loss"), ("both", "+ both")]
METRICS = ["AP_small", "AP", "AP50", "AP75", "AP_medium", "AP_large", "AR_small",
           "AP_small_Car", "AP_small_Pedestrian", "AP_small_Cyclist",
           "fps", "peak_train_mem_GB", "epoch_minutes"]
seeds = [int(s) for s in sys.argv[1:]] or [42, 43]


def run_dir(run, seed):
    return f"runs/{run}" if seed == 42 else f"runs/{run}_s{seed}"


rows, table = [], {}
for run, label in RUNS:
    for seed in seeds:
        path = os.path.join(run_dir(run, seed), "final_metrics.json")
        if not os.path.exists(path):
            print(f"missing: {path}")
            continue
        m = json.load(open(path))
        rows.append({"run": run, "model": label, "seed": seed,
                     **{k: m.get(k, float("nan")) for k in METRICS}})
        table.setdefault(run, {})[seed] = m

with open("results_seeds.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "model", "seed"] + METRICS)
    w.writeheader(); w.writerows(rows)

summary = []
for run, label in RUNS:
    got = table.get(run, {})
    if not got:
        continue
    s = {"run": run, "model": label, "n_seeds": len(got)}
    for k in METRICS:
        vals = [got[sd].get(k, float("nan")) for sd in got]
        s[k + "_mean"] = sum(vals) / len(vals)
        s[k + "_pm"] = (max(vals) - min(vals)) / 2
    summary.append(s)

with open("results_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader(); w.writerows(summary)

# ---- printed tables ----
print(f"\nSeeds: {seeds}   (value = mean +/- half the range across seeds)\n")
show = ["AP_small", "AP", "AP50", "AP_medium", "AP_large", "AR_small"]
print(f"{'model':<20}" + "".join(f"{k:>16}" for k in show))
for s in summary:
    print(f"{s['model']:<20}" + "".join(
        f"{s[k+'_mean']:>10.1f} ±{s[k+'_pm']:>4.1f}" for k in show))

print(f"\nSmall-object AP per class (mean over seeds)")
cls = ["AP_small_Car", "AP_small_Pedestrian", "AP_small_Cyclist"]
print(f"{'model':<20}" + "".join(f"{c.replace('AP_small_',''):>12}" for c in cls))
for s in summary:
    print(f"{s['model']:<20}" + "".join(f"{s[c+'_mean']:>12.1f}" for c in cls))

print(f"\nAP_small gain over baseline, per seed")
base = table.get("baseline", {})
print(f"{'model':<20}" + "".join(f"{'seed '+str(sd):>10}" for sd in seeds) + f"{'mean':>10}")
for run, label in RUNS[1:]:
    got = table.get(run, {})
    diffs = [got[sd]["AP_small"] - base[sd]["AP_small"] if sd in got and sd in base
             else None for sd in seeds]
    ok = [d for d in diffs if d is not None]
    print(f"{label:<20}" + "".join(f"{d:>+10.1f}" if d is not None else f"{'-':>10}"
                                   for d in diffs)
          + (f"{sum(ok)/len(ok):>+10.1f}" if ok else ""))

print(f"\nCost (mean over seeds)")
print(f"{'model':<20}{'img/s':>10}{'GPU GB':>10}{'min/epoch':>12}")
for s in summary:
    print(f"{s['model']:<20}{s['fps_mean']:>10.1f}{s['peak_train_mem_GB_mean']:>10.1f}"
          f"{s['epoch_minutes_mean']:>12.1f}")
print("\nSaved results_seeds.csv and results_summary.csv")
