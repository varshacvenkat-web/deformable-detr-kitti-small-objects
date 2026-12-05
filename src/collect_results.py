"""Gather the 4 runs' final metrics into results.csv and print a table (run from ~/detr_kitti)."""
import csv, json, os

RUNS = [("baseline", "Deformable DETR"), ("quarter", "+ 1/4 grid"), ("sizeloss", "+ size-aware loss"), ("both", "+ both")]
COLS = ["AP_small", "AP", "AP50", "AP_medium", "AP_large", "AR_small",
        "AP_small_Car", "AP_small_Pedestrian", "AP_small_Cyclist", "AP_Car", "AP_Pedestrian", "AP_Cyclist",
        "fps", "peak_train_mem_GB", "epoch_minutes", "params_M"]

rows = []
for run, name in RUNS:
    p = os.path.join("runs", run, "final_metrics.json")
    if not os.path.exists(p):
        print(f"(missing: {p})")
        continue
    m = json.load(open(p))
    rows.append({"run": run, "model": name, **{c: m.get(c, "") for c in COLS}})

with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "model"] + COLS)
    w.writeheader(); w.writerows(rows)

fmt = lambda v: f"{v:.1f}" if isinstance(v, float) else str(v)
show = ["AP_small", "AP", "AP50", "AP_small_Pedestrian", "AP_small_Cyclist", "fps", "peak_train_mem_GB"]
print("| Model | " + " | ".join(show) + " |")
print("|" + "---|" * (len(show) + 1))
for r in rows:
    print(f"| {r['model']} | " + " | ".join(fmt(r[c]) for c in show) + " |")
print("\nSaved results.csv")
