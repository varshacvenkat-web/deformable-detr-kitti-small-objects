"""Find small objects that our model ("both") detects but the baseline misses,
and draw a slide-ready figure for each.

Usage (on Great Lakes, in ~/detr_kitti):
  python find_examples.py                      # small cyclists, seed-42 runs
  python find_examples.py --cls 2              # small pedestrians instead
Outputs figs/example_<rank>_img<id>.png and prints the candidates.
"""
import argparse, json, os
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

NAMES = {1: "Car", 2: "Pedestrian", 3: "Cyclist"}
ap = argparse.ArgumentParser()
ap.add_argument("--gt", default="data/kitti_val.json")
ap.add_argument("--img_dir", default="data/image_2")
ap.add_argument("--base", default="runs/baseline/val_predictions.json")
ap.add_argument("--ours", default="runs/both/val_predictions.json")
ap.add_argument("--cls", type=int, default=3, help="1 Car, 2 Pedestrian, 3 Cyclist")
ap.add_argument("--thr", type=float, default=0.3, help="score needed to count as a detection")
ap.add_argument("--iou", type=float, default=0.5)
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--out", default="figs")
a = ap.parse_args()


def iou(b1, b2):
    x1, y1, w1, h1 = b1; x2, y2, w2, h2 = b2
    ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    iy = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    inter = ix * iy
    return inter / (w1 * h1 + w2 * h2 - inter + 1e-9)


def by_image(preds):
    d = defaultdict(list)
    for p in preds:
        if p["category_id"] == a.cls and p["score"] >= a.thr:
            d[p["image_id"]].append(p)
    return d


def best_match(gt_box, preds):
    best = None
    for p in preds:
        v = iou(gt_box, p["bbox"])
        if v >= a.iou and (best is None or p["score"] > best[1]["score"]):
            best = (v, p)
    return best


gt = json.load(open(a.gt))
images = {im["id"]: im for im in gt["images"]}
base = by_image(json.load(open(a.base)))
ours = by_image(json.load(open(a.ours)))

cands = []
n_small = n_base = n_ours = 0
for g in gt["annotations"]:
    if g["category_id"] != a.cls:
        continue
    x, y, w, h = g["bbox"]
    if w * h >= 32 * 32:
        continue
    n_small += 1
    mb = best_match(g["bbox"], base[g["image_id"]])
    mo = best_match(g["bbox"], ours[g["image_id"]])
    n_base += mb is not None
    n_ours += mo is not None
    if mo is not None and mb is None:
        # the baseline's highest-scoring guess near this object, if any (shows a near miss)
        near = [p for p in base[g["image_id"]] if iou(g["bbox"], p["bbox"]) > 0.1]
        cands.append({"gt": g, "ours": mo[1], "ours_iou": mo[0],
                      "base_near": max(near, key=lambda p: p["score"]) if near else None})

name = NAMES[a.cls]
print(f"Small {name}s in val: {n_small} | found (score >= {a.thr}, IoU >= {a.iou}): "
      f"baseline {n_base}, ours {n_ours}")
print(f"Found by ours but missed by baseline: {len(cands)}")
cands.sort(key=lambda c: -c["ours"]["score"])
os.makedirs(a.out, exist_ok=True)


def font(sz):
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


GT_C, BASE_C, OURS_C = (40, 200, 80), (230, 70, 60), (255, 150, 0)
for rank, c in enumerate(cands[: a.n], 1):
    g = c["gt"]; im = images[g["image_id"]]
    img = Image.open(os.path.join(a.img_dir, im["file_name"])).convert("RGB")
    W, H = img.size
    x, y, w, h = g["bbox"]
    cx, cy = x + w / 2, y + h / 2
    cw, ch = 200, 120                       # crop window around the object
    l = int(min(max(cx - cw / 2, 0), W - cw)); t = int(min(max(cy - ch / 2, 0), H - ch))
    S = 4                                   # zoom factor for the crops

    def crop(boxes):
        cimg = img.crop((l, t, l + cw, t + ch)).resize((cw * S, ch * S), Image.LANCZOS)
        d = ImageDraw.Draw(cimg)
        for (bx, by, bw, bh), col, lab in boxes:
            r = [(bx - l) * S, (by - t) * S, (bx + bw - l) * S, (by + bh - t) * S]
            d.rectangle(r, outline=col, width=5)
            if lab:
                d.text((r[0], max(r[1] - 30, 2)), lab, fill=col, font=font(24))
        return cimg

    left = crop([(g["bbox"], GT_C, "true box")] +
                ([(c["base_near"]["bbox"], BASE_C, f"{c['base_near']['score']:.2f}")]
                 if c["base_near"] else []))
    right = crop([(g["bbox"], GT_C, None), (c["ours"]["bbox"], OURS_C, f"{c['ours']['score']:.2f}")])
    full = img.copy(); ImageDraw.Draw(full).rectangle([l, t, l + cw, t + ch], outline=(255, 220, 0), width=4)
    fw = 2 * cw * S + 30
    full = full.resize((fw, int(H * fw / W)))
    head = 50
    canvas = Image.new("RGB", (fw, full.height + 20 + head + ch * S), "white")
    canvas.paste(full, (0, 0))
    d = ImageDraw.Draw(canvas)
    y0 = full.height + 20
    d.text((0, y0 + 8), "Baseline: missed", fill=BASE_C, font=font(32))
    d.text((cw * S + 30, y0 + 8), "Ours (1/4 grid + size-aware loss): found", fill=(200, 110, 0), font=font(32))
    canvas.paste(left, (0, y0 + head)); canvas.paste(right, (cw * S + 30, y0 + head))
    path = os.path.join(a.out, f"example_{rank}_img{g['image_id']}.png")
    canvas.save(path)
    print(f"{rank}. {path}  image {im['file_name']}  object {w:.0f}x{h:.0f}px  "
          f"ours score {c['ours']['score']:.2f} (IoU {c['ours_iou']:.2f})  "
          f"baseline nearest {'none' if not c['base_near'] else round(c['base_near']['score'], 2)}")
