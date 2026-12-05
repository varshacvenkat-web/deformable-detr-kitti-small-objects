"""Fine-tune Deformable DETR on KITTI (Car / Pedestrian / Cyclist) and evaluate small-object AP.

One script for all four ablation runs:
  run 1  baseline           (no flags)
  run 2  + 1/4 grid         --quarter_level
  run 3  + size-aware loss  --small_weight 2.0
  run 4  + both             --quarter_level --small_weight 2.0

All runs use the SAME loss code (our own Hungarian matching + focal / L1 / GIoU loss); with
--small_weight 1.0 it is identical to the library's Deformable DETR loss, so the comparison is fair.
"""
import argparse, copy, csv, json, math, os, random, re, time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, DeformableDetrConfig, DeformableDetrForObjectDetection, DeformableDetrImageProcessor
from transformers.image_transforms import center_to_corners_format
from transformers.loss.loss_for_object_detection import generalized_box_iou

SMALL_AREA = 32 * 32          # COCO "small": box area under 32x32 pixels in the ORIGINAL image
CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]   # model class i  <->  COCO category_id i + 1
LOG_FIELDS = ["epoch", "train_loss", "epoch_minutes", "peak_train_mem_GB", "AP", "AP50", "AP75",
              "AP_small", "AP_medium", "AP_large", "AR_small", "fps"]


# ----------------------------------------------------------------------------- arguments
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True, help="folder with KITTI training PNGs (000000.png ...)")
    p.add_argument("--train_json", required=True)
    p.add_argument("--val_json", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_name", default="SenseTime/deformable-detr")
    # the two changes
    p.add_argument("--quarter_level", action="store_true", help="change 1: add ResNet's 1/4-resolution map as a 5th level")
    p.add_argument("--small_weight", type=float, default=1.0, help="change 2: loss weight for small ground-truth boxes")
    # training budget (keep identical across the 4 runs)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr_drop", type=int, default=9, help="multiply LR by 0.1 after this many epochs")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--no_amp", action="store_true", help="disable bf16 mixed precision")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--eval_every", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    # smoke testing
    p.add_argument("--limit_train", type=int, default=0)
    p.add_argument("--limit_val", type=int, default=0)
    p.add_argument("--random_init", action="store_true", help="(testing only) skip the pretrained download")
    return p.parse_args()


# ----------------------------------------------------------------------------- data
class KittiCoco(Dataset):
    """Reads our kitti_train.json / kitti_val.json (COCO format, category_id 1..3)."""

    def __init__(self, json_path, image_dir, limit=0, skip_empty=False):
        d = json.load(open(json_path))
        self.image_dir = image_dir
        self.anns = defaultdict(list)
        for a in d["annotations"]:
            self.anns[a["image_id"]].append(a)
        self.images = [im for im in d["images"] if not skip_empty or self.anns[im["id"]]]
        if limit:
            self.images = self.images[:limit]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        img = Image.open(os.path.join(self.image_dir, im["file_name"])).convert("RGB")
        anns = [{"bbox": a["bbox"], "category_id": a["category_id"] - 1, "area": a["area"], "iscrowd": 0}
                for a in self.anns[im["id"]]]
        return img, {"image_id": im["id"], "annotations": anns}


class Collate:
    """Resize / normalize / pad with the model's own image processor; attach per-box loss weights."""

    def __init__(self, processor, small_weight):
        self.processor, self.small_weight = processor, small_weight

    def __call__(self, batch):
        imgs, targets = zip(*batch)
        enc = self.processor(images=list(imgs), annotations=list(targets), return_tensors="pt")
        for lab in enc["labels"]:
            # area is reported at the resized scale; convert back to original pixels to decide "small"
            sh, sw = lab["size"].tolist()
            oh, ow = lab["orig_size"].tolist()
            area_orig = lab["area"] * (oh * ow) / (sh * sw)
            lab["weight"] = torch.where(area_orig < SMALL_AREA, torch.tensor(self.small_weight), torch.tensor(1.0))
        return enc


# ----------------------------------------------------------------------------- model
def build_model(args):
    if args.random_init:
        base = DeformableDetrForObjectDetection(DeformableDetrConfig(num_labels=len(CLASS_NAMES)))
    else:
        base = DeformableDetrForObjectDetection.from_pretrained(
            args.model_name, num_labels=len(CLASS_NAMES), ignore_mismatched_sizes=True)
    base.config.id2label = dict(enumerate(CLASS_NAMES))
    base.config.label2id = {n: i for i, n in enumerate(CLASS_NAMES)}
    if not args.quarter_level:
        return base
    return add_quarter_level(base)


def add_quarter_level(base):
    """Change 1: rebuild the model with 5 feature levels (1/4, 1/8, 1/16, 1/32, 1/64) and copy every
    pretrained weight into it ("weight surgery"). Only the new 1/4 level's input projection is fresh;
    its level embedding and attention parameters start as copies of the 1/8 level's."""
    cfg = copy.deepcopy(base.config)
    old_levels = cfg.num_feature_levels                      # 4
    cfg.num_feature_levels = old_levels + 1                  # 5
    bb = cfg.backbone_config
    if isinstance(bb, dict):
        bb["out_indices"] = [1, 2, 3, 4]
    else:
        bb.out_indices = [1, 2, 3, 4]                        # ResNet stage 1 = stride 4 = the 1/4 map
    model = DeformableDetrForObjectDetection(cfg)

    old, new = base.state_dict(), model.state_dict()
    copied, reshaped, fresh = 0, 0, []
    for k in new:
        src = k
        m = re.match(r"(.*input_proj)\.(\d+)\.(.*)", k)
        if m:                                                # every old projection moves one slot down
            i = int(m.group(2))
            if i == 0:
                fresh.append(k)
                continue
            src = f"{m.group(1)}.{i - 1}.{m.group(3)}"
        if src not in old:
            fresh.append(k)
            continue
        o, n = old[src], new[k]
        if o.shape == n.shape:
            new[k] = o.clone(); copied += 1
            continue
        if k.endswith("level_embed"):                        # (levels, d)
            n[1:] = o; n[0] = o[0]; reshaped += 1
            continue
        enc = ".encoder." in k
        heads = cfg.encoder_attention_heads if enc else cfg.decoder_attention_heads
        points = cfg.encoder_n_points if enc else cfg.decoder_n_points
        if "sampling_offsets" in k:                          # rows = heads * levels * points * 2
            shape_o, shape_n = (heads, old_levels, points, 2), (heads, old_levels + 1, points, 2)
        elif "attention_weights" in k:                       # rows = heads * levels * points
            shape_o, shape_n = (heads, old_levels, points), (heads, old_levels + 1, points)
        else:
            raise RuntimeError(f"unexpected shape mismatch for {k}: {tuple(o.shape)} vs {tuple(n.shape)}")
        tail = o.shape[1:]
        ov, nv = o.reshape(*shape_o, *tail), n.reshape(*shape_n, *tail).clone()
        nv[:, 1:] = ov
        nv[:, 0] = ov[:, 0]
        new[k] = nv.reshape(n.shape); reshaped += 1
    model.load_state_dict(new)
    print(f"[1/4 level] copied {copied} tensors, expanded {reshaped} per-level tensors, fresh: {fresh}")
    return model


# ----------------------------------------------------------------------------- loss
class SizeAwareCriterion:
    """Deformable DETR's loss (Hungarian matching + focal + L1 + GIoU, on the final and every
    intermediate decoder layer), with each matched ground-truth box's terms multiplied by its weight.
    weight = 1 everywhere  ->  exactly the library loss."""

    def __init__(self, config):
        self.cc, self.bc, self.gc = config.class_cost, config.bbox_cost, config.giou_cost
        self.w_bbox, self.w_giou = config.bbox_loss_coefficient, config.giou_loss_coefficient
        self.alpha, self.gamma = config.focal_alpha, 2.0

    @torch.no_grad()
    def match(self, logits, boxes, targets):
        bs, nq = logits.shape[:2]
        prob = logits.flatten(0, 1).sigmoid()
        out_bbox = boxes.flatten(0, 1)
        tgt_ids = torch.cat([t["class_labels"] for t in targets])
        tgt_bbox = torch.cat([t["boxes"] for t in targets])
        if len(tgt_ids) == 0:
            return [(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64)) for _ in targets]
        a, g = self.alpha, self.gamma
        neg = (1 - a) * (prob ** g) * (-(1 - prob + 1e-8).log())
        pos = a * ((1 - prob) ** g) * (-(prob + 1e-8).log())
        cost = (self.bc * torch.cdist(out_bbox, tgt_bbox, p=1)
                + self.cc * (pos[:, tgt_ids] - neg[:, tgt_ids])
                - self.gc * generalized_box_iou(center_to_corners_format(out_bbox), center_to_corners_format(tgt_bbox)))
        maxv = torch.finfo(cost.dtype).max
        cost = torch.nan_to_num(cost, nan=maxv, posinf=maxv, neginf=maxv).view(bs, nq, -1).cpu()
        sizes = [len(t["boxes"]) for t in targets]
        out = []
        for i, c in enumerate(cost.split(sizes, -1)):
            r, col = linear_sum_assignment(c[i])
            out.append((torch.as_tensor(r, dtype=torch.int64), torch.as_tensor(col, dtype=torch.int64)))
        return out

    def single(self, logits, boxes, targets, num_boxes):
        idx = self.match(logits, boxes, targets)
        b = torch.cat([torch.full_like(s, i) for i, (s, _) in enumerate(idx)])
        q = torch.cat([s for s, _ in idx])
        cls = torch.cat([t["class_labels"][j] for t, (_, j) in zip(targets, idx)])
        tbox = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, idx)])
        tw = torch.cat([t["weight"][j] for t, (_, j) in zip(targets, idx)]).to(logits.dtype)

        onehot = torch.zeros_like(logits)
        onehot[b, q, cls] = 1.0
        prob = logits.sigmoid()
        ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, onehot, reduction="none")
        p_t = prob * onehot + (1 - prob) * (1 - onehot)
        focal = ce * (1 - p_t) ** self.gamma * (self.alpha * onehot + (1 - self.alpha) * (1 - onehot))
        row_w = torch.ones(logits.shape[:2], dtype=logits.dtype, device=logits.device)
        row_w[b, q] = tw                                     # matched queries carry their object's weight
        loss_ce = (focal * row_w[..., None]).sum() / num_boxes

        sbox = boxes[b, q]
        loss_bbox = ((sbox - tbox).abs().sum(-1) * tw).sum() / num_boxes
        giou = torch.diag(generalized_box_iou(center_to_corners_format(sbox), center_to_corners_format(tbox)))
        loss_giou = ((1 - giou) * tw).sum() / num_boxes
        return loss_ce + self.w_bbox * loss_bbox + self.w_giou * loss_giou, (loss_ce, loss_bbox, loss_giou)

    def __call__(self, logits, pred_boxes, targets, aux=()):
        num_boxes = max(sum(len(t["class_labels"]) for t in targets), 1)
        total, parts = self.single(logits.float(), pred_boxes.float(), targets, num_boxes)
        for a in aux:
            total = total + self.single(a["logits"].float(), a["pred_boxes"].float(), targets, num_boxes)[0]
        return total, parts


def install_loss(model, criterion):
    """Make the model call our criterion where it would call the library loss."""
    def loss_fn(logits, labels, device, pred_boxes, config, outputs_class=None, outputs_coord=None, **kw):
        aux = [{"logits": a, "pred_boxes": b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])] \
            if config.auxiliary_loss and outputs_class is not None else []
        loss, (ce, bb, gi) = criterion(logits, pred_boxes, labels, aux)
        return loss, {"loss_ce": ce, "loss_bbox": bb, "loss_giou": gi}, aux
    model.loss_function = loss_fn


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, loader, processor, val_json, device, amp_dtype, save_path=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io

    model.eval()
    results, n_img = [], 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for batch in loader:
        pv, pm = batch["pixel_values"].to(device), batch["pixel_mask"].to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(pixel_values=pv, pixel_mask=pm)
        out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
        sizes = torch.stack([l["orig_size"] for l in batch["labels"]]).to(device)
        dets = processor.post_process_object_detection(out, threshold=0.0, target_sizes=sizes, top_k=100)
        for lab, d in zip(batch["labels"], dets):
            for s, c, bx in zip(d["scores"].tolist(), d["labels"].tolist(), d["boxes"].tolist()):
                x0, y0, x1, y1 = bx
                results.append({"image_id": int(lab["image_id"]), "category_id": int(c) + 1,
                                "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)})
        n_img += len(dets)
    if device.type == "cuda":
        torch.cuda.synchronize()
    fps = n_img / (time.time() - t0)
    model.train()
    if save_path:
        json.dump(results, open(save_path, "w"))

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(val_json)
    img_ids = [im["id"] for im in loader.dataset.images]
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    if not results:
        return {k: 0.0 for k in names} | {"fps": fps}
    dt = gt.loadRes(results)
    E = COCOeval(gt, dt, "bbox")
    E.params.imgIds = img_ids
    E.evaluate(); E.accumulate(); E.summarize()
    metrics = {k: (float(v) * 100 if v >= 0 else float("nan")) for k, v in zip(names, E.stats)}
    prec = E.eval["precision"]                       # [IoU thr, recall, class, area, maxDets]
    for k, cid in enumerate(E.params.catIds):
        name = gt.cats[cid]["name"]
        for area_i, tag in [(0, "AP"), (1, "AP_small")]:
            p = prec[:, :, k, area_i, -1]
            metrics[f"{tag}_{name}"] = float(p[p > -1].mean()) * 100 if (p > -1).any() else float("nan")
    metrics["fps"] = fps
    return metrics


# ----------------------------------------------------------------------------- main
def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if not args.no_amp and device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    json.dump(vars(args), open(os.path.join(args.out_dir, "args.json"), "w"), indent=2)
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "",
          "| mixed precision:", amp_dtype, "| args:", vars(args), flush=True)

    processor = (DeformableDetrImageProcessor(size={"shortest_edge": 160, "longest_edge": 533}) if args.random_init  # small: CPU test only
                 else AutoImageProcessor.from_pretrained(args.model_name))
    model = build_model(args).to(device)
    install_loss(model, SizeAwareCriterion(model.config))
    print("feature levels:", model.config.num_feature_levels, "| queries:", model.config.num_queries,
          "| classes:", model.config.num_labels, "| params (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 1))

    train_ds = KittiCoco(args.train_json, args.image_dir, args.limit_train, skip_empty=True)
    val_ds = KittiCoco(args.val_json, args.image_dir, args.limit_val)
    collate = Collate(processor, args.small_weight)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers,
                          collate_fn=collate, drop_last=True, persistent_workers=args.num_workers > 0)
    val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    print(f"train images: {len(train_ds)} | val images: {len(val_ds)} | steps/epoch: {len(train_dl)}", flush=True)

    def group(n):
        if "backbone" in n:
            return "backbone"
        if "sampling_offsets" in n or "reference_points" in n:
            return "offsets"
        return "rest"
    groups = defaultdict(list)
    for n, p in model.named_parameters():
        if p.requires_grad:
            groups[group(n)].append(p)
    opt = torch.optim.AdamW([{"params": groups["rest"], "lr": args.lr},
                             {"params": groups["backbone"], "lr": args.lr_backbone},
                             {"params": groups["offsets"], "lr": args.lr * 0.1}], weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_drop, gamma=0.1)

    ckpt_path, start_epoch = os.path.join(args.out_dir, "last.pt"), 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        print(f"Resumed from {ckpt_path}: starting at epoch {start_epoch + 1}", flush=True)

    log_path = os.path.join(args.out_dir, "log.csv")
    model.train()
    for epoch in range(start_epoch, args.epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0, run_loss = time.time(), 0.0
        for step, batch in enumerate(train_dl):
            pv, pm = batch["pixel_values"].to(device), batch["pixel_mask"].to(device)
            labels = [{k: v.to(device) for k, v in l.items()} for l in batch["labels"]]
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(pixel_values=pv, pixel_mask=pm, labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss is {loss.item()} at epoch {epoch + 1} step {step}. Try --no_amp.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            run_loss += loss.item()
            if step % 50 == 0 or step == len(train_dl) - 1:
                el = time.time() - t0
                eta = el / (step + 1) * (len(train_dl) - step - 1)
                print(f"epoch {epoch + 1}/{args.epochs} step {step + 1}/{len(train_dl)} loss {loss.item():.3f} "
                      f"| {el / (step + 1):.2f} s/step | epoch ETA {eta / 60:.1f} min", flush=True)
        sched.step()
        epoch_min = (time.time() - t0) / 60
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "args": vars(args)}, ckpt_path)
        row = {"epoch": epoch + 1, "train_loss": run_loss / len(train_dl), "epoch_minutes": epoch_min,
               "peak_train_mem_GB": peak_gb}
        last = epoch + 1 == args.epochs
        if (epoch + 1) % args.eval_every == 0 or last:
            m = evaluate(model, val_dl, processor, args.val_json, device, amp_dtype,
                         save_path=os.path.join(args.out_dir, "val_predictions.json") if last else None)
            row.update(m)
            print(f"[eval epoch {epoch + 1}] AP {m['AP']:.1f} | AP_small {m['AP_small']:.1f} | AP50 {m['AP50']:.1f} "
                  f"| {m['fps']:.1f} img/s", flush=True)
            if last:
                row["params_M"] = sum(p.numel() for p in model.parameters()) / 1e6
                json.dump(row, open(os.path.join(args.out_dir, "final_metrics.json"), "w"), indent=2)
        new_file = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore", restval="")
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f"epoch {epoch + 1} done in {epoch_min:.1f} min | peak GPU mem {peak_gb:.1f} GB | checkpoint saved", flush=True)
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
