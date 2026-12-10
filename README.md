# Small-Object Detection with Deformable DETR on KITTI

EECS 442 (Computer Vision, Fall 2026) final project, University of Michigan.
Team: Varsha Venkatapathy, Jessica Xiao, Nidhi Khiantani, Weizhou Tang.

Distant pedestrians and cyclists are tiny in driving images and are often missed by transformer detectors.
We add two changes to Deformable DETR and measure their effect on **small objects (ground-truth box area < 32 × 32 px)** on KITTI:

1. **A stride-4 (1/4-resolution) feature level.** ResNet-50's C2 map is added as a fifth level of the deformable encoder
   (4 × 4 px cells instead of 8 × 8). The new level gets its own 1×1 projection and level embedding; its sampling-offset
   and attention weights are initialized by copying the 1/8 level.
2. **A size-aware loss.** Matched ground-truth boxes smaller than 32² px get weight 2 on the focal, L1 and GIoU terms
   (Hungarian matching itself is unchanged). No inference cost.

![Ablation](figures/ablation_ap_small.png)

## Results (KITTI val, mean of seeds 42 and 43)

| Model | AP_small | AP | AP50 | AP_medium | AP_large | AR_small | img/s (A40) | Peak train mem |
|---|---|---|---|---|---|---|---|---|
| Deformable DETR baseline | 41.0 ± 0.4 | 58.6 | 87.7 | 60.7 | 71.0 | 58.1 | 19.2 | 6.7 GB |
| + 1/4 level | 43.0 ± 0.7 | **59.2** | 88.2 | **61.1** | 70.3 | 58.9 | 5.2 | 23.5 GB |
| + size-aware loss | 42.3 ± 0.3 | 58.3 | 88.2 | 59.6 | **71.2** | **60.2** | 18.9 | 6.7 GB |
| + both | **43.4 ± 0.2** | 58.1 | 88.1 | 59.3 | 70.0 | 60.1 | 5.2 | 23.5 GB |

± is half the range over the two seeds. Small-object AP by class (baseline → both): Car 61.1 → 62.4, Pedestrian 23.7 → 24.9, **Cyclist 38.3 → 42.8**.

Takeaways:
- Both changes improve small-object AP in both seeds; together +2.3.
- The gains overlap: +2.0 (1/4 level) and +1.2 (loss) alone, but +2.3 together.
- The 1/4 level is 3.7× slower at inference and uses 3.5× the training memory; the loss change is free.
- With both changes, medium AP drops 1.4 and large AP 1.0.

![Trade-offs](figures/tradeoffs_size_and_cost.png)

## Setup

- **Data:** KITTI 2D object detection, 7,481 labeled images; Car, Pedestrian, Cyclist; random 80/20 split (seed 42) into 5,985 train / 1,496 val, converted to COCO format.
- **Model:** `SenseTime/deformable-detr` (ResNet-50, COCO-pretrained, Hugging Face Transformers), fine-tuned on KITTI.
- **Training:** 12 epochs, AdamW (lr 1e-4; backbone and sampling offsets 1e-5), lr ×0.1 at epoch 9, batch 2, gradient clip 0.1, bf16, one NVIDIA A40 (Great Lakes cluster). Each configuration trained with seeds 42 and 43.
- **Metric:** COCO-style AP over IoU 0.50:0.95 (`pycocotools`), with AP_small for boxes under 32² px.

## Repository layout

```
src/
  train.py            training + COCO evaluation (--quarter_level, --small_weight)
  collect_results.py  seed-42 results table
  collect_seeds.py    mean ± spread over seeds
  find_examples.py    qualitative figures: small objects found by one model, missed by another
slurm/                Great Lakes (Slurm) job + submission scripts
notebooks/            data download/conversion and first DETR experiments (Colab)
results/seed42/, results/seed43/   per-run final metrics, training logs, val predictions (gzipped)
results/results_seeds.csv, results_summary.csv   all 8 runs; mean ± spread per model
figures/              result charts and a qualitative example
report/               final report (CVPR format, PDF)
```

## Reproduce

```bash
pip install -r requirements.txt
# KITTI images -> data/image_2, COCO-format labels -> data/kitti_train.json, data/kitti_val.json
#   (see notebooks/day2_kitti_to_coco.ipynb for the conversion and split)
python src/train.py --image_dir data/image_2 --train_json data/kitti_train.json \
    --val_json data/kitti_val.json --out_dir runs/both --quarter_level --small_weight 2.0
# On Slurm: SLURM_ACCOUNT=<account> bash slurm/submit_all.sh 2
```
Flags: no flags = baseline; `--quarter_level` = + 1/4 level; `--small_weight 2.0` = + size-aware loss.
To use the saved predictions with `find_examples.py`, first `gunzip results/seed*/*/val_predictions.json.gz`.

## AI assistance

This section mirrors the AI Use Statement in our final report (`report/report_varshv_jessxili_nkhian_wztang.pdf`). A summary of our key prompts and Claude's outputs is in Appendix A of the report.

Our models were initialized from the publicly available COCO-pretrained Deformable DETR weights released by Zhu et al. (2021); these are pretrained network weights, not generative AI output. We used Claude (Anthropic) in the following ways:

* **Planning and research:** for initial project timeline/workload planning, conceptual background on DETR and Deformable DETR, guidance on setting up the KITTI data pipeline, and interpreting our experimental results.
* **Implementation and cluster scripts:** for initial coding syntax guidance on our two architectural changes (the stride-4 feature level and size-aware loss) and starter Slurm templates for Great Lakes (`run_job.sbat`, `submit_all.sh`, `submit_seed.sh`). All code was adapted, integrated, run, and debugged by the team, and all reported results come from our own training runs.
* **Editing, figures, and slides:** for editing feedback (clarity, grammar, and formatting), figure/LaTeX equation layout ideas, and presentation slide layout suggestions. The team wrote and revised all final text and speaker scripts independently and is responsible for all content.
* **Related-work references:** suggesting two related-work references (copy-paste augmentation, Kisantal et al. 2019; SAHI, Akyon et al. 2022) and their BibTeX entries, which the team verified before citing.

**Not AI-generated:** the project idea and both proposed architectural changes, the experimental design, the full integrated codebase and data pipeline, our environment-specific Slurm modifications, all training runs and numerical results, the entire presentation speaker script, and the main report text.

## Acknowledgments

KITTI images are from the KITTI Vision Benchmark Suite (Geiger et al., CVPR 2012), licensed CC BY-NC-SA 3.0.
Pretrained weights from Deformable DETR (Zhu et al., ICLR 2021) via Hugging Face.
