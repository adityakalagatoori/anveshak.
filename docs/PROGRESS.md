# Anveshak autonomous improvement loop: progress log

## Rules the loop must follow
- Official data only: `data/round1/round1/` (converted to `data/prepared/`, `data/cache/`). No synthetic data.
- No pretrained weights of any kind (ImageNet, COCO, Objects365 checkpoints, etc.). Ultralytics AMP check and any
  `yolo*.pt` downloads are forbidden.
- No open-vocabulary models.
- No copyleft (AGPL / GPL) code in anything that could be submitted. Ultralytics and LEAF-YOLO are local
  comparisons only until the organisers answer the licence question.
- Do not submit, upload or publish anything. Do not delete the cache, official data, or the zip.
- Every experiment writes its own log and checkpoint under `outputs/`. Never overwrite a checkpoint that is marked best.

## Current state (2026-11-22 04:31)
- Our detector (`train_round1.py`, `dataset.py`, `model_owod.py`, `losses_owod_fscil.py`) with the speed fixes:
  channels-last, background batch prefetch, pinned memory, AMP, gradient accumulation, native-scale augmentation.
- Full 20-epoch Set A run in progress: `outputs/logs/setA_speedfix.log`.
  It writes `outputs/checkpoints/r1_ckpt_after_set_a.pt` on finish, with held-out mAP_K, U-F1 and OE-Score in the log.
- Earlier held-out result (epoch-10 weights of an older run): mAP_K 0.050, U-F1 0.0. This is the number to beat.
- Ultralytics YOLO26-P2 scratch: slower and OOM at 1024 px on this GPU. Parked.

## Loop plan
1. Read `outputs/logs/setA_speedfix.log`; record epoch timings, losses, held-out metrics in this file.
2. If Set A is healthy: run Set B (`round1_set_b.yaml`) from the verified Set A checkpoint, then score retention.
3. If Set A is weak: change one thing at a time (augmentation strength, sampling threshold `rfs_t`, schedule length,
   unknown threshold), rerun, and compare against the held-out mAP_K.
4. Stop and ask the user before: spending more than about 6 GPU-hours on one experiment, changing the architecture
   family, or anything touching licences or submission.

## Results log
- 04:42 Set A (speed-fix run): epochs 1-3 done, ~515 s/epoch, no errors. Loss 16.3 -> 6.1 -> 5.0.
- 07:38 Set A FINISHED (20 epochs, ~3 h). Held-out 965 tiles: mAP_K 0.045, U-F1 0.0, OE 0.0. Final loss 3.09.
  No real improvement over the earlier run (mAP_K 0.050). Checkpoint: outputs/checkpoints/r1_ckpt_after_set_a.pt.
- 07:45 Diagnostics (read-only, scripts diag_train_eval.py and diag_overlap.py):
  * Training tiles also score mAP_K 0.058, so the model is not generalising poorly; it is weak overall.
  * Top-200 predictions per tile: median best IoU 0.55, 55% reach IoU >= 0.5; class agrees with the overlapping GT 94%.
    So boxes and classes are reasonable; the weakness is recall and ranking across ~80 dense objects per tile.
  * Set B NOT started (it builds on this checkpoint, which is weak).
- Loop STOPPED here: next step needs a user decision (keep improving this architecture vs switch candidate).
