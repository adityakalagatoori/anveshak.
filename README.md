# Anveshak: Open-World Object Detection for Remote Sensing

This project is a detector for aerial and satellite images. It finds objects, and it also says "unknown" when it sees
something it was not taught. It learns new object types in stages, without forgetting the old ones.

## The task in short
- Train one detector from scratch. No pretrained weights are used.
- Round 1: learn 30 known classes (Set A), then 10 more from a few examples (Set B).
- Flag unknown objects instead of forcing them into a known class.
- Round 2: learn 10 more classes from a few examples, starting from the Round 1 model.
- The score is the OE-Score: it combines how well known classes are found (mAP_K) with how well unknowns are found (U-F1).

## Status (honest summary)
- The pipeline works end to end on the official data: training, checkpoint, prediction CSV format, and scoring.
- The current model is weak. On held-out Set A tiles it scores mAP_K 0.045 and U-F1 0.0.
- Set B and Round 2 have not been run on the real data yet.
- See `docs/PROGRESS.md` for the full log of experiments.

## Files
| File | What it does |
|---|---|
| `prep_round1.py` | Converts the official labels into CSV files and class lists |
| `build_cache.py` | Decodes the image tiles once into a fast memory-mapped cache |
| `dataset.py` | Loads training crops and evaluation tiles, with augmentation |
| `model_owod.py` | The detector: backbone, neck, and the head that also scores "unknown" |
| `losses_owod_fscil.py` | Training losses, pseudo-labels for unknowns, and distillation |
| `engine.py` | Shared helpers: EMA, evaluation, teacher pseudo-labels, unknown-threshold calibration |
| `train_round1.py` | Trains every stage (Set A, Set B, Round 2) |
| `finalize_stage.py` | Finishes a stage from its last saved epoch |
| `infer_and_verify.py` | Writes the prediction CSV and checks that a checkpoint reproduces it |
| `metrics_oe_score.py` | The OE-Score, written to the competition rules |
| `score_csv.py` | Scores a prediction CSV against ground truth |
| `test_metrics.py` | Unit tests for the scorer |
| `build_ppt.py` | Builds the methodology slides |
| `round1_*.yaml`, `round2_template.yaml` | Settings for each stage |
| `models/r1_ckpt_after_set_a.pt` | The Set A checkpoint (weak, kept for reference) |
| `logs/` | Training and test logs |

Other files: `app.py` is an older dashboard from the original repository. `prep_yolo.py` and `train_yolo_scratch.py`
were used for a comparison with an Ultralytics model that was too slow on our hardware. `diag_*.py` are the checks
used to find out why the scores were low.

## How to run
1. Install the packages: `pip install -r requirements.txt` (PyTorch with CUDA is needed for training).
2. Put the official Round 1 data in `data/round1/round1/` (not included here).
3. Convert the labels: `python prep_round1.py`
4. Build the image cache: `python build_cache.py`
5. Train Set A:
   `python train_round1.py --config round1_set_a.yaml --classes-file data/prepared/classes_A.txt --images-dir data/round1/round1/dataset_A/images --annotations-csv data/prepared/dataset_A.csv --cache-npy data/cache/A.npy --device cuda`
6. Run the unit tests for the scorer: `python test_metrics.py`

## Notes
- The official data, the image cache, and the external code are not included, because they are not ours to share.
- Model weights and predictions must not be shared publicly during the competition. Keep this repository private.
