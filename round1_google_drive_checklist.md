# Anveshak Round 1 Submission Checklist (Team Leader Only)

Place these deliverables inside **one Google Drive folder** (`Anyone with the link can view`, do not publish the link publicly) before the deadline:
- [ ] **Predictions CSV** (`image_id,class_name,score,xmin,ymin,xmax,ymax`, UTF-8, `<= 1000` rows/image, no duplicates) generated from the final Round 1 checkpoint on Round 1 test images
- [ ] **Official Validator Pass:** Verified with `validate_predictions.py` via `validate_wrapper.py`
- [ ] **Checkpoint Reproduction Pass:** Re-running checkpoint inference on Round 1 test images reproduces the submitted CSV within tolerance
- [ ] **Round 1 Checkpoint:** Model weights + config after Dataset A then Dataset B in a single lineage (trained from random init, no pretrained weights or open-vocabulary detector)
- [ ] **Code + README:** Training and inference code with `README.md`
- [ ] **Methodology PPT:** Covers problem understanding (unknowns & forgetting), methodology, first implementation & results, incremental learning plan, and team members & roles
