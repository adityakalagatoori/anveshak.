"""Builds Anveshak_Methodology.pptx (7 slides). Re-run after filling RESULTS below with real numbers."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

RESULTS = "TODO: fill with real Round-1 val numbers (mAP_K, U-F1, OE) from train log / score_csv.py"
TEAM = "TODO: member name - role (modelling / data & eval / Round-2 ops / presentation)"
SLIDES = [
 ("Anveshak: Open-World Detection for Remote Sensing", ["One detector, one lineage: Set A -> Set B -> Round 2", "From random init. No pretrained / open-vocabulary models", "Team: TODO"]),
 ("1. Problem understanding", [
   "Unknown: unlabelled objects are in EVERY training image -> 'background' labels are partly wrong (positive-unlabelled)",
   "Forgetting: new rounds label only new classes; old-class objects reappear UNLABELLED -> naive fine-tuning teaches 'old = background'",
   "Metric trap: unknown boxes that overlap known ones delete known predictions (conflict rule) -> flooding hurts mAP_K",
   "OE-Score = harmonic mean of mAP_K and U-F1 -> neither can be sacrificed"]),
 ("2. Methodology: architecture", [
   "Scratch-friendly C2f + GroupNorm backbone, PAN-FPN with stride-4 (P2) level for small objects; 1M-12M params",
   "Anchor-free decoupled head, TAL assignment, quality-focal + GIoU; EMA weights shipped",
   "Fixed simplex-ETF cosine classifier with 64 RESERVED slots: later classes activate slots -> architecture never changes, old class vectors never move",
   "Class-agnostic objectness branch: unknown score = objectness x (1 - max known prob)"]),
 ("3. Methodology: unknowns & no-forgetting", [
   "Pseudo-unknown mining: persistent high-objectness, low-class-score boxes not overlapping labelled objects become objectness positives; high-objectness negatives are down-weighted (ignore band)",
   "Conformal unknown threshold: split-conformal quantile of the unknown score on KNOWN objects -> guarantee that <= alpha of known objects are flagged unknown (no unknown labels needed)",
   "Frozen-teacher pseudo-labels (ERD/SID style) restore missing old-class labels; response + feature distillation; replay buffer of old-class images; low backbone LR",
   "Flood protection: unknown scores damped by overlapping confident known boxes"]),
 ("4. First implementation & results", [RESULTS, "Faithful scorer (VOC all-point AP, conflict rule) + unit tests", "Checkpoint reproduces CSV (CPU fp32, deterministic decode, flip-TTA)", "Ablation to add: no-mining / no-teacher / no-replay"]),
 ("5. Plan for Round 2", [
   "Continue from VERIFIED R1 checkpoint: activate 10 new slots, same code path (one command, rehearsed)",
   "Backbone LR x0.05, repeat-factor sampling + copy-paste for few-shot classes",
   "Teacher pseudo-labels for base + Set-B classes; unlabelled unknowns kept out of the background term",
   "Re-run conformal calibration on held-out split; time budget ~45 min; fallback: head-only fine-tune"]),
 ("6. Team & roles", [TEAM]),
]
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
for title, bullets in SLIDES:
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(32)
    tb = s.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(12.1), Inches(5.5)).text_frame
    tb.word_wrap = True
    for i, b in enumerate(bullets):
        p = tb.paragraphs[0] if i == 0 else tb.add_paragraph()
        p.text = "• " + b; p.font.size = Pt(20); p.space_after = Pt(12)
prs.save("Anveshak_Methodology.pptx"); print("saved", len(SLIDES), "slides")
