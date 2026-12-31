---
license: other
base_model: facebook/dinov3-vith16plus-pretrain-lvd1689m
library_name: pytorch
pipeline_tag: image-classification
tags: [robotics, human-robot-interaction, safety, hazard, regression]
---
# HARP-1 (Hazard-Aware Risk Predictor)  — DRAFT

Backbone ~840M parameters (frozen DINOv3) plus a 1.3M-parameter head. A smaller HARP-1 Lite is planned.

**One photo of one object in, one 0–100 risk score out:** how risky it would be for a robot to hand that object to a person.

To my knowledge, the first open model that scores everyday objects for robot-handover risk from a single image, trained on VLM labels and evaluated against human danger ratings.

Built with DINOv3.

## What it is
- Frozen DINOv3 ViT-H+/16 (840M, not included; loaded from its own gated repo) at 256 px, plus a small trained head (1.3M parameters, `harp1_head.pt`, 5 MB) on [class token, mean patch token].
- Trained on 9,923 images, each scored by Claude Haiku 5.5 (3 samples averaged, plus five auxiliary subscores used only during training). The student imitates the teacher; it is judged against **human** ratings, not the teacher.

## Results (HRI-Objects, 112 held-out kitchen objects, human "danger to robot" means; test set run once)
| | Spearman ρ vs humans (95% CI) | MAE |
|---|---|---|
| **HARP-1** | **0.713 (0.587–0.811)** | 11.9 raw / 10.5 after a line fitted on 41 separate dev objects |
| Teacher: Claude Haiku 5.5 (256 px) | 0.796 (0.703–0.863) | 12.5 |

HARP-1 keeps about 90% of the teacher's agreement with humans. The gap is borderline significant (paired bootstrap 95% CI −0.17 to −0.01), so it is **not** "matching" Haiku. It agrees with Haiku at ρ 0.86 on these objects.

By human-rated danger (calibrated MAE): 0–19: 9.7 (n=36) · 20–39: 6.0 (n=36) · 40–59: 12.2 (n=26) · 60–100: 20.9 (n=14).

## Speed and cost
Measured on one laptop GPU (NVIDIA RTX 3500 Ada, 12 GB, Windows, bf16, 256 px input), end to end: load image, pad, backbone, head, score.

| batch | ms per image | images per second | peak GPU memory |
|---|---|---|---|
| 1 | 45.9 (p95 77.3) | 21.8 | 1.6 GB |
| 32 | 17.1 (p95 17.4) | 58.4 | 1.9 GB |

For comparison, one Claude Haiku 5.5 call on a 256 px image cost about $0.00014 in the labeling run (token cost; API latency not measured). At 58 images/s, 1 million images take about 4.8 hours on this GPU, versus about $140 in Haiku calls. CPU speed has not been measured. The model needs an 840M-parameter backbone, so it is not tiny; a smaller Lite version is planned.

## Limitations (read these)
- **Image-only.** It cannot see state, contents, grip or context. Matchbox (humans 85, HARP-1 ~24), forks, saucepan and mortar-and-pestle are rated far lower than people rate them, because the danger comes from fire, heat or use, not the look. Haiku misses the same objects.
- **Weak top end.** It compresses high-risk scores (human 60+ → predicted ~47 on average). Training data has few dangerous objects that are not blades.
- Over-rates some harmless items (dish rack, trash can, spatula).
- Not for people or animals: scores on them are meaningless.
- Evaluated on kitchen objects only; not tested on real robot camera frames.
- 112 test objects: confidence intervals are wide.

## Use
```
pip install -r requirements.txt
hf auth login        # after accepting the DINOv3 license
python harp1.py photo.jpg
```
Raw score is the model output; the script also prints an optional straight-line correction (slope 0.964, intercept 9.99, fitted on 41 dev objects) that fixes the low average but cannot change rankings. Use bf16 or fp32 — fp16 produces NaN on this backbone.

## Data and licenses
- **Code and trained head:** MIT (`LICENSE`).
- **Backbone:** DINOv3 is not included. It is downloaded separately and governed by the DINOv3 License (`licenses/LICENSE_DINOv3`), including its restrictions on military and weapons uses and its requirement to acknowledge DINO Materials in publications. Built with DINOv3.
- **Training images:** not redistributed. 8,000 ABO images (CC BY 4.0) and 1,923 Open Images crops (CC BY 2.0); credits in `licenses/ATTRIBUTION.md`. Images under NC/ND licenses were excluded.
- **Labels:** produced by Claude Haiku 5.5; subject to Anthropic's terms.
- **Evaluation:** HRI-Objects (Leusmann et al., CHI EA 2023). Only aggregate numbers are reported here. TODO: confirm dataset license with the authors before quoting per-object values.
