`Huggingface: https://huggingface.co/chinmaykamjith001/harp-1`

---
license: other
base_model: facebook/dinov3-vith16plus-pretrain-lvd1689m
library_name: pytorch
pipeline_tag: image-classification
tags: [robotics, human-robot-interaction, safety, hazard, regression]
---
# HARP-1 (Hazard-Aware Risk Predictor)

![HARP-1 vs human danger ratings](harp1_results.png)

One photo of one object in, one 0–100 score out: how risky it would be for a robot to hand that object to a person.

To my knowledge, the first open model that scores everyday objects for robot-handover risk from a single image, trained on VLM labels and evaluated against human danger ratings.

Built with DINOv3.

## Why
Robots that hand objects to people need a quick sense of which objects need extra care. A large vision-language model can judge this, but calling one for every query is slow and costly. HARP-1 distills that judgment into a small head on top of a frozen vision backbone.

## How it works
- **Backbone:** frozen DINOv3 ViT-H+/16 (~840M parameters, loaded from its own gated repo), 256 px input (long side resized, padded to a square).
- **Head:** a 1.3M-parameter MLP on the class token plus the mean patch token (`harp1_head.pt`). It also predicts five auxiliary subscores during training (sharp, heavy, fragile, hot, other), which are not used at inference.
- **Training data:** 9,923 images of single objects (8,000 ABO product photos and 1,923 Open Images crops, including dangerous and neutral objects), each scored 0–100 by Claude Haiku 5.5 (3 samples averaged). Images are not redistributed.
- **Evaluation:** against **human** ratings, not the teacher. The test set is 112 kitchen objects from HRI-Objects (Leusmann et al., CHI EA 2023), human "danger to robot" means. A separate 41-object dev set was used for calibration only. The test set was run once, after all choices were made.

## Results
| | Spearman vs humans (95% CI) | MAE |
|---|---|---|
| **HARP-1** | **0.713 (0.587–0.811)** | 11.9 raw, 10.5 calibrated |
| Teacher: Claude Haiku 5.5 (256 px) | 0.796 (0.703–0.863) | 12.5 |

HARP-1 keeps about 90% of the teacher's agreement with humans. It does not match it: the gap is borderline significant (paired bootstrap 95% CI for the difference −0.17 to −0.01). On these objects HARP-1 and Haiku agree with each other at ρ 0.86.

The optional calibration (slope 0.964, intercept 9.99, fitted on the dev objects) fixes the low average but cannot change rankings.

**Speed** (NVIDIA RTX 3500 Ada laptop GPU, bf16, end to end): 46 ms/image at batch 1, 17 ms/image at batch 32, 1.6–1.9 GB GPU memory. One Haiku call cost about $0.00014 per image in our labeling run; CPU speed is not measured.

## Limitations
- **Image only.** It can't see state, contents or context. Objects that are dangerous for non-visual reasons (matches, forks, saucepans) are rated too low. Haiku misses the same ones.
- **Weak top end.** For objects humans rate 60 or higher, HARP-1 averages 47 against 68 for humans. The training set has few dangerous objects that aren't blades.
- Over-rates some harmless items (a dish rack, a trash can).
- Not for people or animals. Tested on kitchen objects only, and not on real robot camera images. 112 test objects means wide confidence intervals.
- It scores how people perceive danger, not a safety guarantee. Don't use it as the only safeguard.

## Use
```
pip install -r requirements.txt
hf auth login      # after accepting the DINOv3 license
python harp1.py photo.jpg      # or: python harp1.py --loop
```
Use bf16 or fp32 (fp16 gives NaN on this backbone).

## Licenses
Code and head: MIT (`LICENSE`). The DINOv3 backbone is not included and is under the DINOv3 License (`licenses/LICENSE_DINOv3`); its terms include restrictions on military and weapons uses. Training images are not redistributed; credits in `licenses/ATTRIBUTION.md` (ABO CC BY 4.0, Open Images CC BY 2.0). Evaluation uses HRI-Objects (repo MIT-licensed); only aggregate results are reported.
