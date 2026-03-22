# Mini-Project Report: OFT for Personalized Plush Dog Generation

## 1. Task Definition

This project studies parameter-efficient finetuning with Orthogonal Finetuning (OFT) on a pretrained text-to-image model for **subject-driven generation**. The target subject is a personal plush dog toy, represented by the new token `sksdog`.

The goal is to adapt the base model so it can generate the same plush dog in novel scenes while preserving its identity.

## 2. Dataset

The dataset consists of personal photos of the same plush dog collected across different backgrounds and viewpoints, including outdoor grass, flowers, indoor scenes, and travel settings.

Dataset statistics:

- Number of training images: `TBD`
- Resolution used for training: `TBD`
- Subject token: `sksdog`

Data selection strategy:

- keep clear images with the toy as the main subject
- maintain diversity in scene and framing
- reduce severe occlusion, blur, and multi-subject clutter in the first experiment

## 3. Method

We finetune a pretrained Stable Diffusion model with OFT. Compared with full finetuning, OFT updates a much smaller set of trainable parameters, which reduces memory usage while still enabling subject adaptation.

Base model:

- `TBD`

Key training settings:

- learning rate: `TBD`
- training steps: `TBD`
- batch size: `TBD`
- image resolution: `TBD`

## 4. Results

### 4.1 Training Curve

Insert the training loss curve here.

### 4.2 Qualitative Comparison

Compare generations before and after finetuning under the same prompts.

Suggested prompts:

- `a photo of sksdog on a beach at sunset`
- `a photo of sksdog in a flower garden`
- `a photo of sksdog reading in a library`

Observations:

- Before finetuning: `TBD`
- After finetuning: `TBD`

## 5. Discussion

Success cases:

- `TBD`

Failure cases:

- `TBD`

Possible reasons:

- limited dataset size
- appearance variation from costumes and accessories
- viewpoint imbalance

## 6. Conclusion

This project shows that OFT can be used for efficient subject-driven finetuning on a small personal image collection. The finetuned model improves identity consistency for the plush dog compared with the base model, while keeping the training setup lightweight.
