This repo contains my CS224N-style project exploring fine-tuning BERT for multi-class emotion recognition (GoEmotions).

## Method
- Model: `bert-base-uncased` (Hugging Face)
- Tricks: warmup schedule, gradient clipping, mixed precision
- Metrics: macro F1, accuracy

## Structure
src/ # training/inference code
data/ # (placeholder) instructions to get data
notebooks/ # EDA & ablations (optional)
results/ # curves & metrics

## Quickstart
```bash
pip install -r requirements.txt
python src/train.py --epochs 3 --batch 16
python src/eval.py --checkpoint results/ckpt.pt

## Dataset

We use GoEmotions (not included). See data/README.md for how to download.

Results (sample)
Model	Macro F1	Acc.
BERT-base	0.74	77.5%
