# Saved Models

Trained model weights are saved here after running the training scripts:

- `text_detector.pt` — RoBERTa-based text detector
- `image_detector.pt` — EfficientNet-based image detector
- `evaluation/` — Evaluation visualizations and metrics

## Training Commands

```bash
# Train text model
python training/train_text_model.py

# Train image model  
python training/train_image_model.py

# Run evaluation
python evaluation/evaluate.py
```
