# AI Content Detector 🤖🔍

A complete machine learning system that detects whether text or images are **AI-generated** or **human-created**. Built with PyTorch, RoBERTa, EfficientNet, and Flask.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 🎯 Features

### Text Detection
- **RoBERTa-based Transformer Model** for semantic analysis
- **Stylometric Feature Extraction**: perplexity, burstiness, vocabulary richness
- **Suspicious Text Highlighting** with per-word suspicion scores
- Confidence percentage with probability breakdown

### Image Detection
- **EfficientNet-B0** for visual pattern recognition
- **Frequency Domain Analysis** (FFT-based GAN fingerprint detection)
- **Noise Consistency Analysis** for detecting synthetic artifacts
- **Grad-CAM Heatmaps** showing which regions triggered detection

### Web Interface
- Modern dark-mode UI with glassmorphism design
- Real-time text analysis with character counting
- Drag & drop image upload
- Interactive result visualization

---

## 📁 Project Structure

```
ml project/
├── app.py                          # Main entry point
├── config.py                       # All configuration & hyperparameters
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── backend/                        # Flask API & ML models
│   ├── __init__.py
│   ├── app.py                      # Flask routes & endpoints
│   ├── text_detector.py            # RoBERTa text detection model
│   ├── image_detector.py           # EfficientNet image detection model
│   └── utils.py                    # Feature extraction utilities
│
├── frontend/                       # Web UI
│   ├── index.html                  # Main page
│   ├── style.css                   # Premium dark theme styles
│   └── script.js                   # API interaction & UI logic
│
├── training/                       # Model training pipelines
│   ├── __init__.py
│   ├── train_text_model.py         # Text model training script
│   └── train_image_model.py        # Image model training script
│
├── evaluation/                     # Evaluation & visualization
│   └── evaluate.py                 # Metrics & plots generation
│
├── data/                           # Datasets (not included in repo)
│   ├── text/                       # Text training data (CSV)
│   └── images/                     # Image training data
│       ├── real/                   # Real photographs
│       └── ai_generated/           # AI-generated images
│
├── models/                         # Saved model weights
│   ├── text_detector.pt            # (generated after training)
│   └── image_detector.pt           # (generated after training)
│
└── notebooks/                      # Jupyter notebooks for EDA
```

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- (Optional) NVIDIA GPU with CUDA for faster training

### 2. Installation

```bash
# Clone or navigate to the project directory
cd "ml project"

# Create a virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (required for text features)
python -c "import nltk; nltk.download('punkt')"
```

### 3. Train the Models

```bash
# Train text detection model
python training/train_text_model.py

# Train image detection model
python training/train_image_model.py
```

> **Note:** The training scripts generate sample data if no real dataset is found. For production use, download real datasets (see [Datasets](#-datasets) section).

### 4. Run the Application

```bash
python app.py
```

Open your browser and go to: **http://localhost:5000**

---

## 📡 API Endpoints

### `POST /predict-text`

Analyze text for AI generation.

**Request:**
```json
{
    "text": "Your text to analyze..."
}
```

**Response:**
```json
{
    "success": true,
    "prediction": "AI-Generated",
    "confidence": 0.92,
    "probabilities": {
        "Human-Written": 0.08,
        "AI-Generated": 0.92
    },
    "features": {
        "char_entropy": 4.12,
        "word_entropy": 8.56,
        "burstiness_score": 0.34,
        "vocabulary_richness": 0.67,
        "avg_word_length": 5.2,
        ...
    },
    "highlighted_text": [
        {"text": "The", "score": 0.82, "suspicious": true},
        {"text": "concept", "score": 0.45, "suspicious": false},
        ...
    ]
}
```

### `POST /predict-image`

Analyze an uploaded image.

**Request:** `multipart/form-data` with `image` field

**Response:**
```json
{
    "success": true,
    "prediction": "AI-Generated",
    "confidence": 0.87,
    "probabilities": {
        "Real Image": 0.13,
        "AI-Generated": 0.87
    },
    "features": {
        "spectral_centroid_x": 0.50,
        "high_freq_ratio": 0.43,
        "noise_variance": 125.6,
        "noise_consistency": 0.34
    },
    "heatmap": "base64-encoded-png..."
}
```

### `GET /health`

Health check endpoint.

---

## 📊 Datasets

### Recommended Text Datasets
| Dataset | Description | Link |
|---------|-------------|------|
| HC3 | Human ChatGPT Comparison Corpus | [HuggingFace](https://huggingface.co/datasets/Hello-SimpleAI/HC3) |
| AI vs Human Text | Kaggle dataset | [Kaggle](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text) |
| GPT-2 Output Dataset | OpenAI's dataset | [GitHub](https://github.com/openai/gpt-2-output-dataset) |

### Recommended Image Datasets
| Dataset | Description | Link |
|---------|-------------|------|
| CIFAKE | Real vs AI-generated images | [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) |
| GenImage | Multi-generator dataset | [GitHub](https://github.com/GenImage-Dataset/GenImage) |
| DiffusionDB | Stable Diffusion outputs | [HuggingFace](https://huggingface.co/datasets/poloclub/diffusiondb) |

### Using Custom Data

**Text data** should be a CSV file at `data/text/training_data.csv`:
```csv
text,label
"This is human-written text...",0
"This was generated by AI...",1
```

**Image data** should be organized:
```
data/images/
├── real/          # Real photos (label=0)
└── ai_generated/  # AI images (label=1)
```

---

## 🧠 Model Architecture

### Text Detector: Hybrid RoBERTa + Stylometric Features

```
Input Text
    │
    ├──▶ RoBERTa Tokenizer ──▶ RoBERTa Encoder (768-dim)
    │                                     │
    │                              Attention Pooling
    │                                     │
    └──▶ Feature Extractor ─────────▶ Concatenate (776-dim)
          • Perplexity                    │
          • Burstiness               Dense Layers
          • Vocabulary Richness           │
          • Word Length Stats        Classification
          • Punctuation Ratio             │
          • Sentence Patterns      ▼ [Human / AI]
```

### Image Detector: EfficientNet-B0

```
Input Image (224×224×3)
    │
    ├──▶ EfficientNet-B0 Backbone ──▶ Feature Extraction
    │                                        │
    │                                  Custom Classifier
    │                                        │
    └──▶ Frequency Analysis ────────▶ Classification
          • FFT Spectrum                     │
          • Noise Patterns            ▼ [Real / AI]
          • Spectral Flatness
```

---

## 📈 Evaluation Metrics

After training, run the evaluation script:

```bash
python evaluation/evaluate.py
```

This generates:
- **Accuracy, Precision, Recall, F1-Score** for both models
- **Confusion Matrix** visualizations
- **Training History** plots (loss, accuracy, F1 over epochs)
- **Model Comparison** charts

All visualizations are saved to `models/evaluation/`.

---

## 🚀 Deployment

### Option 1: Streamlit (Easiest)

```bash
pip install streamlit
# Convert app.py to streamlit format
streamlit run app_streamlit.py
```

### Option 2: Render

1. Create a `Procfile`:
   ```
   web: python app.py
   ```
2. Push to GitHub
3. Connect to [Render](https://render.com) and deploy

### Option 3: HuggingFace Spaces

1. Create a new Space on [HuggingFace](https://huggingface.co/spaces)
2. Upload project files
3. The app will auto-deploy

### Option 4: AWS / Docker

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```

```bash
docker build -t ai-detector .
docker run -p 5000:5000 ai-detector
```

---

## 🔧 Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `TEXT_CONFIG.model_name` | `roberta-base` | Pre-trained text model |
| `TEXT_CONFIG.max_length` | `512` | Max token length |
| `TEXT_CONFIG.batch_size` | `16` | Training batch size |
| `TEXT_CONFIG.learning_rate` | `2e-5` | Learning rate |
| `TEXT_CONFIG.num_epochs` | `5` | Training epochs |
| `IMAGE_CONFIG.model_name` | `efficientnet_b0` | Pre-trained image model |
| `IMAGE_CONFIG.image_size` | `224` | Input image dimensions |
| `IMAGE_CONFIG.batch_size` | `32` | Training batch size |
| `SERVER_CONFIG.port` | `5000` | Server port |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit changes: `git commit -am 'Add my feature'`
4. Push to branch: `git push origin feature/my-feature`
5. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License.

---

## 💡 Key Concepts Explained

### Perplexity
Measures how "predictable" text is. AI text tends to have **lower perplexity** because AI models generate the most statistically likely next word.

### Burstiness
Measures variation in sentence length. Human writers naturally vary sentence length (**high burstiness**), while AI tends to produce uniform lengths (**low burstiness**).

### Stylometric Features
Writing style fingerprints: vocabulary richness, word length distribution, punctuation patterns. Different writers (human vs AI) have distinct stylometric profiles.

### GAN Fingerprints
AI image generators (GANs, Diffusion models) leave invisible artifacts in the frequency domain that can be detected through FFT analysis.

### Grad-CAM
Gradient-weighted Class Activation Mapping visualizes which image regions most influenced the model's decision, providing **explainability**.
