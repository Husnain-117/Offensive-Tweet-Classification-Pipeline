# 🎯 Offensive Tweet Classification Pipeline

> **Hackathon Project**: End-to-end NLP system for detecting offensive language and targeted hate speech in tweets

## 🌟 Project Overview

This project implements a state-of-the-art transformer-based classification pipeline that:
- ✅ Fetches tweets from public URLs
- ✅ Classifies offensive language
- ✅ Detects targeted hate speech
- ✅ Identifies target groups (race, gender, religion, etc.)

## 🏗️ Project Structure

```
NLP competition/
├── data/
│   ├── raw/              # Original dataset
│   ├── processed/        # Cleaned and preprocessed data
│   └── external/         # Additional data sources
├── notebooks/
│   ├── 01_EDA.ipynb                 # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb       # Data preprocessing experiments
│   └── 03_Modeling.ipynb            # Model development & training
├── src/
│   ├── data_pipeline.py    # Data loading and preprocessing
│   ├── model.py            # Model architecture
│   ├── train.py            # Training script
│   ├── inference.py        # Inference pipeline
│   └── tweet_fetcher.py    # Tweet URL fetching
├── models/
│   └── checkpoints/        # Saved model weights
├── results/
│   ├── figures/           # EDA and evaluation plots
│   └── metrics/           # Performance metrics
├── app.py                 # Streamlit web application
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Create virtual environment
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify GPU Setup
```bash
python setup_verify.py
```

### 3. Download Dataset
```bash
python scripts/download_data.py
```

### 4. Run EDA
```bash
jupyter notebook notebooks/01_EDA.ipynb
```

### 5. Train Model
```bash
python src/train.py --model roberta-base --epochs 5 --batch-size 16
```

### 6. Launch Web App
```bash
streamlit run app.py
```

## 📊 Model Architecture

- **Base Model**: RoBERTa-base (125M parameters)
- **Fine-tuning**: Multi-task learning approach
- **Tasks**: 
  1. Binary offensive classification
  2. Binary hate speech detection
  3. Multi-class target group classification

## 🎯 Performance Metrics

Results will be evaluated using:
- Accuracy
- Precision, Recall, F1-score (macro & weighted)
- Confusion matrices
- Per-class performance analysis

## 🔧 Technical Stack

- **Framework**: PyTorch + Hugging Face Transformers
- **GPU**: NVIDIA RTX 4050
- **Interface**: Streamlit
- **Tweet Fetching**: snscrape

## 👥 Team

Built for the NLP Hackathon Competition

## 📝 License

MIT License
