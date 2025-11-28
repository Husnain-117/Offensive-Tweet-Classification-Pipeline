"""
Project Configuration
Central configuration file for all project settings
"""

import os
from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).parent.absolute()

# Data Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Model Directories
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

# Results Directories
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

# Model Configuration
MODEL_CONFIG = {
    "model_name": "roberta-base",  # Can switch to "distilbert-base-uncased" for faster experiments
    "max_length": 128,  # Maximum tweet length after tokenization
    "num_labels_offensive": 2,  # Binary: offensive or not
    "num_labels_hate": 2,  # Binary: hate speech or not
    "num_labels_target": 7,  # Target groups (to be determined from dataset)
}

# Training Configuration
TRAINING_CONFIG = {
    "batch_size": 16,  # Adjust based on GPU memory (RTX 4050 has ~6GB)
    "learning_rate": 2e-5,
    "num_epochs": 5,
    "warmup_steps": 500,
    "weight_decay": 0.01,
    "gradient_accumulation_steps": 2,  # Effective batch size = 32
    "fp16": True,  # Mixed precision training for RTX 4050
    "seed": 42,
}

# Data Processing Configuration
PREPROCESSING_CONFIG = {
    "lowercase": False,  # Keep original case (CAPS can indicate emotion)
    "remove_urls": False,  # Replace with special token instead
    "remove_mentions": False,  # Replace with special token
    "remove_hashtags": False,  # Keep hashtags (they contain sentiment)
    "remove_emojis": False,  # Emojis carry important sentiment
    "url_token": "[URL]",
    "mention_token": "[MENTION]",
}

# Class Labels (to be updated after EDA)
OFFENSIVE_LABELS = {
    0: "Not Offensive",
    1: "Offensive"
}

HATE_SPEECH_LABELS = {
    0: "Not Hate Speech",
    1: "Hate Speech"
}

# Target groups (example - will be updated from dataset)
TARGET_GROUPS = {
    0: "None",
    1: "Race/Ethnicity",
    2: "Gender",
    3: "Religion",
    4: "Sexual Orientation",
    5: "Disability",
    6: "Other"
}

# Random Seed for Reproducibility
RANDOM_SEED = 42

# Device Configuration
DEVICE = "cuda"  # Will auto-fallback to CPU if CUDA not available

# Logging Configuration
LOGGING_CONFIG = {
    "log_dir": PROJECT_ROOT / "logs",
    "log_level": "INFO",
}

# Create all directories
def setup_directories():
    """Create all project directories if they don't exist"""
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXTERNAL_DATA_DIR,
        CHECKPOINTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        LOGGING_CONFIG["log_dir"],
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    
    print("✓ All project directories created successfully!")

if __name__ == "__main__":
    setup_directories()
    print(f"\n📁 Project Root: {PROJECT_ROOT}")
    print(f"📊 Data Directory: {DATA_DIR}")
    print(f"🤖 Models Directory: {MODELS_DIR}")
    print(f"📈 Results Directory: {RESULTS_DIR}")
