# Offensive Tweet Classification - Environment Setup Guide

## 🚀 Quick Setup (Windows)

### Step 1: Create Virtual Environment
```powershell
# Navigate to project directory
cd "d:\Hackathon\NLP competition"

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate
```

### Step 2: Install PyTorch with CUDA Support (for RTX 4050)
```powershell
# Install PyTorch with CUDA 11.8 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 3: Install Other Dependencies
```powershell
# Install all other requirements
pip install -r requirements.txt

# Install gdown for dataset download
pip install gdown
```

### Step 4: Verify GPU Setup
```powershell
# Run verification script
python setup_verify.py
```

You should see output confirming:
- ✅ CUDA is available
- ✅ RTX 4050 is detected
- ✅ All libraries are installed

### Step 5: Download Dataset
```powershell
# Download competition dataset
python scripts/download_data.py
```

## 📦 What Gets Installed

### Deep Learning (GPU-accelerated)
- **PyTorch**: Deep learning framework
- **Transformers**: Hugging Face model library
- **Accelerate**: Training optimization

### NLP & Data Processing
- **pandas, numpy**: Data manipulation
- **scikit-learn**: ML utilities
- **nltk**: Text processing
- **emoji**: Emoji handling

### Visualization
- **matplotlib, seaborn, plotly**: Charts and graphs
- **wordcloud**: Text visualization

### Tweet Fetching
- **snscrape**: Twitter scraping (no API key needed)
- **tweepy**: Twitter API (backup)

### Web Interface
- **Streamlit**: Web app framework
- **Gradio**: ML demo interface

## ⚡ Performance Tips

### For RTX 4050 (6GB VRAM):
- ✅ Batch size: 16-32
- ✅ Mixed precision (fp16): Enabled
- ✅ Gradient accumulation: 2 steps
- ✅ Model: RoBERTa-base or DistilBERT

### Memory Saving:
```python
# In training script
training_args = TrainingArguments(
    fp16=True,  # Mixed precision
    gradient_accumulation_steps=2,
    per_device_train_batch_size=16,
)
```

## 🔧 Troubleshooting

### CUDA Not Found?
1. Check NVIDIA drivers: `nvidia-smi`
2. Reinstall PyTorch with CUDA:
   ```powershell
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

### Out of Memory Error?
- Reduce batch size: `batch_size=8`
- Enable gradient checkpointing
- Use DistilBERT instead of RoBERTa

### Dataset Download Fails?
Manual download:
1. Visit: https://drive.google.com/file/d/1e28vqTHuKQFhux7YAtVcbXTEmJhkE4B4/view
2. Download file
3. Place in `data/raw/` folder
4. Extract if ZIP

## ✅ Verification Checklist

- [ ] Virtual environment activated
- [ ] PyTorch with CUDA installed
- [ ] GPU detected by PyTorch
- [ ] All requirements installed
- [ ] Dataset downloaded
- [ ] Project structure created

## 🎯 Next Steps

After setup is complete:
1. **EDA**: Open `notebooks/01_EDA.ipynb`
2. **Explore**: Load and analyze the dataset
3. **Preprocess**: Design preprocessing pipeline
4. **Train**: Start model training

---

**Ready to dominate this hackathon!** 🚀
