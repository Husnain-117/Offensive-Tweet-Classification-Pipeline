# 🚀 Quick Start Guide

## Option 1: Automated Setup (Recommended)

Simply run the setup script:
```powershell
.\setup.bat
```

This will:
1. Create virtual environment
2. Install PyTorch with CUDA
3. Install all dependencies
4. Verify GPU setup

## Option 2: Manual Setup

### Step-by-Step:

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate

# 2. Install PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. Install dependencies
pip install -r requirements.txt
pip install gdown

# 4. Verify GPU
python setup_verify.py

# 5. Download dataset
python scripts\download_data.py
```

## Next: Start Your Journey!

### Phase 1: ✅ COMPLETE
- ✅ Project structure created
- ✅ Environment configured
- ⏳ Dataset download (run: `python scripts\download_data.py`)

### Phase 2: Exploratory Data Analysis
```powershell
jupyter notebook notebooks\01_EDA.ipynb
```

### Phase 3: Build & Train Model
```powershell
python src\train.py
```

### Phase 4: Web Demo
```powershell
streamlit run app.py
```

---

## 📂 Project Structure Created

```
NLP competition/
├── 📊 data/              # Dataset storage
├── 📓 notebooks/         # Jupyter notebooks (EDA ready!)
├── 🎯 src/              # Source code
├── 🤖 models/           # Model checkpoints
├── 📈 results/          # Figures & metrics
├── 🔧 scripts/          # Utility scripts
├── ⚙️ config.py         # Central configuration
├── 🛠️ setup_verify.py   # GPU verification
└── 📝 README.md         # Full documentation
```

## 🎯 Your Competitive Advantages

1. **Professional Structure** - Clean, organized codebase
2. **Modern Tech Stack** - RoBERTa transformers + RTX 4050
3. **Automated Pipeline** - From tweet URL to classification
4. **Beautiful Visualizations** - Impressive EDA dashboards
5. **Live Demo** - Streamlit web interface

---

**You're all set to dominate this hackathon! 🏆**
