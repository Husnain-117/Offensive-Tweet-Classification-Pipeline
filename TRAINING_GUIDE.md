# 🚀 Quick Start Training Guide

##  Step-by-Step Instructions

### ✅ Prerequisites (Completed)
- ✅ Dataset downloaded and preprocessed
- ✅ Model architecture created
- ✅ Training script ready

### 🏃 Start Training

**Option A: Quick Training (3 epochs, ~30-45 min on CPU)**
```powershell
python src\train.py --epochs 3 --batch-size 16
```

**Option B: Full Training (5 epochs, better performance)**
```powershell
python src\train.py --epochs 5 --batch-size 16
```

**Option C: Fast Test (1 epoch, verify everything works)**
```powershell
python src\train.py --epochs 1 --batch-size 8
```

### 📊 Training Output

You'll see:
- Progress bars for each epoch
- Training/Validation loss and F1 scores
- Best model saved automatically
- Confusion matrix generated
- Classification report with per-class metrics

### 📁 Expected Outputs

After training completes:
```
models/checkpoints/best_model.pt              # Trained model
results/metrics/classification_report.txt     # Detailed metrics
results/figures/confusion_matrix.png          # Visual confusion matrix
```

### 🧪 Test the Model

After training, test predictions:
```powershell
python src\inference.py --text "This tweet is amazing!"
```

Or interactive mode:
```powershell
python src\inference.py
```

### ⚡ Performance Expectations

**CPU Training (your setup)**:
- 1 epoch: ~10-15 minutes
- 3 epochs: ~30-45 minutes
- 5 epochs: ~50-75 minutes

**Expected Accuracy**:
- Overall: 80-85%
- Offensive class: 85-90% F1
- Clean class: 70-80% F1
- Hate speech: 50-65% F1 (challenging due to rarity)

### 🎯 Next Steps After Training

1. **Evaluate Results**: Check `results/metrics/classification_report.txt`
2. **Test Predictions**: Use `src/inference.py` to classify tweets
3. **Deploy Web App**: Run `streamlit run app.py` (we'll create this next!)

---

**Tip**: Start with 1 epoch to verify everything works, then run full training!
