# 📊 Dataset Summary - NLP Competition

## ✅ Dataset Successfully Downloaded!

### 📁 File Information
- **Location**: `data/raw/dataset.csv`
- **Size**: 2.43 MB
- **Format**: CSV (Comma-Separated Values)

### 📊 Dataset Statistics
- **Total Tweets**: 24,783
- **Total Columns**: 7

### 📑 Column Description

| Column | Type | Description |
|--------|------|-------------|
| `Unnamed: 0` | int64 | Index column |
| `count` | int64 | Number of annotations per tweet |
| `hate_speech` | int64 | Count of annotators who marked as hate speech |
| `offensive_language` | int64 | Count of annotators who marked as offensive |
| `neither` | int64 | Count of annotators who marked as neither |
| `class` | int64 | Final classification (0=hate speech, 1=offensive, 2=neither) |
| `tweet` | object | The actual tweet text |

### 🎯 Classification Breakdown

The dataset uses a **voting system** from multiple annotators:
- **Class 0**: Hate Speech
- **Class 1**: Offensive Language (not hate speech)
- **Class 2**: Neither (clean tweets)

### 🔍 Data Quality
- ✅ **No missing values** in any column
- ✅ **All text data present**
- ✅ **Ready for analysis**

### 📊 Sample Tweets

**Example offensive tweet:**
```
!!! RT @mayasolovely: As a woman you should...
```

**Example tweet:**
```
!!!!!!!!!! RT @ShenikaRoberts: The shit you...
```

## 🚀 Next Steps

### 1. Exploratory Data Analysis (EDA)
```powershell
jupyter notebook notebooks\01_EDA.ipynb
```

**What to analyze:**
- Class distribution (check for imbalance)
- Tweet length patterns
- Common words per class
- Word clouds for visualization
- Identify toxic patterns

### 2. Key Questions to Answer
- ✅ How balanced are the classes?
- ✅ What's the average tweet length?
- ✅ What words are most common in offensive vs clean tweets?
- ✅ Are there any data quality issues?
- ✅ What preprocessing steps are needed?

### 3. Preprocessing Strategy
Based on the data:
- Keep **capitalization** (emotion indicator)
- Preserve **hashtags** (sentiment)
- Replace **URLs** and **@mentions** with tokens
- Keep **emojis** (sentiment indicators)
- Handle **punctuation** carefully (!!!)

---

**🎯 You're ready to start the EDA phase!**
