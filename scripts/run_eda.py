"""
Comprehensive EDA Script for NLP Competition
Analyzes the tweet dataset and generates professional visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for professional-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create results directories
FIGURES_DIR = Path("results/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def load_data():
    """Load the dataset"""
    print("=" * 60)
    print("📊 LOADING DATASET")
    print("=" * 60)
    
    df = pd.read_csv("data/raw/dataset.csv")
    print(f"✅ Dataset loaded: {len(df):,} tweets\n")
    return df

def basic_info(df):
    """Display basic dataset information"""
    print("=" * 60)
    print("📋 DATASET OVERVIEW")
    print("=" * 60)
    
    print(f"\n📏 Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\n📑 Columns:")
    for col in df.columns:
        print(f"   - {col} ({df[col].dtype})")
    
    print(f"\n🔍 Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("   ✅ No missing values!")
    else:
        print(missing[missing > 0])
    
    print(f"\n📊 Sample Data:")
    print(df.head(3))
    print()

def analyze_class_distribution(df):
    """Analyze and visualize class distribution"""
    print("=" * 60)
    print("🎯 CLASS DISTRIBUTION ANALYSIS")
    print("=" * 60)
    
    # Class mapping
    class_names = {
        0: "Hate Speech",
        1: "Offensive Language", 
        2: "Neither (Clean)"
    }
    
    # Count distribution
    class_counts = df['class'].value_counts().sort_index()
    print(f"\n📊 Tweet Classification:")
    for cls, count in class_counts.items():
        pct = (count / len(df)) * 100
        print(f"   {class_names[cls]:20s}: {count:6,} ({pct:5.2f}%)")
    
    # Check for imbalance
    max_count = class_counts.max()
    min_count = class_counts.min()
    imbalance_ratio = max_count / min_count
    
    print(f"\n⚠️  Class Imbalance Ratio: {imbalance_ratio:.2f}:1")
    if imbalance_ratio > 3:
        print("   ⚠️  HIGH IMBALANCE - Will need special handling!")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot
    colors = ['#e74c3c', '#e67e22', '#2ecc71']
    class_counts.plot(kind='bar', ax=axes[0], color=colors, edgecolor='black', linewidth=1.5)
    axes[0].set_title('Tweet Classification Distribution', fontsize=16, fontweight='bold', pad=20)
    axes[0].set_xlabel('Class', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
    axes[0].set_xticklabels([class_names[i] for i in class_counts.index], rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (idx, val) in enumerate(class_counts.items()):
        axes[0].text(i, val, f'{val:,}\n({val/len(df)*100:.1f}%)', 
                    ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Pie chart
    axes[1].pie(class_counts, labels=[class_names[i] for i in class_counts.index],
                autopct='%1.1f%%', colors=colors, startangle=90,
                textprops={'fontsize': 11, 'fontweight': 'bold'},
                explode=[0.05, 0.05, 0.05])
    axes[1].set_title('Class Proportion', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'class_distribution.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved: class_distribution.png")
    plt.close()
    
    return class_names

def analyze_text_length(df, class_names):
    """Analyze tweet length patterns"""
    print("\n" + "=" * 60)
    print("📏 TEXT LENGTH ANALYSIS")
    print("=" * 60)
    
    # Calculate lengths
    df['char_length'] = df['tweet'].str.len()
    df['word_count'] = df['tweet'].str.split().str.len()
    
    print(f"\n📊 Overall Statistics:")
    print(f"   Avg Characters: {df['char_length'].mean():.1f}")
    print(f"   Avg Words: {df['word_count'].mean():.1f}")
    print(f"   Max Characters: {df['char_length'].max()}")
    print(f"   Max Words: {df['word_count'].max()}")
    
    print(f"\n📊 By Class:")
    for cls in sorted(df['class'].unique()):
        subset = df[df['class'] == cls]
        print(f"   {class_names[cls]:20s}: "
              f"{subset['char_length'].mean():5.1f} chars, "
              f"{subset['word_count'].mean():4.1f} words")
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    colors = ['#e74c3c', '#e67e22', '#2ecc71']
    
    # Character length distribution
    for cls in sorted(df['class'].unique()):
        subset = df[df['class'] == cls]
        axes[0, 0].hist(subset['char_length'], bins=50, alpha=0.6, 
                       label=class_names[cls], color=colors[cls])
    axes[0, 0].set_title('Character Length Distribution by Class', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Character Length')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Word count distribution
    for cls in sorted(df['class'].unique()):
        subset = df[df['class'] == cls]
        axes[0, 1].hist(subset['word_count'], bins=30, alpha=0.6,
                       label=class_names[cls], color=colors[cls])
    axes[0, 1].set_title('Word Count Distribution by Class', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Word Count')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Box plot - character length
    data_char = [df[df['class'] == cls]['char_length'] for cls in sorted(df['class'].unique())]
    bp1 = axes[1, 0].boxplot(data_char, labels=[class_names[cls] for cls in sorted(df['class'].unique())],
                             patch_artist=True)
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1, 0].set_title('Character Length Box Plot', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Character Length')
    axes[1, 0].grid(alpha=0.3)
    
    # Box plot - word count
    data_words = [df[df['class'] == cls]['word_count'] for cls in sorted(df['class'].unique())]
    bp2 = axes[1, 1].boxplot(data_words, labels=[class_names[cls] for cls in sorted(df['class'].unique())],
                             patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1, 1].set_title('Word Count Box Plot', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Word Count')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'text_length_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved: text_length_analysis.png")
    plt.close()

def analyze_word_frequency(df, class_names):
    """Analyze word frequencies and create word clouds"""
    print("\n" + "=" * 60)
    print("🔤 WORD FREQUENCY ANALYSIS")
    print("=" * 60)
    
    from collections import Counter
    from wordcloud import WordCloud
    import re
    
    def clean_text(text):
        """Simple cleaning for word frequency"""
        text = text.lower()
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'rt\s+', '', text)
        text = re.sub(r'[^a-z\s]', '', text)
        return text
    
    df['cleaned'] = df['tweet'].apply(clean_text)
    
    # Create word clouds for each class
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    colors_map = ['Reds', 'Oranges', 'Greens']
    
    for idx, cls in enumerate(sorted(df['class'].unique())):
        subset = df[df['class'] == cls]
        text = ' '.join(subset['cleaned'])
        
        # Get top words
        words = text.split()
        word_freq = Counter(words)
        top_words = word_freq.most_common(15)
        
        print(f"\n🔝 Top 15 words in {class_names[cls]}:")
        for word, count in top_words:
            if word and len(word) > 2:  # Skip empty and very short words
                print(f"   {word:15s}: {count:5,}")
        
        # Create word cloud
        wordcloud = WordCloud(width=800, height=400,
                             background_color='white',
                             colormap=colors_map[idx],
                             max_words=100).generate(text)
        
        axes[idx].imshow(wordcloud, interpolation='bilinear')
        axes[idx].set_title(f'{class_names[cls]}', fontsize=14, fontweight='bold', pad=10)
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'wordclouds.png', dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved: wordclouds.png")
    plt.close()

def analyze_special_characters(df, class_names):
    """Analyze special characters, emojis, hashtags"""
    print("\n" + "=" * 60)
    print("🔣 SPECIAL CHARACTERS ANALYSIS")
    print("=" * 60)
    
    # Count special elements
    df['has_url'] = df['tweet'].str.contains(r'http', case=False, na=False)
    df['has_mention'] = df['tweet'].str.contains(r'@\w+', na=False)
    df['has_hashtag'] = df['tweet'].str.contains(r'#\w+', na=False)
    df['exclamation_count'] = df['tweet'].str.count('!')
    df['question_count'] = df['tweet'].str.count('\?')
    df['caps_ratio'] = df['tweet'].apply(lambda x: sum(1 for c in x if c.isupper()) / len(x) if len(x) > 0 else 0)
    
    print(f"\n📊 Overall Patterns:")
    print(f"   Tweets with URLs: {df['has_url'].sum():,} ({df['has_url'].mean()*100:.1f}%)")
    print(f"   Tweets with @mentions: {df['has_mention'].sum():,} ({df['has_mention'].mean()*100:.1f}%)")
    print(f"   Tweets with #hashtags: {df['has_hashtag'].sum():,} ({df['has_hashtag'].mean()*100:.1f}%)")
    print(f"   Avg exclamation marks: {df['exclamation_count'].mean():.2f}")
    print(f"   Avg capitalization ratio: {df['caps_ratio'].mean()*100:.2f}%")
    
    print(f"\n📊 By Class:")
    for cls in sorted(df['class'].unique()):
        subset = df[df['class'] == cls]
        print(f"\n   {class_names[cls]}:")
        print(f"      Exclamations: {subset['exclamation_count'].mean():.2f}")
        print(f"      CAPS ratio: {subset['caps_ratio'].mean()*100:.2f}%")
        print(f"      Has URL: {subset['has_url'].mean()*100:.1f}%")

def show_samples(df, class_names):
    """Display sample tweets from each class"""
    print("\n" + "=" * 60)
    print("📝 SAMPLE TWEETS")
    print("=" * 60)
    
    for cls in sorted(df['class'].unique()):
        print(f"\n🎯 {class_names[cls]}:")
        samples = df[df['class'] == cls]['tweet'].sample(min(3, len(df[df['class'] == cls])))
        for i, tweet in enumerate(samples, 1):
            print(f"   {i}. {tweet[:100]}{'...' if len(tweet) > 100 else ''}")

def generate_summary_report(df, class_names):
    """Generate a summary report"""
    print("\n" + "=" * 60)
    print("📄 GENERATING SUMMARY REPORT")
    print("=" * 60)
    
    report = f"""# EDA Summary Report - NLP Competition

## Dataset Overview
- **Total Tweets**: {len(df):,}
- **Columns**: {len(df.columns)}
- **Missing Values**: None ✅

## Class Distribution
"""
    
    for cls in sorted(df['class'].unique()):
        count = len(df[df['class'] == cls])
        pct = (count / len(df)) * 100
        report += f"\n- **{class_names[cls]}**: {count:,} tweets ({pct:.2f}%)"
    
    max_count = df['class'].value_counts().max()
    min_count = df['class'].value_counts().min()
    imbalance_ratio = max_count / min_count
    
    report += f"\n\n### ⚠️ Class Imbalance\n"
    report += f"- **Imbalance Ratio**: {imbalance_ratio:.2f}:1\n"
    report += f"- **Recommendation**: Use weighted loss or sampling techniques\n"
    
    report += f"\n## Text Characteristics\n"
    report += f"\n- **Average Length**: {df['char_length'].mean():.1f} characters\n"
    report += f"- **Average Words**: {df['word_count'].mean():.1f} words\n"
    report += f"- **Max Length**: {df['char_length'].max()} characters\n"
    
    report += f"\n## Key Insights\n\n"
    report += f"1. **Highly Imbalanced Dataset**: Class 1 (Offensive) dominates with ~{(df['class'].value_counts()[1]/len(df)*100):.1f}%\n"
    report += f"2. **Short Text**: Average tweet length is {df['word_count'].mean():.0f} words - good for transformers\n"
    report += f"3. **Special Characters**: Exclamation marks and caps may indicate offensive content\n"
    report += f"4. **Retweets Common**: Many tweets start with 'RT @' - consider special handling\n"
    
    report += f"\n## Recommended Preprocessing\n\n"
    report += f"- ✅ Keep capitalization (emotion indicator)\n"
    report += f"- ✅ Preserve punctuation (!!! indicates intensity)\n"
    report += f"- ✅ Replace URLs with [URL] token\n"
    report += f"- ✅ Replace @mentions with [MENTION] token\n"
    report += f"- ✅ Keep hashtags (contain sentiment)\n"
    report += f"- ✅ Remove 'RT' prefix but analyze retweet patterns\n"
    
    report += f"\n## Next Steps\n\n"
    report += f"1. Implement preprocessing pipeline\n"
    report += f"2. Fine-tune RoBERTa/DistilBERT model\n"
    report += f"3. Use class weights or focal loss for imbalance\n"
    report += f"4. Consider multi-task learning (offensive + hate speech detection)\n"
    
    report_path = Path("results/EDA_REPORT.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ Summary report saved: {report_path}")

def main():
    """Main EDA pipeline"""
    print("\n" + "🎯" * 30)
    print("   NLP COMPETITION - COMPREHENSIVE EDA")
    print("🎯" * 30 + "\n")
    
    # Load data
    df = load_data()
    
    # Basic info
    basic_info(df)
    
    # Class distribution
    class_names = analyze_class_distribution(df)
    
    # Text length analysis
    analyze_text_length(df, class_names)
    
    # Word frequency
    analyze_word_frequency(df, class_names)
    
    # Special characters
    analyze_special_characters(df, class_names)
    
    # Sample tweets
    show_samples(df, class_names)
    
    # Generate report
    generate_summary_report(df, class_names)
    
    print("\n" + "=" * 60)
    print("✅ EDA COMPLETE!")
    print("=" * 60)
    print("\n📊 Generated Files:")
    print(f"   - results/figures/class_distribution.png")
    print(f"   - results/figures/text_length_analysis.png")
    print(f"   - results/figures/wordclouds.png")
    print(f"   - results/EDA_REPORT.md")
    print("\n🚀 Ready for Phase 3: Preprocessing & Modeling!")
    print()

if __name__ == "__main__":
    main()
