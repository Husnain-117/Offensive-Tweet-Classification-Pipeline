"""
Smart Text Preprocessing Pipeline for Offensive Tweet Classification
Based on EDA insights - preserves emotion indicators while cleaning noise
"""

import re
import pandas as pd
from pathlib import Path

class TweetPreprocessor:
    """
    Advanced tweet preprocessor that keeps emotion indicators
    Based on EDA findings:
    - Keep CAPS (emotion/shouting)
    - Keep punctuation!!! (intensity)
    - Replace URLs with [URL]
    - Replace mentions with [MENTION]
    - Keep hashtags (sentiment bearing)
    """
    
    def __init__(self, keep_case=True, keep_punctuation=True):
        """
        Initialize preprocessor
        
        Args:
            keep_case: Keep capitalization (recommended: True)
            keep_punctuation: Keep punctuation marks (recommended: True)
        """
        self.keep_case = keep_case
        self.keep_punctuation = keep_punctuation
        
    def clean_tweet(self, text):
        """
        Clean a single tweet while preserving emotion indicators
        
        Args:
            text: Raw tweet text
            
        Returns:
            Cleaned tweet text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove RT (retweet) prefix but keep the rest
        text = re.sub(r'^RT\s+', '', text)
        
        # Replace URLs with special token
        text = re.sub(r'http\S+|www\.\S+', '[URL]', text)
        
        # Replace @mentions with special token
        text = re.sub(r'@\w+', '[MENTION]', text)
        
        # Keep hashtags but can process them if needed
        # For now, keep them as they contain sentiment
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Optionally convert to lowercase (NOT recommended based on EDA)
        if not self.keep_case:
            text = text.lower()
        
        # Optionally remove/normalize punctuation (NOT recommended)
        if not self.keep_punctuation:
            # Keep some punctuation but normalize excessive ones
            text = re.sub(r'!{2,}', '!!', text)  # Normalize excessive !!!
            text = re.sub(r'\?{2,}', '??', text)  # Normalize excessive ???
        
        return text
    
    def preprocess_dataset(self, df, text_column='tweet'):
        """
        Preprocess entire dataset
        
        Args:
            df: DataFrame with tweets
            text_column: Name of text column
            
        Returns:
            DataFrame with cleaned text
        """
        print(f"📝 Preprocessing {len(df):,} tweets...")
        
        # Create copy to avoid modifying original
        df_clean = df.copy()
        
        # Apply cleaning
        df_clean['cleaned_tweet'] = df_clean[text_column].apply(self.clean_tweet)
        
        # Calculate cleaning stats
        original_lengths = df_clean[text_column].str.len()
        cleaned_lengths = df_clean['cleaned_tweet'].str.len()
        
        print(f"✅ Preprocessing complete!")
        print(f"   Original avg length: {original_lengths.mean():.1f} chars")
        print(f"   Cleaned avg length: {cleaned_lengths.mean():.1f} chars")
        print(f"   Avg reduction: {(original_lengths.mean() - cleaned_lengths.mean()):.1f} chars")
        
        return df_clean
    
    def get_stats(self, df, text_column='tweet'):
        """Get preprocessing statistics"""
        stats = {
            'total_tweets': len(df),
            'avg_length_before': df[text_column].str.len().mean(),
            'avg_length_after': df['cleaned_tweet'].str.len().mean(),
            'has_url': df[text_column].str.contains(r'http').sum(),
            'has_mention': df[text_column].str.contains(r'@\w+').sum(),
            'has_hashtag': df[text_column].str.contains(r'#\w+').sum(),
        }
        return stats


def prepare_data_for_training(csv_path='data/raw/dataset.csv', 
                              save_path='data/processed/preprocessed_data.csv'):
    """
    Load, preprocess, and save data for model training
    
    Args:
        csv_path: Path to raw dataset
        save_path: Path to save preprocessed data
    """
    print("=" * 60)
    print("🚀 DATA PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # Load data
    print(f"\n📊 Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"✅ Loaded {len(df):,} tweets")
    
    # Initialize preprocessor
    print(f"\n🔧 Initializing preprocessor...")
    print(f"   Keep Case: ✅ (CAPS indicate emotion)")
    print(f"   Keep Punctuation: ✅ (!!! indicates intensity)")
    
    preprocessor = TweetPreprocessor(keep_case=True, keep_punctuation=True)
    
    # Preprocess
    print(f"\n🧹 Cleaning tweets...")
    df_clean = preprocessor.preprocess_dataset(df, text_column='tweet')
    
    # Get stats
    stats = preprocessor.get_stats(df_clean, text_column='tweet')
    print(f"\n📊 Preprocessing Statistics:")
    print(f"   Total tweets: {stats['total_tweets']:,}")
    print(f"   Tweets with URLs: {stats['has_url']:,}")
    print(f"   Tweets with @mentions: {stats['has_mention']:,}")
    print(f"   Tweets with #hashtags: {stats['has_hashtag']:,}")
    
    # Show examples
    print(f"\n📝 Sample Transformations:")
    for i in range(3):
        original = df.iloc[i]['tweet']
        cleaned = df_clean.iloc[i]['cleaned_tweet']
        print(f"\n   Original: {original[:80]}...")
        print(f"   Cleaned:  {cleaned[:80]}...")
    
    # Save preprocessed data
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(save_path, index=False)
    print(f"\n✅ Preprocessed data saved to: {save_path}")
    
    # Class distribution
    print(f"\n🎯 Class Distribution:")
    class_names = {0: "Hate Speech", 1: "Offensive", 2: "Clean"}
    for cls, name in class_names.items():
        count = len(df_clean[df_clean['class'] == cls])
        pct = (count / len(df_clean)) * 100
        print(f"   {name:15s}: {count:6,} ({pct:5.2f}%)")
    
    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"\n🚀 Next: Train the model!")
    
    return df_clean


if __name__ == "__main__":
    # Run preprocessing pipeline
    df_processed = prepare_data_for_training()
    
    print(f"\n📊 Dataset ready for training:")
    print(f"   Shape: {df_processed.shape}")
    print(f"   Columns: {df_processed.columns.tolist()}")
