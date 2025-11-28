"""
Inference Pipeline for Offensive Tweet Classification
End-to-end prediction from tweet URL or text
"""

import torch
from transformers import DistilBertTokenizer
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

from model import OffensiveTweetClassifier
from data_pipeline import TweetPreprocessor

class TweetClassifier:
    """End-to-end tweet classification pipeline"""
    
    def __init__(self, model_path='models/checkpoints/best_model.pt', device='cpu'):
        """
        Initialize classifier
        
        Args:
            model_path: Path to trained model
            device: Device to run on ('cpu' or 'cuda')
        """
        self.device = torch.device(device)
        self.preprocessor = TweetPreprocessor(keep_case=True, keep_punctuation=True)
        
        # Load tokenizer
        print("🔤 Loading tokenizer...")
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        # Load model
        print(f"🤖 Loading model from {model_path}...")
        self.model = OffensiveTweetClassifier(num_classes=3)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Class names
        self.class_names = {
            0: "Hate Speech",
            1: "Offensive Language",
            2: "Neither (Clean)"
        }
        
        self.class_emojis = {
            0: "🔴",
            1: "🟠",
            2: "🟢"
        }
        
        print("✅ Classifier ready!")
    
    def preprocess_text(self, text):
        """Preprocess tweet text"""
        return self.preprocessor.clean_tweet(text)
    
    def predict(self, text, return_probabilities=True):
        """
        Classify a tweet
        
        Args:
            text: Tweet text (raw or URL)
            return_probabilities: Return class probabilities
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess
        cleaned_text = self.preprocess_text(text)
        
        # Tokenize
        encoding = self.tokenizer.encode_plus(
            cleaned_text,
            add_special_tokens=True,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
        
        # Format results
        result = {
            'original_text': text,
            'cleaned_text': cleaned_text,
            'classification': self.class_names[prediction],
            'class_id': prediction,
            'emoji': self.class_emojis[prediction],
            'confidence': probabilities[0][prediction].item(),
        }
        
        if return_probabilities:
            result['probabilities'] = {
                self.class_names[i]: probabilities[0][i].item()
                for i in range(len(self.class_names))
            }
        
        return result
    
    def format_output(self, result):
        """Format prediction result for display"""
        output = []
        output.append("=" * 60)
        output.append("📊 TWEET CLASSIFICATION RESULT")
        output.append("=" * 60)
        output.append(f"\n📝 Tweet: {result['original_text'][:100]}{'...' if len(result['original_text']) > 100 else ''}")
        output.append(f"\n{result['emoji']} Classification: {result['classification']}")
        output.append(f"   Confidence: {result['confidence']*100:.2f}%")
        
        if 'probabilities' in result:
            output.append(f"\n📊 Probability Breakdown:")
            for class_name, prob in result['probabilities'].items():
                bar_length = int(prob * 30)
                bar = "█" * bar_length + "░" * (30 - bar_length)
                output.append(f"   {class_name:20s} {bar} {prob*100:5.2f}%")
        
        output.append("\n" + "=" * 60)
        
        return "\n".join(output)


def main():
    """Test inference pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Classify tweets')
    parser.add_argument('--text', type=str, help='Tweet text to classify')
    parser.add_argument('--model', type=str, default='models/checkpoints/best_model.pt',
                       help='Path to trained model')
    
    args = parser.parse_args()
    
    # Initialize classifier
    print("\n🚀 Initializing Tweet Classifier...\n")
    classifier = TweetClassifier(model_path=args.model)
    
    if args.text:
        # Classify single tweet
        result = classifier.predict(args.text)
        print(classifier.format_output(result))
    else:
        # Interactive mode
        print("\n💬 Interactive Mode - Enter tweets to classify (or 'quit' to exit)")
        print("=" * 60)
        
        while True:
            tweet = input("\n📝 Enter tweet: ").strip()
            
            if tweet.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not tweet:
                continue
            
            result = classifier.predict(tweet)
            print(classifier.format_output(result))


if __name__ == "__main__":
    main()
