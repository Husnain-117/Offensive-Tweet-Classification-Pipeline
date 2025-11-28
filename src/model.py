"""
Offensive Tweet Classification Model
Based on DistilBERT with class imbalance handling
"""

import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertTokenizer, DistilBertConfig
from pathlib import Path

class OffensiveTweetClassifier(nn.Module):
    """
    DistilBERT-based classifier for offensive tweet detection
    Handles 3-class classification: Hate Speech, Offensive, Clean
    """
    
    def __init__(self, model_name='distilbert-base-uncased', num_classes=3, dropout=0.3):
        """
        Initialize model
        
        Args:
            model_name: Pretrained model name
            num_classes: Number of output classes (default: 3)
            dropout: Dropout rate for regularization
        """
        super(OffensiveTweetClassifier, self).__init__()
        
        # Load pretrained DistilBERT
        self.distilbert = DistilBertModel.from_pretrained(model_name)
        
        # Get hidden size
        self.hidden_size = self.distilbert.config.hidden_size  # 768 for base
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_classes)
        
        # Store num_classes
        self.num_classes = num_classes
        
    def forward(self, input_ids, attention_mask):
        """
        Forward pass
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            
        Returns:
            Logits for each class
        """
        # Get DistilBERT outputs
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout and classifier
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        
        return logits
    
    def predict(self, input_ids, attention_mask):
        """
        Get predictions with probabilities
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            
        Returns:
            predictions (class indices), probabilities
        """
        logits = self.forward(input_ids, attention_mask)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        
        return predictions, probabilities


def load_model(checkpoint_path, device='cpu'):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: Path to saved model
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    model = OffensiveTweetClassifier()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    
    return model


def get_class_weights(class_counts):
    """
    Calculate class weights for imbalanced dataset
    
    Args:
        class_counts: List of counts for each class [hate, offensive, clean]
        
    Returns:
        Tensor of class weights
    """
    total = sum(class_counts)
    weights = [total / (len(class_counts) * count) for count in class_counts]
    
    return torch.FloatTensor(weights)


if __name__ == "__main__":
    # Test model initialization
    print("=" * 60)
    print("🤖 MODEL INITIALIZATION TEST")
    print("=" * 60)
    
    # Create model
    print("\n📦 Loading DistilBERT model...")
    model = OffensiveTweetClassifier(num_classes=3)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✅ Model loaded successfully!")
    print(f"\n📊 Model Statistics:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size: ~{total_params * 4 / (1024**2):.1f} MB")
    
    # Test forward pass
    print(f"\n🧪 Testing forward pass...")
    batch_size = 4
    seq_length = 32
    
    dummy_input_ids = torch.randint(0, 30000, (batch_size, seq_length))
    dummy_attention_mask = torch.ones(batch_size, seq_length)
    
    with torch.no_grad():
        logits = model(dummy_input_ids, dummy_attention_mask)
    
    print(f"✅ Forward pass successful!")
    print(f"   Input shape: {dummy_input_ids.shape}")
    print(f"   Output shape: {logits.shape}")
    print(f"   Output range: [{logits.min():.2f}, {logits.max():.2f}]")
    
    # Test prediction
    print(f"\n🔮 Testing prediction...")
    predictions, probabilities = model.predict(dummy_input_ids, dummy_attention_mask)
    print(f"✅ Prediction successful!")
    print(f"   Predictions: {predictions}")
    print(f"   Probabilities shape: {probabilities.shape}")
    
    # Calculate class weights example
    print(f"\n⚖️  Calculating class weights...")
    class_counts = [1430, 19190, 4163]  # From EDA
    class_names = ["Hate Speech", "Offensive", "Clean"]
    weights = get_class_weights(class_counts)
    
    print(f"   Class counts: {class_counts}")
    print(f"   Class weights:")
    for name, weight in zip(class_names, weights):
        print(f"      {name:15s}: {weight:.4f}")
    
    print("\n" + "=" * 60)
    print("✅ MODEL READY FOR TRAINING!")
    print("=" * 60)
