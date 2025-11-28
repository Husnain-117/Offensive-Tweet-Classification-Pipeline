"""
Training Script for Offensive Tweet Classification
Handles class imbalance with weighted loss
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from transformers import DistilBertTokenizer, get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import argparse

from model import OffensiveTweetClassifier, get_class_weights
from utils import set_seed, get_device

class TweetDataset(Dataset):
    """Dataset for tweet classification"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


def load_and_split_data(csv_path='data/processed/preprocessed_data.csv', test_size=0.2, val_size=0.1, max_samples=None):
    """Load and split dataset"""
    print(f"📊 Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Use cleaned tweets if available, otherwise use original
    text_col = 'cleaned_tweet' if 'cleaned_tweet' in df.columns else 'tweet'
    
    # Subsample if requested
    if max_samples and max_samples < len(df):
        print(f"⚡ FAST MODE: Subsampling {max_samples} tweets from {len(df)}...")
        # Stratified subsampling
        df = df.groupby('class', group_keys=False).apply(lambda x: x.sample(min(len(x), int(max_samples/3))))
        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    texts = df[text_col].values
    labels = df['class'].values
    
    # Split: train/temp, then temp -> val/test
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=test_size + val_size, stratify=labels, random_state=42
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=test_size/(test_size+val_size), stratify=y_temp, random_state=42
    )
    
    print(f"✅ Data split complete:")
    print(f"   Train: {len(X_train):,} samples")
    print(f"   Val:   {len(X_val):,} samples")
    print(f"   Test:  {len(X_test):,} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_epoch(model, dataloader, criterion, optimizer, scheduler, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    predictions = []
    true_labels = []
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(true_labels, predictions, average='macro')
    
    return avg_loss, f1


def evaluate(model, dataloader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(true_labels, predictions, average='macro')
    
    return avg_loss, f1, predictions, true_labels


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='results/figures/confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix saved: {save_path}")
    plt.close()

def main(args):
    """Main training function"""
    print("\n" + "=" * 60)
    print("🚀 TRAINING OFFENSIVE TWEET CLASSIFIER")
    print("=" * 60)
    
    # Set seed
    set_seed(42)
    
    # Get device
    device = get_device()
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(
        csv_path=args.data_path,
        test_size=0.1,
        val_size=0.1,
        max_samples=args.max_samples
    )
    
    # Initialize tokenizer
    print(f"\n🔤 Loading tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    print(f"✅ Tokenizer loaded")
    
    # Create datasets
    print(f"\n📦 Creating datasets...")
    train_dataset = TweetDataset(X_train, y_train, tokenizer, max_length=args.max_length)
    val_dataset = TweetDataset(X_val, y_val, tokenizer, max_length=args.max_length)
    test_dataset = TweetDataset(X_test, y_test, tokenizer, max_length=args.max_length)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    
    print(f"✅ Dataloaders created")
    
    # Initialize model
    print(f"\n🤖 Initializing model...")
    model = OffensiveTweetClassifier(num_classes=3, dropout=args.dropout)
    
    # Freeze base layers if requested
    if args.freeze_base:
        print("❄️  Freezing DistilBERT base layers for fast training...")
        for param in model.distilbert.parameters():
            param.requires_grad = False
            
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model loaded ({total_params:,} total, {trainable_params:,} trainable)")
    
    # Calculate class weights
    class_counts = np.bincount(y_train)
    # Handle case where subsampling might miss a class (unlikely with stratified but possible)
    if len(class_counts) < 3:
        class_counts = np.pad(class_counts, (0, 3-len(class_counts)), 'constant', constant_values=1)
        
    class_weights = get_class_weights(class_counts.tolist())
    class_weights = class_weights.to(device)
    
    print(f"\n⚖️  Class weights: {class_weights.cpu().numpy()}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    # Learning rate scheduler
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(args.warmup_steps, int(total_steps * 0.1)),
        num_training_steps=total_steps
    )
    
    # Training loop
    print(f"\n🏃 Starting training for {args.epochs} epochs...")
    print("=" * 60)
    
    best_val_f1 = 0
    train_losses, val_losses = [], []
    train_f1s, val_f1s = [], []
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 60)
        
        # Train
        train_loss, train_f1 = train_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        train_losses.append(train_loss)
        train_f1s.append(train_f1)
        
        # Validate
        val_loss, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_f1s.append(val_f1)
        
        print(f"\nTrain Loss: {train_loss:.4f} | Train F1: {train_f1:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val F1:   {val_f1:.4f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_path = Path(args.output_dir) / 'best_model.pt'
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"✅ Best model saved! (F1: {best_val_f1:.4f})")
    
    # Final evaluation on test set
    print("\n" + "=" * 60)
    print("📊 FINAL EVALUATION ON TEST SET")
    print("=" * 60)
    
    # Load best model
    model.load_state_dict(torch.load(Path(args.output_dir) / 'best_model.pt'))
    
    test_loss, test_f1, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test F1 (macro): {test_f1:.4f}")
    
    # Classification report
    class_names = ['Hate Speech', 'Offensive', 'Clean']
    # Ensure we have all classes in report even if some missing in test set
    labels = sorted(list(set(test_labels)))
    target_names = [class_names[i] for i in labels]
    
    report = classification_report(test_labels, test_preds, labels=labels, target_names=target_names, digits=4)
    print(f"\n📋 Classification Report:\n")
    print(report)
    
    # Save report
    report_path = Path('results/metrics/classification_report.txt')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\n✅ Classification report saved: {report_path}")
    
    # Confusion matrix    
    plot_confusion_matrix(test_labels, test_preds, class_names)
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Outputs:")
    print(f"   Model: {args.output_dir}/best_model.pt")
    print(f"   Metrics: results/metrics/classification_report.txt")
    print(f"   Confusion Matrix: results/figures/confusion_matrix.png")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train offensive tweet classifier')
    parser.add_argument('--data-path', type=str, default='data/processed/preprocessed_data.csv',
                       help='Path to preprocessed data')
    parser.add_argument('--output-dir', type=str, default='models/checkpoints',
                       help='Directory to save model')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of training epochs (default: 3 for CPU)')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--max-length', type=int, default=128,
                       help='Maximum sequence length')
    parser.add_argument('--learning-rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate')
    parser.add_argument('--warmup-steps', type=int, default=500,
                       help='Warmup steps for learning rate scheduler')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Maximum number of samples to use (for fast training)')
    parser.add_argument('--freeze-base', action='store_true',
                       help='Freeze base model layers (faster training)')
    
    args = parser.parse_args()
    main(args)
