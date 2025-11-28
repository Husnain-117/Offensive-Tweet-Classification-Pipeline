"""
Utility functions for the NLP Competition project
"""

import os
import random
import numpy as np
import torch
import logging
from pathlib import Path

def set_seed(seed=42):
    """
    Set random seed for reproducibility across all libraries
    
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make CUDA operations deterministic (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    
def setup_logging(log_file=None, level=logging.INFO):
    """
    Setup logging configuration
    
    Args:
        log_file (str): Path to log file
        level: Logging level
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=level,
            format=log_format,
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level=level, format=log_format)

def get_device():
    """
    Get the best available device (CUDA or CPU)
    
    Returns:
        torch.device: Available device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device("cpu")
        print("⚠️  Using CPU (training will be slower)")
    return device

def count_parameters(model):
    """
    Count trainable parameters in a model
    
    Args:
        model: PyTorch model
        
    Returns:
        int: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def format_time(seconds):
    """
    Format time in seconds to human-readable format
    
    Args:
        seconds (float): Time in seconds
        
    Returns:
        str: Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"

def save_checkpoint(model, optimizer, epoch, loss, path):
    """
    Save model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        epoch (int): Current epoch
        loss (float): Current loss
        path (str): Save path
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)
    
    print(f"✓ Checkpoint saved: {path}")

def load_checkpoint(model, optimizer, path):
    """
    Load model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        path (str): Checkpoint path
        
    Returns:
        tuple: (epoch, loss)
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"✓ Checkpoint loaded: {path}")
    print(f"  Epoch: {checkpoint['epoch']}, Loss: {checkpoint['loss']:.4f}")
    
    return checkpoint['epoch'], checkpoint['loss']

class MetricsTracker:
    """Track and compute metrics during training"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.total_loss = 0
        self.total_samples = 0
        self.predictions = []
        self.labels = []
    
    def update(self, loss, preds, labels, batch_size):
        """Update metrics with batch results"""
        self.total_loss += loss * batch_size
        self.total_samples += batch_size
        self.predictions.extend(preds.cpu().numpy() if torch.is_tensor(preds) else preds)
        self.labels.extend(labels.cpu().numpy() if torch.is_tensor(labels) else labels)
    
    def get_average_loss(self):
        """Get average loss"""
        return self.total_loss / self.total_samples if self.total_samples > 0 else 0
    
    def get_accuracy(self):
        """Get accuracy"""
        if len(self.predictions) == 0:
            return 0
        correct = sum(p == l for p, l in zip(self.predictions, self.labels))
        return correct / len(self.predictions)

if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test seed setting
    set_seed(42)
    print("✓ Seed set")
    
    # Test device detection
    device = get_device()
    print(f"✓ Device: {device}")
    
    # Test time formatting
    print(f"✓ Time format test: {format_time(3661)}")
    
    print("\n✅ All utilities working!")
