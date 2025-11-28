"""
Simple Dataset Downloader for NLP Competition
Downloads and prepares the competition dataset - EASY MODE!
"""

import os
import sys
from pathlib import Path

def download_dataset():
    """Download the competition dataset - simplified version"""
    
    print("\n" + "=" * 60)
    print("📥 NLP COMPETITION - DATASET DOWNLOADER")
    print("=" * 60)
    
    # Check if gdown is installed
    try:
        import gdown
    except ImportError:
        print("\n⚙️  Installing required library (gdown)...")
        os.system(f"{sys.executable} -m pip install gdown -q")
        import gdown
        print("✅ Library installed!")
    
    # Setup paths
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Google Drive file ID
    file_id = "1e28vqTHuKQFhux7YAtVcbXTEmJhkE4B4"
    url = f"https://drive.google.com/uc?id={file_id}"
    
    # Download file
    temp_file = data_dir / "temp_download"
    csv_file = data_dir / "dataset.csv"
    
    # Check if already downloaded
    if csv_file.exists():
        print(f"\n✅ Dataset already exists!")
        verify_dataset(csv_file)
        return True
    
    print(f"\n📥 Downloading dataset from Google Drive...")
    print("⏳ Please wait, this may take a minute...\n")
    
    try:
        # Download the file
        gdown.download(url, str(temp_file), quiet=False)
        
        # Rename to .csv (the file from Google Drive is actually a CSV)
        temp_file.rename(csv_file)
        
        print("\n✅ Download complete!")
        verify_dataset(csv_file)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\n📝 MANUAL DOWNLOAD:")
        print(f"   1. Visit: https://drive.google.com/file/d/{file_id}/view")
        print(f"   2. Click 'Download'")
        print(f"   3. Save as: {csv_file}")
        return False

def verify_dataset(csv_file):
    """Verify the dataset is valid"""
    try:
        import pandas as pd
        
        print(f"\n🔍 Verifying dataset...")
        df = pd.read_csv(csv_file)
        
        print(f"✅ Dataset verified!")
        print(f"\n📊 Dataset Info:")
        print(f"   📝 File: {csv_file.name}")
        print(f"   📏 Size: {csv_file.stat().st_size / (1024*1024):.2f} MB")
        print(f"   📋 Rows: {len(df):,}")
        print(f"   📑 Columns: {len(df.columns)}")
        print(f"   🏷️  Columns: {', '.join(df.columns.tolist())}")
        
        print(f"\n✅ READY FOR EDA!")
        print(f"\n🚀 Next Step:")
        print(f"   Run: jupyter notebook notebooks/01_EDA.ipynb")
        
    except ImportError:
        print(f"   (Install pandas to verify: pip install pandas)")
    except Exception as e:
        print(f"⚠️  Could not verify dataset: {e}")

if __name__ == "__main__":
    success = download_dataset()
    
    if not success:
        print("\n⚠️  Please download manually or check your internet connection.")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✅ ALL DONE!")
    print("=" * 60 + "\n")
