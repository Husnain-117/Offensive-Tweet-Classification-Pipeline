"""
GPU Setup Verification Script
Checks if PyTorch can detect and use the RTX 4050 GPU
"""

import sys

def verify_gpu_setup():
    """Verify GPU availability and configuration"""
    
    print("=" * 60)
    print("🔍 GPU SETUP VERIFICATION")
    print("=" * 60)
    
    # Check Python version
    print(f"\n✓ Python Version: {sys.version.split()[0]}")
    
    # Check PyTorch installation and CUDA
    try:
        import torch
        print(f"✓ PyTorch Version: {torch.__version__}")
        
        # Check CUDA availability
        cuda_available = torch.cuda.is_available()
        print(f"\n{'✓' if cuda_available else '✗'} CUDA Available: {cuda_available}")
        
        if cuda_available:
            print(f"✓ CUDA Version: {torch.version.cuda}")
            print(f"✓ GPU Count: {torch.cuda.device_count()}")
            
            # Get GPU details
            for i in range(torch.cuda.device_count()):
                print(f"\n📊 GPU {i} Details:")
                print(f"   Name: {torch.cuda.get_device_name(i)}")
                print(f"   Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
                print(f"   Compute Capability: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
            
            # Test GPU computation
            print("\n🧪 Testing GPU computation...")
            test_tensor = torch.randn(1000, 1000).cuda()
            result = test_tensor @ test_tensor.T
            print("✓ GPU computation successful!")
            
            # Clear cache
            torch.cuda.empty_cache()
            print("✓ GPU cache cleared")
            
        else:
            print("⚠️  WARNING: CUDA not available. Training will use CPU (slow).")
            print("   Please ensure you have:")
            print("   1. NVIDIA GPU drivers installed")
            print("   2. CUDA toolkit installed")
            print("   3. PyTorch installed with CUDA support")
            
    except ImportError:
        print("✗ PyTorch not installed!")
        print("   Run: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False
    
    # Check transformers library
    try:
        import transformers
        print(f"\n✓ Transformers Version: {transformers.__version__}")
    except ImportError:
        print("\n✗ Transformers not installed!")
        print("   Run: pip install transformers")
        return False
    
    # Check other essential libraries
    essential_libs = {
        'pandas': 'Data processing',
        'numpy': 'Numerical computing',
        'sklearn': 'Machine learning utilities',
        'matplotlib': 'Visualization',
        'seaborn': 'Statistical visualization',
    }
    
    print("\n📦 Essential Libraries:")
    missing_libs = []
    for lib, description in essential_libs.items():
        try:
            if lib == 'sklearn':
                import sklearn
                version = sklearn.__version__
            else:
                module = __import__(lib)
                version = module.__version__
            print(f"✓ {lib}: {version} ({description})")
        except ImportError:
            print(f"✗ {lib}: Not installed ({description})")
            missing_libs.append(lib)
    
    if missing_libs:
        print(f"\n⚠️  Missing libraries: {', '.join(missing_libs)}")
        print("   Run: pip install -r requirements.txt")
    
    print("\n" + "=" * 60)
    if cuda_available and not missing_libs:
        print("✅ ALL SYSTEMS READY! You're good to go!")
    else:
        print("⚠️  Please fix the issues above before proceeding.")
    print("=" * 60)
    
    return cuda_available and not missing_libs

if __name__ == "__main__":
    success = verify_gpu_setup()
    sys.exit(0 if success else 1)
