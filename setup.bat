@echo off
echo ========================================
echo NLP Competition - Quick Setup Script
echo ========================================
echo.

echo [1/5] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)
echo ✓ Virtual environment created
echo.

echo [2/5] Activating virtual environment...
call venv\Scripts\activate.bat
echo ✓ Virtual environment activated
echo.

echo [3/5] Installing PyTorch with CUDA support...
echo This may take several minutes...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 (
    echo WARNING: PyTorch installation had issues
)
echo.

echo [4/5] Installing other dependencies...
pip install -r requirements.txt
pip install gdown
if errorlevel 1 (
    echo WARNING: Some dependencies may have failed to install
)
echo.

echo [5/5] Verifying GPU setup...
python setup_verify.py
echo.

echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo Next steps:
echo 1. Download dataset: python scripts\download_data.py
echo 2. Start EDA: jupyter notebook notebooks\01_EDA.ipynb
echo.
pause
