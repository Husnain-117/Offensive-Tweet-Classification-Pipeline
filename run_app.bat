@echo off
echo ========================================
echo 🛡️ Starting TweetGuard AI Web App
echo ========================================
echo.
echo 🚀 Launching Streamlit interface...
echo.

call venv\Scripts\activate.bat
streamlit run app.py

pause
