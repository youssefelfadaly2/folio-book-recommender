@echo off
cd /d "%~dp0"
echo ============================================================
echo   Folio — AI-Based Personalized Book Recommendation System
echo   Opening in your browser at http://localhost:8501 ...
echo   Keep this window open while using the app.
echo ============================================================
echo.
"%~dp0.venv\Scripts\python.exe" "%~dp0web_app.py" --port 8501 --open-browser
pause
