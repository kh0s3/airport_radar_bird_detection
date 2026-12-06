@echo off
REM One-click launcher for the classroom demo.
REM Uses "python -m streamlit": Windows Application Control blocks the .exe launchers in .venv.
cd /d "%~dp0"
if not exist "..\.venv\Scripts\python.exe" (
  echo Python environment not found: expected ..\.venv\Scripts\python.exe
  pause
  exit /b 1
)
echo Starting the airport radar demo at http://127.0.0.1:8501 ...
start "" /b cmd /c "timeout /t 8 /nobreak >nul & start "" http://127.0.0.1:8501"
"..\.venv\Scripts\python.exe" -m streamlit run app_demo.py
pause
