@echo off
chcp 65001 >nul
rem Web interface: http://localhost:8501
rem Skip the Streamlit first-run e-mail question
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" 2>nul
  > "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general]
    echo email = ""
  )
)
cd /d "%~dp0"
python -m streamlit run app.py
pause
