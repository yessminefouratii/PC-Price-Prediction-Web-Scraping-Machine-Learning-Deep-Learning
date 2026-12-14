@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv-ds\Scripts\python.exe" (
    echo.
    echo ERREUR : l'environnement .venv-ds est introuvable.
    echo Lancez d'abord la creation du venv du projet.
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   PC Price AI - Estimation du prix des PC Tayara
echo   Interface : http://localhost:8501
echo   Modele    : XGBoost (MAE 480 DT, R2 0.681)
echo ============================================================
echo.

".venv-ds\Scripts\python.exe" -m streamlit run "web\app.py"

pause
