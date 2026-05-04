@echo off
REM ══════════════════════════════════════════════════════════════
REM  VQA Guider — Windows Setup Script
REM  Run this ONCE from the VQAguider project root directory.
REM  Usage: setup.bat
REM ══════════════════════════════════════════════════════════════

echo.
echo ████████████████████████████████████████████████
echo   VQA Guider — Setup
echo ████████████████████████████████████████████████
echo.

REM ── 1. Check Python version ──────────────────────────────────
python --version 2>NUL
IF ERRORLEVEL 1 (
    echo [ERROR] Python not found. Install Python 3.10 from https://python.org
    pause
    exit /b 1
)

echo [OK] Python found.

REM ── 2. Create virtual environment ────────────────────────────
IF NOT EXIST ".venv" (
    echo [STEP] Creating virtual environment (.venv)...
    python -m venv .venv
) ELSE (
    echo [OK] Virtual environment already exists.
)

REM ── 3. Activate venv ─────────────────────────────────────────
echo [STEP] Activating virtual environment...
call .venv\Scripts\activate.bat

REM ── 4. Upgrade pip ───────────────────────────────────────────
echo [STEP] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel

REM ── 5. Detect CUDA and install PyTorch ───────────────────────
echo.
echo [STEP] Detecting CUDA for PyTorch install...

REM Try nvcc first
nvcc --version 2>NUL
IF ERRORLEVEL 1 (
    REM Try nvidia-smi
    nvidia-smi 2>NUL
    IF ERRORLEVEL 1 (
        echo [INFO] No CUDA GPU detected. Installing CPU-only PyTorch.
        pip install torch torchvision
    ) ELSE (
        echo [INFO] NVIDIA GPU detected via nvidia-smi.
        echo [INFO] Installing PyTorch with CUDA 12.1 support.
        echo [INFO] If you have a different CUDA version, edit this line in setup.bat.
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    )
) ELSE (
    echo [INFO] CUDA compiler (nvcc) found.
    echo [INFO] Installing PyTorch with CUDA 12.1 support.
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
)

REM ── 6. Install remaining dependencies ────────────────────────
echo.
echo [STEP] Installing project dependencies from requirements.txt...
pip install -r requirements.txt

REM ── 7. Verify model checkpoint ───────────────────────────────
echo.
IF EXIST "models\vqa_model_final.pt" (
    echo [OK] Model checkpoint found: models\vqa_model_final.pt
) ELSE (
    echo [WARNING] Model checkpoint NOT found at models\vqa_model_final.pt
    echo          Place your trained .pt file there before running the server.
)

REM ── 8. Copy .env.example to .env if needed ───────────────────
IF NOT EXIST ".env" (
    IF EXIST ".env.example" (
        copy .env.example .env
        echo [OK] Copied .env.example to .env  -- edit it if needed.
    )
)

echo.
echo ████████████████████████████████████████████████
echo   Setup complete!
echo.
echo   To start the project, open TWO terminals and run:
echo.
echo   Terminal 1 (Backend):
echo     .venv\Scripts\activate
echo     python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
echo.
echo   Terminal 2 (Frontend):
echo     .venv\Scripts\activate
echo     streamlit run frontend/app.py
echo.
echo   Then open: http://localhost:8501
echo ████████████████████████████████████████████████
echo.
pause
