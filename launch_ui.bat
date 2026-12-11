@echo off
rem ---------------------------------------------------------------------------
rem Autism Assistant - Windows launcher (cmd).
rem Kept in lockstep with launch_ui.ps1: same venv, same CPU-torch check, same
rem requirements marker, same cache environment variables. Edit both together.
rem ---------------------------------------------------------------------------
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV_DIR=.venv"
set "PY=%VENV_DIR%\Scripts\python.exe"
set "MARKER=%VENV_DIR%\.requirements-installed"
set "REQ=requirements.txt"
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "TORCH_PIN=torch==2.15.0"
set "MIN_PY=3.11"

echo [setup] Autism Assistant - Windows launcher

rem --- (c) Python version floor: base interpreter, BEFORE any venv work -----
rem Checked first so a too-old Python fails without leaving a half-made .venv.
where py >nul 2>nul
if not errorlevel 1 goto :base_with_py
where python >nul 2>nul
if errorlevel 1 goto :fail_no_python
set "BASEPY=python"
goto :base_ready
:base_with_py
set "BASEPY=py -3"
:base_ready
%BASEPY% -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,11) else 1)"
if errorlevel 1 goto :fail_python_version

rem --- (b) virtual environment ----------------------------------------------
if exist "%PY%" goto :venv_ready
echo [setup] Creating virtual environment in %VENV_DIR% ...
%BASEPY% -m venv "%VENV_DIR%"
if errorlevel 1 goto :fail_venv_create
if not exist "%PY%" goto :fail_venv_create
:venv_ready

rem A pre-existing .venv may have been built with an older interpreter, so the
rem interpreter actually used is checked too.
"%PY%" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,11) else 1)"
if errorlevel 1 goto :fail_python_version

rem --- (d) CPU-only torch ----------------------------------------------------
rem Failures here include "torch not installed"; both outcomes mean install.
"%PY%" -c "import torch,sys; sys.exit(0 if torch.version.cuda is None else 1)"
if not errorlevel 1 goto :torch_ready
echo [setup] Installing CPU-only %TORCH_PIN% from %TORCH_INDEX% ...
"%PY%" -m pip install --index-url "%TORCH_INDEX%" "%TORCH_PIN%"
if errorlevel 1 goto :fail_torch_install
"%PY%" -c "import torch,sys; sys.exit(0 if torch.version.cuda is None else 1)"
if errorlevel 1 goto :fail_torch_not_cpu
:torch_ready

rem --- (e) pinned requirements, marker-gated ---------------------------------
"%PY%" -c "import os,sys; m=r'%MARKER%'; r=r'%REQ%'; sys.exit(0 if os.path.exists(m) and os.path.getmtime(m) >= os.path.getmtime(r) else 1)"
if not errorlevel 1 goto :req_ready
echo [setup] Installing pinned dependencies from %REQ% ...
"%PY%" -m pip install -r "%REQ%"
if errorlevel 1 goto :fail_req_install
type nul > "%MARKER%"
if errorlevel 1 goto :fail_marker
:req_ready

rem --- (f) cache environment, derived once from config.py --------------------
if defined AUTISM_CACHE_DIR goto :cache_ready
for /f "usebackq delims=" %%A in (`%PY% -c "from config import CACHE_DIR; print(CACHE_DIR)"`) do set "AUTISM_CACHE_DIR=%%A"
if not defined AUTISM_CACHE_DIR goto :fail_cache_resolve
:cache_ready
set "HF_HOME=%AUTISM_CACHE_DIR%\hf"
set "HF_HUB_CACHE=%HF_HOME%\hub"
set "SENTENCE_TRANSFORMERS_HOME=%HF_HOME%\sentence-transformers"
rem TRANSFORMERS_CACHE is intentionally NOT set: deprecated in transformers
rem 4.49.0 (src/transformers/utils/hub.py), removed in v5. HF_HOME replaces it.
echo [config] AUTISM_CACHE_DIR=%AUTISM_CACHE_DIR%
echo [config] HF_HOME=%HF_HOME%
echo [config] HF_HUB_CACHE=%HF_HUB_CACHE%
echo [config] SENTENCE_TRANSFORMERS_HOME=%SENTENCE_TRANSFORMERS_HOME%

rem --- (g) run ---------------------------------------------------------------
echo Starting Autism Assistant UI...
echo Open the local URL shown by Streamlit (usually http://localhost:8501)
"%PY%" -m streamlit run ui.py
if errorlevel 1 goto :fail_run
echo [ok] UI exited cleanly.
endlocal
exit /b 0

rem --- (h) failures: loud message, non-zero exit ------------------------------
:fail_no_python
echo [ERROR] No Python interpreter found on PATH. Install Python %MIN_PY% or newer.
goto :fail_exit
:fail_venv_create
echo [ERROR] Could not create the virtual environment in %VENV_DIR%.
goto :fail_exit
:fail_python_version
echo [ERROR] Python %MIN_PY% or newer is required (see the requirements.txt header).
goto :fail_exit
:fail_torch_install
echo [ERROR] Installing %TORCH_PIN% from %TORCH_INDEX% failed.
goto :fail_exit
:fail_torch_not_cpu
echo [ERROR] torch is still not a CPU build after install.
echo [ERROR] A CUDA torch was pulled instead; refusing to continue.
goto :fail_exit
:fail_req_install
echo [ERROR] "pip install -r %REQ%" failed.
goto :fail_exit
:fail_marker
echo [ERROR] Could not write the install marker %MARKER%.
goto :fail_exit
:fail_cache_resolve
echo [ERROR] Could not resolve CACHE_DIR from config.py.
echo [ERROR] Set AUTISM_CACHE_DIR explicitly and run again.
goto :fail_exit
:fail_run
echo [ERROR] The Streamlit UI exited with a non-zero status.
:fail_exit
endlocal & exit /b 1
