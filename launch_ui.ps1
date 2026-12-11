# ---------------------------------------------------------------------------
# Autism Assistant - Windows launcher (PowerShell).
# Kept in lockstep with launch_ui.bat: same venv, same CPU-torch check, same
# requirements marker, same cache environment variables. Edit both together.
# ---------------------------------------------------------------------------
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$VenvDir      = ".venv"
$Python       = Join-Path $VenvDir "Scripts\python.exe"
$Marker       = Join-Path $VenvDir ".requirements-installed"
$Requirements = "requirements.txt"
$TorchIndex   = "https://download.pytorch.org/whl/cpu"
$TorchPin     = "torch==2.15.0"
$MinPython    = "3.11"

function Assert-LastExit {
    param([string]$What)
    if ($LASTEXITCODE -ne 0) {
        throw "$What failed with exit code $LASTEXITCODE."
    }
}

try {
    Write-Host "[setup] Autism Assistant - Windows launcher (PowerShell)"

    # --- (c) Python version floor: base interpreter, BEFORE any venv work ----
    # Checked first so a too-old Python fails without leaving a half-made .venv.
    $base = $null
    $baseArgs = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $base = "py"
        $baseArgs = @("-3")
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $base = "python"
        $baseArgs = @()
    }
    else {
        throw "No Python interpreter found on PATH. Install Python $MinPython or newer."
    }
    & $base @baseArgs -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,11) else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Python $MinPython or newer is required (see the requirements.txt header)."
    }

    # --- (b) virtual environment --------------------------------------------
    if (-not (Test-Path -LiteralPath $Python)) {
        Write-Host "[setup] Creating virtual environment in $VenvDir ..."
        & $base @baseArgs -m venv $VenvDir
        Assert-LastExit "Creating the virtual environment"
        if (-not (Test-Path -LiteralPath $Python)) {
            throw "Virtual environment was not created at $Python."
        }
    }

    # A pre-existing .venv may have been built with an older interpreter, so the
    # interpreter actually used is checked too.
    & $Python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,11) else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Python $MinPython or newer is required (see the requirements.txt header)."
    }

    # --- (d) CPU-only torch --------------------------------------------------
    # A non-zero result here also covers "torch not installed"; both mean install.
    & $Python -c "import torch,sys; sys.exit(0 if torch.version.cuda is None else 1)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[setup] Installing CPU-only $TorchPin from $TorchIndex ..."
        & $Python -m pip install --index-url $TorchIndex $TorchPin
        Assert-LastExit "Installing CPU torch"
        & $Python -c "import torch,sys; sys.exit(0 if torch.version.cuda is None else 1)"
        if ($LASTEXITCODE -ne 0) {
            throw "torch is still not a CPU build after install. A CUDA torch was pulled instead; refusing to continue."
        }
    }

    # --- (e) pinned requirements, marker-gated -------------------------------
    & $Python -c "import os,sys; m=r'$Marker'; r=r'$Requirements'; sys.exit(0 if os.path.exists(m) and os.path.getmtime(m) >= os.path.getmtime(r) else 1)"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[setup] Installing pinned dependencies from $Requirements ..."
        & $Python -m pip install -r $Requirements
        Assert-LastExit "Installing pinned dependencies"
        New-Item -ItemType File -Path $Marker -Force | Out-Null
    }

    # --- (f) cache environment, derived once from config.py ------------------
    if (-not (Test-Path Env:AUTISM_CACHE_DIR)) {
        $resolved = @(& $Python -c "from config import CACHE_DIR; print(CACHE_DIR)")
        Assert-LastExit "Resolving CACHE_DIR from config.py"
        if ($resolved.Count -ne 1) {
            throw "config.py resolution printed $($resolved.Count) lines; expected exactly one. Set AUTISM_CACHE_DIR explicitly."
        }
        $root = ([string]$resolved[0]).Trim()
        if ([string]::IsNullOrWhiteSpace($root)) {
            throw "config.py returned an empty CACHE_DIR. Set AUTISM_CACHE_DIR explicitly."
        }
        $env:AUTISM_CACHE_DIR = $root
    }

    $env:HF_HOME = Join-Path $env:AUTISM_CACHE_DIR "hf"
    $env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
    $env:SENTENCE_TRANSFORMERS_HOME = Join-Path $env:HF_HOME "sentence-transformers"
    # TRANSFORMERS_CACHE is intentionally NOT set: deprecated in transformers
    # 4.49.0 (src/transformers/utils/hub.py), removed in v5. HF_HOME replaces it.

    Write-Host "[config] AUTISM_CACHE_DIR=$env:AUTISM_CACHE_DIR"
    Write-Host "[config] HF_HOME=$env:HF_HOME"
    Write-Host "[config] HF_HUB_CACHE=$env:HF_HUB_CACHE"
    Write-Host "[config] SENTENCE_TRANSFORMERS_HOME=$env:SENTENCE_TRANSFORMERS_HOME"

    # --- (g) run --------------------------------------------------------------
    Write-Host "Starting Autism Assistant UI..."
    Write-Host "Open the local URL shown by Streamlit (usually http://localhost:8501)"
    & $Python -m streamlit run ui.py
    if ($LASTEXITCODE -ne 0) {
        throw "The Streamlit UI exited with status $LASTEXITCODE."
    }

    Write-Host "[ok] UI exited cleanly."
    exit 0
}
catch {
    Write-Host "[ERROR] $($_.Exception.Message)"
    exit 1
}
