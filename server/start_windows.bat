@echo off
setlocal EnableExtensions
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] uv is not installed.
    echo Install uv from PowerShell: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [Lumine2] Creating Python 3.11 virtual environment via uv...
    uv venv --python 3.11 --python-preference only-managed .venv
    if errorlevel 1 exit /b 1
)

echo [Lumine2] Syncing Windows CUDA 12.6 dependencies...
uv sync
if errorlevel 1 exit /b 1

if not exist "sash\kernels\prebuilt\lumine2_marlin_win64.dll" (
    echo [Lumine2] Prebuilt Marlin DLL not found; downloading from GitHub Releases...
    if not exist "sash\kernels\prebuilt" mkdir "sash\kernels\prebuilt"
    where curl.exe >nul 2>nul
    if not errorlevel 1 (
        curl.exe -fsSL "https://github.com/sho0501/Lumine2-sm80-4bit/releases/latest/download/lumine2_marlin_win64.dll" -o "sash\kernels\prebuilt\lumine2_marlin_win64.dll"
        curl.exe -fsSL "https://github.com/sho0501/Lumine2-sm80-4bit/releases/latest/download/lumine2_marlin_win64.dll.sha256" -o "sash\kernels\prebuilt\lumine2_marlin_win64.dll.sha256"
    )
    if exist "sash\kernels\prebuilt\lumine2_marlin_win64.dll" if exist "sash\kernels\prebuilt\lumine2_marlin_win64.dll.sha256" (
        ".venv\Scripts\python.exe" -c "import hashlib, pathlib, sys; d=pathlib.Path(r'sash\kernels\prebuilt\lumine2_marlin_win64.dll'); s=pathlib.Path(r'sash\kernels\prebuilt\lumine2_marlin_win64.dll.sha256'); exp=s.read_text(encoding='ascii').strip().split()[0].lower(); got=hashlib.sha256(d.read_bytes()).hexdigest().lower(); sys.exit(0 if got==exp else 1)"
        if errorlevel 1 (
            echo [WARN] SHA-256 verification failed for downloaded lumine2_marlin_win64.dll; deleting file.
            del /f /q "sash\kernels\prebuilt\lumine2_marlin_win64.dll" >nul 2>nul
        )
    )
    if not exist "sash\kernels\prebuilt\lumine2_marlin_win64.dll" (
        where gh >nul 2>nul
        if not errorlevel 1 (
            echo [Lumine2] curl download unavailable; trying GitHub CLI artifact fallback...
            gh run download -R sho0501/Lumine2-sm80-4bit -n lumine2-marlin-win64 -D sash\kernels\prebuilt >nul 2>nul
        )
    )
    if not exist "sash\kernels\prebuilt\lumine2_marlin_win64.dll" (
        echo [WARN] lumine2_marlin_win64.dll is still missing.
        echo        Download lumine2_marlin_win64.dll from:
        echo        https://github.com/sho0501/Lumine2-sm80-4bit/releases/latest
        echo        into: server\sash\kernels\prebuilt\lumine2_marlin_win64.dll
        echo        Continuing with W4A16 Triton/cuBLAS fallback...
    )
)

rem Safe 12 GB GPU defaults (~11.0 GB peak VRAM).
rem When co-running a game on 12 GB GPUs, run: set EMBED_TOKENS_CPU=1 (reduces VRAM to ~9.0 GB).
if not defined HF_HUB_DISABLE_XET set "HF_HUB_DISABLE_XET=1"
if not defined KV_CACHE_DTYPE set "KV_CACHE_DTYPE=fp8"
if not defined MAX_LEN set "MAX_LEN=16384"
if not defined MODEL_PATH set "MODEL_PATH=sho0501/Lumine2-EN-4bit-W4A16"

rem Fastest settings (vision-token pruning + STC-Cacher), applied only
rem when the variable is not already set in the environment:
rem   VISION_PRUNE_KEEP_RATIO=0.50  GeoPrune+STC-Pruner keep half the
rem                                 vision tokens (sink alpha 0.15).
rem   STC_CACHER_ENABLE=1           Reuse unchanged ViT patches across
rem                                 frames (active ratio 0.60).
rem To restore 100%% accuracy, set before launching:
rem   set VISION_PRUNE_KEEP_RATIO=1.0
rem   set STC_CACHER_ENABLE=0
rem To save VRAM when co-running a game, set EMBED_TOKENS_CPU=1
rem (see the note above; peak VRAM drops from ~11 GB to ~9 GB).
if not defined VISION_PRUNE_KEEP_RATIO set "VISION_PRUNE_KEEP_RATIO=0.50"
if not defined VISION_PRUNE_SINK_ALPHA set "VISION_PRUNE_SINK_ALPHA=0.15"
if not defined STC_CACHER_ENABLE set "STC_CACHER_ENABLE=1"
if not defined STC_CACHER_ACTIVE_RATIO set "STC_CACHER_ACTIVE_RATIO=0.60"

echo [Lumine2] Starting server (MODEL=%MODEL_PATH%, KV_CACHE_DTYPE=%KV_CACHE_DTYPE%, MAX_LEN=%MAX_LEN%)...
".venv\Scripts\python.exe" -m sash.server --model "%MODEL_PATH%" --host 127.0.0.1 --port 8000 %*
endlocal
