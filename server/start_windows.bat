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
    echo [Lumine2] Prebuilt Marlin DLL not found at sash\kernels\prebuilt\lumine2_marlin_win64.dll
    where gh >nul 2>nul
    if not errorlevel 1 (
        echo [Lumine2] Attempting to download lumine2-marlin-win64 artifact via GitHub CLI...
        if not exist "sash\kernels\prebuilt" mkdir "sash\kernels\prebuilt"
        gh run download -R sho0501/Lumine2-sm80-4bit -n lumine2-marlin-win64 -D sash\kernels\prebuilt >nul 2>nul
    )
    if not exist "sash\kernels\prebuilt\lumine2_marlin_win64.dll" (
        echo [WARN] lumine2_marlin_win64.dll is still missing.
        echo        Download artifact "lumine2-marlin-win64" from:
        echo        https://github.com/sho0501/Lumine2-sm80-4bit/actions/workflows/build-marlin-windows.yml
        echo        and extract lumine2_marlin_win64.dll into: server\sash\kernels\prebuilt\
        echo        Continuing with W4A16 Triton/cuBLAS fallback...
    )
)

if not defined HF_HUB_DISABLE_XET set "HF_HUB_DISABLE_XET=1"
if not defined KV_CACHE_DTYPE set "KV_CACHE_DTYPE=fp8"
if not defined MAX_LEN set "MAX_LEN=32768"
if not defined MODEL_PATH set "MODEL_PATH=sho0501/Lumine2-EN-W4A16"

echo [Lumine2] Starting server (MODEL=%MODEL_PATH%, KV_CACHE_DTYPE=%KV_CACHE_DTYPE%, MAX_LEN=%MAX_LEN%)...
".venv\Scripts\python.exe" -m sash.server --model "%MODEL_PATH%" --host 127.0.0.1 --port 8000 %*
endlocal
