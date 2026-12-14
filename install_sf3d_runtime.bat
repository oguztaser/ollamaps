@echo off
title Stable Fast 3D (SF3D) Runtime Kurulumu
setlocal enabledelayedexpansion

echo ========================================
echo    STABLE FAST 3D (SF3D) KURULUMU
echo ========================================
echo.
echo Not: Windows'ta texture_baker ve uv_unwrapper derlemesi icin
echo Visual Studio 2022 (C++ Desktop Development) ve Git gereklidir.
echo.

where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [HATA] Git bulunamadi. Lutfen Git for Windows yukleyin: https://git-scm.com/download/win
    pause
    exit /b 1
)

if exist ".venv\Scripts\activate.bat" (
    echo .venv ortami aktif ediliyor...
    call .venv\Scripts\activate.bat
) else (
    echo Uyari: .venv bulunamadi, sistem Python kullanilacak.
)

set "RUNTIME_DIR=%USERPROFILE%\.ollamaps\runtimes\stable-fast-3d"
if not exist "%USERPROFILE%\.ollamaps\runtimes" mkdir "%USERPROFILE%\.ollamaps\runtimes"

if not exist "%RUNTIME_DIR%\sf3d\system.py" (
    echo [1/3] Stability-AI/stable-fast-3d indiriliyor...
    git clone --depth 1 https://github.com/Stability-AI/stable-fast-3d.git "%RUNTIME_DIR%"
    if %errorlevel% neq 0 (
        echo [HATA] Git clone basarisiz oldu.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Mevcut SF3D deposu guncelleniyor...
    git -C "%RUNTIME_DIR%" pull --ff-only
)

echo [2/3] Derleme araclari hazirlaniyor (torch uyumlu setuptools + cmake/ninja)...
python -m pip install -U "setuptools>=77.0.3" wheel ninja cmake pybind11 scikit-build-core

echo [3/3] SF3D bagimliliklari kuruluyor (--no-build-isolation)...
pushd "%RUNTIME_DIR%"
python -m pip install --no-build-isolation -r requirements.txt
set "PIP_ERR=%errorlevel%"
popd

if %PIP_ERR% neq 0 (
    echo.
    echo [HATA] Bagimlilik kurulumu basarisiz oldu.
    echo Windows'ta C++ uzantilari icin Visual Studio 2022 C++ Build Tools gereklidir.
    echo Alternatif olarak Ollamaps icinden 'openai/shap-e-img2img' modelini kullanabilirsiniz.
    pause
    exit /b 1
)

echo.
echo ========================================
echo   SF3D RUNTIME KURULUMU TAMAMLANDI!
echo ========================================
echo Ollamaps'i baslatip stabilityai/stable-fast-3d modelini kullanabilirsiniz.
pause
exit /b 0
