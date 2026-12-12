@echo off
setlocal
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if errorlevel 1 exit /b 1
)
pushd "%~dp0"
if not exist build mkdir build
nvcc -O3 -std=c++17 -arch=sm_86 --shared --cudart static -Xcompiler /utf-8 softmax.cu -o build\softmax3060.dll
set "build_status=%ERRORLEVEL%"
popd
exit /b %build_status%
