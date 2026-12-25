@echo off
setlocal
chcp 65001 >nul
rem 双击本文件按菜单训练。传入命令行参数时直接采用这些参数。
rem 使用项目自己的解释器，路径中有中文或空格也无须手动激活。
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo 未找到项目虚拟环境，请按 README.md 中的重建说明操作。
    pause
    exit /b 1
)
if "%~1"=="" (
    "%PY%" -X utf8 -u train.py --menu
    if errorlevel 1 (
        pause
        exit /b 1
    )
    pause
) else (
    "%PY%" -X utf8 -u train.py %*
    if errorlevel 1 exit /b 1
)
exit /b 0
