@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -u run_ppl.py
if errorlevel 1 (
    echo 运行中断，请检查上方的错误信息。
    pause
    exit /b 1
)
echo 运行完成，请打开上方路径中的 PPL.html。
pause
