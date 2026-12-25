@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo 未找到项目虚拟环境，请参照 README.md。
    pause
    exit /b 1
)
echo 正在独立训练 24 个模型，全部停止后统一测试。
"%PY%" -X utf8 -u converge.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u score_convergence.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u report_convergence.py
if errorlevel 1 goto failed
echo 完成。请打开上方路径的 Convergence.html。
pause
exit /b 0
:failed
echo 实验中断，请查看上方错误信息。
pause
exit /b 1
