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
echo 开始 20 次配对训练。全部达到停止条件后再做测试。
"%PY%" -X utf8 -u train_state.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u score_state.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u report_state.py
if errorlevel 1 goto failed
echo 完成。请打开上方路径的 State.html。
pause
exit /b 0
:failed
echo 实验中断，请查看上方错误信息。
pause
exit /b 1
