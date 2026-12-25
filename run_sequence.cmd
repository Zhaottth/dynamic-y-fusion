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
echo 正在测试 RNN、LSTM 和 Transformer，合计 48 次训练。
"%PY%" -X utf8 -u compare_sequence.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u profile_sequence.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u report_sequence.py
if errorlevel 1 goto failed
echo 完成。请打开上方路径的 Sequence.html。
pause
exit /b 0
:failed
echo 实验中断，请查看上方错误信息。
pause
exit /b 1
