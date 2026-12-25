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
"%PY%" -X utf8 -u dual_neuron.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u train_neuron.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u report_neuron.py
if errorlevel 1 goto failed
echo 完成。请打开上方路径的 Neurons.html。
pause
exit /b 0
:failed
echo 实验中断，请查看上方错误信息。
pause
exit /b 1
