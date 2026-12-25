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
echo 正在比较普通、A、B、C。训练约需 6 分钟，随后测量推理耗时与显存。
"%PY%" -X utf8 -u compare_abc.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u profile_abc.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u report_abc.py
if errorlevel 1 goto failed
echo 完成。请打开上方路径的 ABC.html。
pause
exit /b 0
:failed
echo 实验中断，请查看上方错误信息。
pause
exit /b 1
