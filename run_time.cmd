@echo off
setlocal
chcp 65001 >nul
rem 在当前项目中双击运行，先测原版，再测参数量相同的对照，最后复核两次实验。
rem 训练期间为保证计时稳定，建议不要同时执行其他占用显卡的程序。
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo 未找到项目虚拟环境，请参照 TIME_README.md。
    pause
    exit /b 1
)
"%PY%" -X utf8 -u compare_time.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u compare_time.py --matched
if errorlevel 1 goto failed
"%PY%" -X utf8 summarize_time.py
if errorlevel 1 goto failed
echo 复核完成。最新两组结果目录中的 summary.csv 分别是两组汇总。
pause
exit /b 0
:failed
echo 运行中断，请查看上面的错误信息。
pause
exit /b 1
