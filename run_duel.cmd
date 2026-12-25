@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
"%PY%" -X utf8 -u train_duel.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u score_duel.py
if errorlevel 1 goto failed
"%PY%" -X utf8 -u report_duel.py
if errorlevel 1 goto failed
echo 已完成，请打开上方路径中的 Duel.html。
pause
exit /b 0
:failed
echo 实验中断，请检查上面的错误信息。
pause
exit /b 1
