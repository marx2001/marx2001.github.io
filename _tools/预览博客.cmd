@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON_EXE=python"
if exist "C:\ProgramData\Anaconda3\python.exe" set "PYTHON_EXE=C:\ProgramData\Anaconda3\python.exe"
"%PYTHON_EXE%" -X utf8 -B "_tools\blog.py" preview
set "result=%errorlevel%"
pause
exit /b %result%
