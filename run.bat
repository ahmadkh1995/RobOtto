@echo off
rem Starts the robot. Runs the setup first if it has not been done yet.
setlocal
cd /d "%~dp0"
if not exist ".env\python.exe" call scripts\setup.bat nopause || exit /b 1
set "CONDA=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not exist "%CONDA%" set "CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"
call "%CONDA%" activate "%CD%\.env" || goto fail
python -m robotto || goto fail
exit /b 0
:fail
echo.
echo The robot stopped with an error. The messages above say why.
pause
exit /b 1
