@echo off
rem One-time setup on Windows: a private Python environment in .env, with everything the robot needs.
setlocal
cd /d "%~dp0.."
set "CONDA=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not exist "%CONDA%" set "CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not exist "%CONDA%" (
  echo Conda was not found. Install Anaconda or Miniconda first.
  pause
  exit /b 1
)
if not exist ".env\python.exe" (
  echo Creating the environment. This takes a few minutes...
  call "%CONDA%" create -y -p "%CD%\.env" -c conda-forge --override-channels python=3.12 pip vc14_runtime || goto fail
)
call "%CONDA%" activate "%CD%\.env" || goto fail
python -m pip install --upgrade -r requirements.txt || goto fail
echo Downloading the speech model (only once, several hundred MB)...
python -c "import os; from faster_whisper import WhisperModel; size = os.environ.get('WHISPER_MODEL') or ('small.en' if (os.cpu_count() or 4) >= 8 else 'base.en'); WhisperModel(size, device='cpu', compute_type='int8')" || goto fail
echo.
echo Ready. Double-click run.bat to start the robot.
if not "%1"=="nopause" pause
exit /b 0
:fail
echo.
echo Setup failed. The messages above say why.
pause
exit /b 1
