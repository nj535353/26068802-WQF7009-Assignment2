@echo off
chcp 65001 >nul
cd /d "%~dp0"
title WQF7009 A2 - local evidence run (read-only)
echo ============================================================================
echo  WQF7009 Assignment 2 - local evidence run
echo  Read-only: uses the saved model; does NOT retrain and does NOT change outputs\
echo  After each section: take a screenshot, then press any key to continue.
echo ============================================================================
echo [0] Preparing Python environment (.venv_gpu) ...
set PY=python
where py >nul 2>nul && set PY=py -3
if not exist .venv_gpu\Scripts\python.exe (
  %PY% -m venv .venv_gpu
  .venv_gpu\Scripts\python.exe -m pip install --upgrade pip
  .venv_gpu\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
  .venv_gpu\Scripts\python.exe -m pip install matplotlib scikit-learn scikit-image scipy pandas pillow
)
set VPY=%~dp0.venv_gpu\Scripts\python.exe
"%VPY%" -c "import torch;assert torch.cuda.is_available()" >nul 2>nul
if errorlevel 1 (echo ERROR: environment not ready or GPU not visible - tell Claude & pause & exit /b 1)
set PYTHONIOENCODING=utf-8
cls
echo ============================================================================
echo  [1] This machine and its GPU
echo  date: %date%  time: %time%   computer: %COMPUTERNAME%   user: %USERNAME%
echo  folder: %cd%
echo ============================================================================
if exist C:\Windows\System32\nvidia-smi.exe (C:\Windows\System32\nvidia-smi.exe) else ("%VPY%" -c "import torch;p=torch.cuda.get_device_properties(0);print('GPU (via PyTorch):',p.name,round(p.total_memory/2**30,1),'GB, CUDA',torch.version.cuda)")
echo.
echo [1] done - screenshot, then press any key
pause >nul
cls
echo ============================================================================
echo  [2] Dataset download record (git) and stored dataset
echo ============================================================================
where git >nul 2>nul
if errorlevel 1 (
  echo git is not installed on this PC - skipping the fresh clone.
) else (
  if not exist evidence_git_clone git clone --depth 1 https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet evidence_git_clone
  echo $ git -C evidence_git_clone remote get-url origin
  git -C evidence_git_clone remote get-url origin
  echo $ git -C evidence_git_clone log -1 --format="%%H %%ad %%s"
  git -C evidence_git_clone log -1 --format="%%H %%ad %%s"
)
cd xai-series
"%VPY%" evidence_demo.py dataset
echo.
echo [2] done - screenshot, then press any key
pause >nul
cls
"%VPY%" evidence_demo.py loader
echo.
echo [3] done - screenshot, then press any key
pause >nul
cls
"%VPY%" evidence_demo.py starter_eps
echo.
echo [4] done - screenshot, then press any key
pause >nul
cls
"%VPY%" evidence_demo.py lrp
echo.
echo [5] done - screenshot (also open xai-series\outputs_evidence\caseA_rerun.png), then press any key
pause >nul
cls
"%VPY%" evidence_demo.py gradcam
echo.
echo [6] done - screenshot, then press any key
pause >nul
cls
echo ============================================================================
echo  [7] Local training record and environment (Appendix A)
echo  computer: %COMPUTERNAME%   folder: %cd%
echo ============================================================================
echo --- outputs\env.txt ---
type outputs\env.txt
echo --- outputs\train_log.txt (epochs) ---
C:\Windows\System32\findstr.exe /c:"device" /c:"batch" /c:"epoch" /c:"test acc" outputs\train_log.txt
echo --- files in outputs\ ---
dir /-c outputs 
echo.
echo ============================================================================
echo  All sections finished. Send the screenshots to Claude.
echo ============================================================================
pause
