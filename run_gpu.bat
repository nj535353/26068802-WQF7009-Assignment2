@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  WQF7009 A2 - full VGG16 fine-tuning + LRP/Grad-CAM on local GPU
echo  Logs are written to xai-series\outputs\ . Do not close this window.
echo ============================================================
echo [1/6] GPU check
nvidia-smi
if errorlevel 1 echo WARNING: nvidia-smi not found - NVIDIA driver may be missing.
set PY=python
where py >nul 2>nul && set PY=py -3
echo [2/6] Creating virtual environment .venv_gpu
if not exist .venv_gpu\Scripts\python.exe %PY% -m venv .venv_gpu
if not exist .venv_gpu\Scripts\python.exe (echo ERROR: could not create venv - is Python installed? & pause & exit /b 1)
set VPY=%~dp0.venv_gpu\Scripts\python.exe
"%VPY%" -m pip install --upgrade pip
echo [3/6] Installing CUDA PyTorch 2.5.1 (cu124, compatible with the Anaconda VC++ runtime)
"%VPY%" -c "import torch" >nul 2>nul
if errorlevel 1 "%VPY%" -m pip uninstall -y torch torchvision
"%VPY%" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"%VPY%" -m pip install matplotlib scikit-learn scikit-image scipy pandas pillow
"%VPY%" -c "import torch;ok=torch.cuda.is_available();print('torch',torch.__version__,'CUDA',ok,torch.cuda.get_device_name(0) if ok else 'NO GPU')" > outputs_gpu_check.txt 2>&1
type outputs_gpu_check.txt
"%VPY%" -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (echo ERROR: PyTorch cannot see the GPU. Send outputs_gpu_check.txt to Claude. & pause & exit /b 1)
cd xai-series
if not exist outputs mkdir outputs
if exist outputs\train_log.txt move /y outputs\train_log.txt outputs\train_log_attempt1_bs32_fp32.txt
set NUM_WORKERS=0
set BATCH=16
set AMP=1
set PYTHONIOENCODING=utf-8
echo [4/6] Data checks
"%VPY%" -u check_data.py > outputs\data_check_log.txt 2>&1
echo [5/6] Training (about 10-20 min) - progress in xai-series\outputs\train_log.txt
"%VPY%" -u 05_lrp_brain_train_gpu.py > outputs\train_log.txt 2>&1
if errorlevel 1 (echo ERROR in training, see outputs\train_log.txt & pause & exit /b 1)
"%VPY%" -u 05_lrp_brain_eval.py > outputs\eval_log.txt 2>&1
echo [6/6] LRP + Grad-CAM + explanation metrics
"%VPY%" -u 05_lrp_brain_xai.py all > outputs\xai_log.txt 2>&1
if errorlevel 1 (echo ERROR in XAI, see outputs\xai_log.txt & pause & exit /b 1)
"%VPY%" -c "import torch,torchvision,numpy,scipy,skimage,sklearn,matplotlib,sys;print(sys.version);print('torch',torch.__version__,'torchvision',torchvision.__version__,'numpy',numpy.__version__,'scipy',scipy.__version__,'skimage',skimage.__version__,'sklearn',sklearn.__version__,'matplotlib',matplotlib.__version__);print(torch.cuda.get_device_name(0))" > outputs\env.txt 2>&1
echo ALL_DONE > outputs\DONE.txt
echo ============================================================
echo  Finished. Tell Claude it is done.
echo ============================================================
pause
