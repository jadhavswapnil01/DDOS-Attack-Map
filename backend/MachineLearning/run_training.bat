@echo off
REM =============================================================================
REM DDoS Detection Training Scripts for Windows
REM =============================================================================

echo Choose training configuration:
echo 1. Fast Training (Development - 10K samples, no HPO)
echo 2. Standard Training (100K samples, basic HPO)  
echo 3. Production Training (500K samples, full features)
echo 4. Custom configuration
echo.

set /p choice="Enter choice (1-4): "

if "%choice%"=="1" (
    echo Starting Fast Training...
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend"
    venv\Scripts\activate
    conda activate dgl118
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning"
    python train_ddos_detector.py --config configs/fast_training.json --output_dir results/fast_run --log_level INFO --quick
    goto :end
)

if "%choice%"=="2" (
    echo Starting Standard Training...
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend"
    venv\Scripts\activate
    conda activate dgl118
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning"
    python train_ddos_detector.py --config configs/standard_training.json --output_dir results/standard_run --log_level INFO
    goto :end
)

if "%choice%"=="3" (
    echo Starting Production Training...
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend"
    venv\Scripts\activate
    conda activate dgl118
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning"
    python "train_ddos_detector.py" --config "configs\production_training.json" --output-dir results/production_run 
    goto :end
)

if "%choice%"=="4" (
    set /p config_path="Enter path to custom config file: "
    set /p output_dir="Enter output directory: "
    echo Starting Custom Training...
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend"
    venv\Scripts\activate
    conda activate dgl118
    cd "C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning"
    python train_ddos_detector.py --config "%config_path%" --output_dir "%output_dir%" --log_level INFO
    goto :end
)

echo Invalid choice. Please run again.

:end
pause

REM =============================================================================
REM Individual training commands (uncomment to use directly)
REM =============================================================================

REM Fast development training (5-10 minutes)
REM python train_ddos_detector.py --config configs/fast_training.json --output_dir results/dev_run --quick

REM Standard training (30-60 minutes)  
REM python train_ddos_detector.py --config configs/standard_training.json --output_dir results/standard_run

REM Production training (2-4 hours)
REM python train_ddos_detector.py --config configs/production_training.json --output_dir results/prod_run

REM Validation only (check config and data paths)
REM python train_ddos_detector.py --config configs/standard_training.json --validate_only

REM Resume training with MLflow tracking
REM set MLFLOW_TRACKING_URI=sqlite:///mlflow.db
REM python train_ddos_detector.py --config configs/production_training.json --output_dir results/mlflow_run