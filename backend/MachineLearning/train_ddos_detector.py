"""
Fixed DDoS Detection Training Script
Handles configuration loading and pipeline execution
"""

import argparse
import json
import asyncio
import sys
import os
from pathlib import Path
import logging

# Add the src directory to the Python path
current_dir = Path(__file__).parent
src_dir = current_dir / "src"
sys.path.extend([str(current_dir), str(src_dir)])

import importlib.util
import traceback

try:
    import torch
    TORCH_AVAILABLE = True
    try:
        GPU_AVAILABLE = torch.cuda.is_available()
    except Exception:
        GPU_AVAILABLE = False
except Exception:
    # torch not installed or import failed
    torch = None
    TORCH_AVAILABLE = False
    GPU_AVAILABLE = False

# Optional: create a safe device variable
if TORCH_AVAILABLE and GPU_AVAILABLE:
    try:
        DEVICE = torch.device("cuda")
    except Exception:
        DEVICE = torch.device("cpu")
else:
    # If torch not available, set DEVICE = None or keep a CPU-like sentinel
    DEVICE = None

current_dir = Path(__file__).parent
src_dir = current_dir / "src"
# prefer script folder first
sys.path.insert(0, str(current_dir))
sys.path.insert(0, str(src_dir))

try:
    # Try normal absolute import first
    from training_pipeline import DDoSTrainingPipeline
except Exception:
    # If that fails, attempt to load by file path so import-time errors are visible
    tp_path = current_dir / "training_pipeline.py"
    if tp_path.exists():
        try:
            spec = importlib.util.spec_from_file_location("training_pipeline", str(tp_path))
            training_pipeline = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(training_pipeline)
            DDoSTrainingPipeline = training_pipeline.DDoSTrainingPipeline
        except Exception as e:
            print("Error loading training_pipeline.py (exec_module failed):")
            traceback.print_exc()
            sys.exit(1)
    else:
        print("Error: training_pipeline.py not found at", tp_path)
        sys.exit(1)


def setup_comprehensive_logging():
    """Setup detailed logging for training pipeline"""
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
    )
    
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Setup main logger
    main_logger = logging.getLogger('ddos_detection')
    main_logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(simple_formatter)
    console_handler.setLevel(logging.INFO)
    
    # File handler
    file_handler = logging.FileHandler('ddos_training.log')
    file_handler.setFormatter(detailed_formatter)
    file_handler.setLevel(logging.DEBUG)
    
    # Add handlers if not already present
    if not main_logger.handlers:
        main_logger.addHandler(console_handler)
        main_logger.addHandler(file_handler)
    
    # Setup model loggers
    model_logger = logging.getLogger('models.tier_models')
    model_logger.setLevel(logging.INFO)
    
    return main_logger

def load_config(config_path: str) -> dict:
    """Load configuration from JSON file"""
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Configuration file not found: {config_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Invalid JSON in configuration file: {e}")
        sys.exit(1)

def normalize_config(config: dict) -> dict:
    """
    Normalize configuration to ensure backward compatibility
    Fixes the output_dir issue by extracting it from nested structure
    """
    normalized = config.copy()
    
    # Fix output_dir issue - extract from output_config if needed
    if 'output_dir' not in normalized and 'output_config' in normalized:
        if 'output_dir' in normalized['output_config']:
            normalized['output_dir'] = normalized['output_config']['output_dir']
    
    # Extract other nested configurations for easier access
    if 'training_config' in normalized:
        for key, value in normalized['training_config'].items():
            if key not in normalized:
                normalized[key] = value
    
    if 'model_config' in normalized:
        for key, value in normalized['model_config'].items():
            if key not in normalized:
                normalized[key] = value
    
    # Ensure required defaults
    normalized.setdefault('output_dir', 'results/default_training')
    normalized.setdefault('log_level', 'INFO')
    normalized.setdefault('max_samples_per_dataset', 50000)
    normalized.setdefault('test_size', 0.2)
    normalized.setdefault('enable_hpo', False)
    
    return normalized

def add_gpu_config(config: dict) -> dict:
    """
    Add GPU-specific configurations with safe torch import
    """
    logger = logging.getLogger(__name__)
    
    try:
        # Safe import of torch
        import torch
        use_gpu = torch.cuda.is_available()
        logger.info(f"PyTorch available: version={torch.__version__} | CUDA available: {use_gpu}")
        
        config.setdefault('use_gpu', use_gpu)
        config.setdefault('gpu_batch_size', 1000 if use_gpu else 200)
        config.setdefault('cpu_workers', min(4, os.cpu_count()))
        
        # Adjust batch size based on GPU memory
        if config['use_gpu'] and use_gpu:
            try:
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
                if gpu_memory_gb < 8:
                    config['gpu_batch_size'] = 500
                logger.info(f"GPU Memory: {gpu_memory_gb:.1f}GB, Batch size: {config['gpu_batch_size']}")
            except Exception as e:
                logger.warning(f"Could not get GPU memory info: {e}")
        
    except ImportError as e:
        logger.warning(f"PyTorch not available: {e}. Falling back to CPU-only configuration.")
        config.setdefault('use_gpu', False)
        config.setdefault('gpu_batch_size', 200)
        config.setdefault('cpu_workers', min(4, os.cpu_count()))
    except Exception as e:
        logger.warning(f"Error configuring GPU: {e}. Using CPU fallback.")
        config.setdefault('use_gpu', False)
        config.setdefault('gpu_batch_size', 200)
        config.setdefault('cpu_workers', min(4, os.cpu_count()))
    
    return config

def validate_data_paths(config: dict) -> bool:
    """Validate that data paths exist"""
    data_paths = config.get('data_paths', {})
    missing_paths = []
    
    for dataset_name, path in data_paths.items():
        if not os.path.exists(path):
            missing_paths.append(f"{dataset_name}: {path}")
    
    if missing_paths:
        print("Warning: The following data paths do not exist:")
        for path in missing_paths:
            print(f"  - {path}")
        return False
    return True

def setup_output_directory(output_dir: str):
    """Create output directory if it doesn't exist"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

def main():
    parser = argparse.ArgumentParser(description='Train DDoS Detection System')
    parser.add_argument('--config', required=True, help='Path to configuration file')
    parser.add_argument('--output_dir', help='Output directory (overrides config)')
    parser.add_argument('--log_level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], 
                       default='INFO', help='Logging level')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick training with reduced dataset size')
    parser.add_argument('--validate_only', action='store_true',
                       help='Only validate configuration and data paths')
    
    args = parser.parse_args()
    parser.add_argument('--output-dir', dest='output_dir', help='Output directory (hyphen form)')
    # Accept underscore form too (alias) and normalize to same dest
    parser.add_argument('--output_dir', dest='output_dir', help=argparse.SUPPRESS)

    # Accept both common log flag styles
    parser.add_argument('--log-level', '--log_level', dest='log_level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        default='INFO', help='Logging level')
    
    # Load and normalize configuration
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)
    config = normalize_config(config)  # Fix the structure
    
    # Setup basic logging first so add_gpu_config can log properly
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Add GPU config after logging is set up
    config = add_gpu_config(config)
    
    # Override config with command line arguments
    if args.output_dir:
        config['output_dir'] = args.output_dir
    
    if args.log_level:
        config['log_level'] = args.log_level
        if 'output_config' in config:
            config['output_config']['log_level'] = args.log_level
    
    if args.quick:
        config['max_samples_per_dataset'] = 5000
        config['enable_hpo'] = False
        if 'training_config' in config:
            config['training_config']['max_samples_per_dataset'] = 5000
        if 'model_config' in config:
            config['model_config']['enable_hpo'] = False
        if 'feature_engineering' in config:
            config['feature_engineering']['enable_graph_features'] = False
            config['feature_engineering']['enable_geo_enrichment'] = False
        print("Quick mode enabled: reduced dataset size and disabled complex features")
    
    # Debug: Print the config structure
    print(f"Configuration loaded successfully:")
    print(f"  Output directory: {config['output_dir']}")
    print(f"  Log level: {config.get('log_level', 'INFO')}")
    print(f"  Max samples: {config.get('max_samples_per_dataset', 'Not set')}")
    print(f"  GPU enabled: {config.get('use_gpu', False)}")
    
    # Validate configuration
    if not validate_data_paths(config):
        if not args.validate_only:
            response = input("Some data paths are missing. Continue anyway? (y/N): ")
            if response.lower() != 'y':
                sys.exit(1)
    
    if args.validate_only:
        print("Configuration validation complete.")
        return
    
    # Setup output directory
    output_dir = config['output_dir']
    setup_output_directory(output_dir)
    
    # Update logging to include file output
    logger = logging.getLogger()
    logger.handlers.clear()  # Clear existing handlers
    logger.setLevel(getattr(logging, config.get('log_level', 'INFO')))
    
    # Add file and console handlers
    file_handler = logging.FileHandler(Path(output_dir) / 'training.log')
    console_handler = logging.StreamHandler(sys.stdout)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logger.info("Starting DDoS Detection Training Pipeline")
    logger.info(f"Configuration: {args.config}")
    logger.info(f"Output directory: {output_dir}")
    
    # Create and run training pipeline
    try:
        pipeline = DDoSTrainingPipeline(config)
        
        # Run the async pipeline
        final_report = asyncio.run(pipeline.run_complete_pipeline())
        
        # Print summary
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Output directory: {output_dir}")
        print(f"Models saved: {final_report.get('models_saved', 'Unknown')}")
        print(f"Final accuracy: {final_report.get('final_accuracy', 'Unknown')}")
        print(f"Training time: {final_report.get('total_time', 'Unknown')}")
        print("="*60)
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        print("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        print(f"\nTraining failed: {e}")
        traceback.print_exc()
        sys.exit(1)
        
        
import argparse
import asyncio
import json
import sys
from pathlib import Path

def parse_cli_args():
    p = argparse.ArgumentParser(description="DDoS training pipeline launcher")
    p.add_argument('-c', '--config', type=str, default=None,
                   help='Path to JSON config file (optional)')
    p.add_argument('-m', '--mode', choices=['1','2','3','4'], default=None,
                   help='Pre-configured mode: 1=Fast,2=Standard,3=Production,4=Custom')
    p.add_argument('--output-dir', default='outputs', help='Output directory if config not provided')
    p.add_argument('--enable-hpo', action='store_true', help='Enable hyperparameter optimization')
    return p.parse_args()

def load_config_from_file(path: str) -> dict:
    try:
        with open(path, 'r') as fh:
            return json.load(fh)
    except Exception as e:
        raise RuntimeError(f"Failed to load config file {path}: {e}")

def make_default_config_for_mode(mode: str, output_dir: str) -> dict:
    # Tweak defaults as you like
    base = {
        "output_dir": output_dir,
        "enable_hpo": False,
        "log_level": "INFO",
        "dataset_config": "default",
        "max_samples_per_dataset": 500000,
    }
    if mode == '1':  # Fast
        base.update({"max_samples_per_dataset": 10000, "enable_hpo": False})
    elif mode == '2':  # Standard
        base.update({"max_samples_per_dataset": 100000, "enable_hpo": True})
    elif mode == '3':  # Production
        base.update({"max_samples_per_dataset": 500000, "enable_hpo": True})
    elif mode == '4':  # Custom
        base.update({"max_samples_per_dataset": 0})
    return base

if __name__ == '__main__':
    args = parse_cli_args()

    # Load config from file if specified
    if args.config:
        try:
            config = load_config_from_file(args.config)
        except Exception as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(2)
    else:
        # If user passed a numeric mode use defaults, otherwise fall back to production defaults
        mode = args.mode or '3'
        config = make_default_config_for_mode(mode, args.output_dir)

    # Respect explicit enable_hpo CLI flag (overrides config file/mode)
    if args.enable_hpo:
        config['enable_hpo'] = True

    # Ensure output_dir exists and is absolute Path string
    config['output_dir'] = str(Path(config.get('output_dir', args.output_dir)).resolve())

    # Create and run pipeline
    pipeline = DDoSTrainingPipeline(config)

    try:
        # Async run
        final_report = asyncio.run(pipeline.run_complete_pipeline())
    except Exception as e:
        # log exception using pipeline.logger if available, else print
        try:
            pipeline.logger.exception("Pipeline failed with exception")
        except Exception:
            import traceback
            print("Pipeline crashed:", file=sys.stderr)
            traceback.print_exc()
        sys.exit(1)

    # Optionally print/save final_report
    print("Pipeline finished; report keys:", list(final_report.keys()))


if __name__ == "__main__":
    
    
    def _ensure_str(x):
        if isinstance(x, bytes):
            try:
                return x.decode('utf-8')
            except Exception:
                return x.decode('latin-1', errors='replace')
        return x

    # Coerce common CLI args that may be bytes
    if args.config is not None:
        args.config = _ensure_str(args.config)
    if args.output_dir is not None:
        args.output_dir = _ensure_str(args.output_dir)
    # Add for any other arguments you use later:
    # args.log_level = _ensure_str(args.log_level)

    # Defensive: ensure args.config is string before printing/using
    if args.config is not None and not isinstance(args.config, str):
        args.config = str(args.config)
    main()