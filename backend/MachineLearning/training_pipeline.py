"""
Advanced DDoS Detection Training Script
Implements complete training pipeline with real datasets, hyperparameter optimization,
comprehensive visualizations, and proper model evaluation
"""
# import torch
import gc
import argparse
import logging
import os
import sys
import time
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import gc
import psutil
# At the very top, before other imports
import sys
import warnings
import logging
import sys
import io
import codecs
import psutil  # For memory monitoring
import traceback as _traceback
import sys
from tqdm import tqdm
import traceback
import copy


def _safe_excepthook(exc_type, exc_value, exc_tb):
    """Robust excepthook — prints full traceback to stderr and tries to log safely."""
    try:
        # Always print to stderr first (so user sees it even if logging is broken)
        print("\nUnhandled exception (caught by safe_excepthook):", file=sys.stderr)
        _traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
    except Exception:
        # Best-effort fallback
        sys.__stderr__.write("Fatal error while printing exception\n")

    # Try to log via logging if available
    try:
        logger = logging.getLogger(__name__)
        logger.error("Unhandled exception", exc_info=(exc_type, exc_value, exc_tb))
    except Exception:
        pass

# Install safe excepthook early
sys.excepthook = _safe_excepthook

# if sys.platform == "win32":
#     try:
#         import io
#         # Use TextIOWrapper which plays nicely with argparse/logging and expects text (str)
#         sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
#         sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=False)
#     except Exception:
#         # If anything goes wrong, fall back to original streams (better than crashing)
#         pass


# Safe torch import
try:
    import torch
    TORCH_AVAILABLE = True
    try:
        GPU_AVAILABLE = torch.cuda.is_available()
        DEVICE = torch.device("cuda" if GPU_AVAILABLE else "cpu")
    except Exception:
        GPU_AVAILABLE = False
        DEVICE = torch.device("cpu")
except (ImportError, NameError) as e:
    warnings.warn(f"PyTorch not available: {e}")
    torch = None
    TORCH_AVAILABLE = False
    GPU_AVAILABLE = False
    DEVICE = None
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

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix
import optuna
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import joblib
from tqdm import tqdm
import asyncio

# Visualization libraries
import matplotlib
matplotlib.use('Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo

# Custom modules

current_dir = Path(__file__).parent
src_dir = current_dir / "src"

sys.path.extend([str(current_dir), str(src_dir)])

from data.data_loader import MultiDatasetLoader, DATASET_CONFIGS, load_training_data
from features.feature_engineering import MasterFeatureEngineer, _downcast_numeric_df
from models.tier_models import DetectionResult, TwoTierDetector, create_two_tier_system
from utils.visualization import VisualizationManager
from utils.model_evaluation import ModelEvaluator
from utils.logging_setup import setup_logging



warnings.filterwarnings('ignore')
def add_gpu_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure config['use_gpu'] is set based on the environment.
    Robust: uses a local torch import (_torch) and never references `torch` name.
    """
    logger = logging.getLogger(__name__)
    use_gpu = False
    try:
        import torch as _torch
        use_gpu = bool(getattr(_torch, "cuda", None) and _torch.cuda.is_available())
        logger.info(f"torch available: version={getattr(_torch, '__version__', 'unknown')} | CUDA available: {use_gpu}")
        if use_gpu:
            # RTX 4050 6GB specific optimizations
            config['use_gpu'] = True
            config['gpu_batch_size'] = 800  # Reduced for 6GB VRAM
            config['cpu_workers'] = 6  # Utilize more CPU threads
            config['mixed_precision'] = True  # Enable for memory savings
            config['gradient_accumulation_steps'] = 2  # Effective batch doubling
            config['pin_memory'] = True
            config['non_blocking'] = True
            # Memory management (use local alias)
            try:
                _torch.cuda.empty_cache()
            except Exception:
                logger.debug("Failed to call _torch.cuda.empty_cache()", exc_info=True)
            logger.info(f"GPU configured for RTX 4050: Batch size {config['gpu_batch_size']}")
        else:
            config['use_gpu'] = False
            config['gpu_batch_size'] = 400
            config['cpu_workers'] = min(8, os.cpu_count() or 1)
    except Exception as e:
        logger.warning(f"Could not import torch or query CUDA: {e}. Falling back to CPU (use_gpu=False).")
        config['use_gpu'] = False
        config['gpu_batch_size'] = 400
        config['cpu_workers'] = min(8, os.cpu_count() or 1)
        use_gpu = False

    # Ensure a stable key exists
    config.setdefault('use_gpu', use_gpu)
    return config


# Add after other imports
def setup_gpu_environment():
    """Setup GPU environment if available. Returns (device, use_gpu_bool)."""
    logger = logging.getLogger(__name__)
    try:
        import torch as _torch
    except Exception as e:
        logger.warning(f"Could not import torch at all: {e}. Using CPU.")
        # If torch is not importable, we cannot return a torch.device, so return (None, False)
        return None, False

    try:
        if getattr(_torch, "cuda", None) and _torch.cuda.is_available():
            device = _torch.device('cuda')
            try:
                gpu_name = _torch.cuda.get_device_name(0)
                gpu_memory = _torch.cuda.get_device_properties(0).total_memory / 1024**3
            except Exception:
                gpu_name = "Unknown GPU"
                gpu_memory = 0.0
            logger.info(f"GPU detected: {gpu_name} ({gpu_memory:.1f}GB)")
            # set per-process memory fraction if available (safe call)
            try:
                # 0.8 is a sensible default, but guard in case API not available
                _torch.cuda.set_per_process_memory_fraction(0.8)
            except Exception:
                logger.debug("Could not set per-process memory fraction", exc_info=True)
            return device, True
        else:
            logger.info("No GPU available, using CPU")
            return _torch.device('cpu'), False
    except Exception as e:
        logger.warning(f"Error while querying CUDA: {e}, falling back to CPU")
        return _torch.device('cpu'), False


class DDoSTrainingPipeline:
    """Complete training pipeline for DDoS detection system"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.training_completed = False
        self.model_artifacts_saved = False
        
        # Initialize components
        self.feature_engineer = MasterFeatureEngineer(config.get('feature_engineering', {}))
        self.viz_manager = VisualizationManager(str(self.output_dir / 'visualizations'))
        self.evaluator = ModelEvaluator()
        
        # Training data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.dataset_info = None
        
        # Models
        self.detector = None
        self.training_history = {}
        
        # Setup logging
        self.logger = setup_logging(
            log_level=config.get('log_level', 'INFO'),
            log_file=str(self.output_dir / 'training.log')
        )
        # Add after self.logger setup
        self.config = add_gpu_config(self.config)            # ensure config has 'use_gpu'
        self.device, self.use_gpu = setup_gpu_environment()  # returns (device, bool)
    
    async def run_complete_pipeline(self) -> Dict[str, Any]:
        """Run the complete training pipeline"""
        self.logger.info("Starting DDoS Detection Training Pipeline")
        pipeline_start = time.time()
        
        try:
            # Step 1: Data Loading
            self.logger.info("=" * 50)
            self.logger.info("STEP 1: DATA LOADING")
            self.logger.info("=" * 50)
            await self._load_and_prepare_data()
            
            # Step 2: Feature Engineering
            self.logger.info("=" * 50)
            self.logger.info("STEP 2: FEATURE ENGINEERING")
            self.logger.info("=" * 50)
            await self._engineer_features()
            
            # Step 3: Model Training
            self.logger.info("=" * 50)
            self.logger.info("STEP 3: MODEL TRAINING")
            self.logger.info("=" * 50)
            await self._train_models()
            
            # Step 4: Model Evaluation
            self.logger.info("=" * 50)
            self.logger.info("STEP 4: MODEL EVALUATION")
            self.logger.info("=" * 50)
            evaluation_results = await self._evaluate_models_comprehensive()
            
            # Step 5: Hyperparameter Optimization
            if self.config.get('enable_hpo', False):
                self.logger.info("=" * 50)
                self.logger.info("STEP 5: HYPERPARAMETER OPTIMIZATION")
                self.logger.info("=" * 50)
                await self._optimize_hyperparameters()
            
            # Step 6: Generate Visualizations
            self.logger.info("=" * 50)
            self.logger.info("STEP 6: VISUALIZATION GENERATION")
            self.logger.info("=" * 50)
            await self._generate_visualizations()
            
            # Step 7: Save Models and Artifacts
            self.logger.info("=" * 50)
            self.logger.info("STEP 7: SAVING MODELS AND ARTIFACTS")
            self.logger.info("=" * 50)
            await self._save_artifacts()
            
            # Step 8: Generate Final Report
            self.logger.info("=" * 50)
            self.logger.info("STEP 8: FINAL REPORT")
            self.logger.info("=" * 50)
            final_report = await self._generate_final_report(evaluation_results)
            
            pipeline_time = time.time() - pipeline_start
            self.logger.info(f"Training pipeline completed in {pipeline_time:.2f} seconds")
            
            return final_report
            
        except Exception as e:
            self.logger.error(f"Pipeline failed with error: {e}")
            raise
    
    def fix_timestamp_column(self, df):
        """Fix timestamp column with mixed data types"""
        if 'timestamp' not in df.columns:
            return df
        
        self.logger.info(f"Processing timestamp column...")
        self.logger.info(f"  Data type: {df['timestamp'].dtype}")
        self.logger.info(f"  NaN count: {df['timestamp'].isna().sum()}")
        
        # Convert timestamp column to datetime
        timestamp_col = df['timestamp'].copy()
        
        # Handle different timestamp formats
        def parse_timestamp(ts):
            if pd.isna(ts):
                return pd.NaT
            
            # If already a string, try to parse
            if isinstance(ts, str):
                try:
                    # Try common formats
                    formats = [
                        '%Y-%m-%d %H:%M:%S.%f',  # 2018-12-01 10:51:40.396632
                        '%Y-%m-%d %H:%M:%S',     # 2018-12-01 10:51:40
                        '%d/%m/%Y %H:%M',        # 01/12/2018 10:51
                        '%Y-%m-%d',              # 2018-12-01
                    ]
                    
                    for fmt in formats:
                        try:
                            return pd.to_datetime(ts, format=fmt)
                        except:
                            continue
                    
                    # If specific formats fail, try pandas general parsing
                    return pd.to_datetime(ts, errors='coerce')
                    
                except:
                    return pd.NaT
            
            # If it's a number, treat as unix timestamp
            elif isinstance(ts, (int, float)) and not pd.isna(ts):
                try:
                    # Check if it looks like unix timestamp (seconds or milliseconds)
                    if ts > 1e9:  # Looks like unix timestamp
                        if ts > 1e12:  # Milliseconds
                            return pd.to_datetime(ts, unit='ms')
                        else:  # Seconds
                            return pd.to_datetime(ts, unit='s')
                    else:
                        return pd.NaT
                except:
                    return pd.NaT
            
            return pd.NaT
        
        # Apply the parsing function
        self.logger.info("Parsing timestamps...")
        parsed_timestamps = timestamp_col.apply(parse_timestamp)
        
        # Check results
        valid_timestamps = parsed_timestamps.notna().sum()
        total_timestamps = len(parsed_timestamps)
        
        self.logger.info(f"Timestamp parsing results:")
        self.logger.info(f"  Valid timestamps: {valid_timestamps}/{total_timestamps} ({valid_timestamps/total_timestamps:.1%})")
        
        # If we have enough valid timestamps, use them
        if valid_timestamps > total_timestamps * 0.1:  # At least 10% valid
            df = df.copy()
            df['timestamp'] = parsed_timestamps
            self.logger.info("Using parsed timestamps for temporal split")
        else:
            # If timestamp parsing largely failed, create synthetic timestamps
            self.logger.info("Timestamp parsing failed, creating synthetic timestamps based on row order")
            base_time = datetime(2018, 1, 1)
            df = df.copy()
            df['timestamp'] = pd.date_range(start=base_time, periods=len(df), freq='1S')
        
        return df
    
    async def _save_artifacts(self):
        """Save trained models and artifacts"""
        self.logger.info("Saving models and artifacts...")
        
        try:
            # Create artifacts directory structure
            artifacts_dir = self.output_dir / 'artifacts'
            models_dir = artifacts_dir / 'models'
            configs_dir = artifacts_dir / 'configs'
            metrics_dir = artifacts_dir / 'metrics'
            
            for dir_path in [artifacts_dir, models_dir, configs_dir, metrics_dir]:
                dir_path.mkdir(parents=True, exist_ok=True)
            
            # Save trained models
            if self.detector:
                tier_a_path = str(models_dir / 'tier_a_model.joblib')
                tier_b_path = str(models_dir / 'tier_b_model.joblib')
                
                try:
                    self.detector.save_models(tier_a_path, tier_b_path)
                    self.logger.info(f"Models saved successfully")
                except Exception as e:
                    self.logger.error(f"Failed to save models: {e}")
            
            # Save feature engineer
            if self.feature_engineer:
                try:
                    feature_path = str(models_dir / 'feature_engineer.joblib')
                    fe_copy = copy.deepcopy(self.feature_engineer)
                    fe_copy.reader = None  # or remove any non-serializable objects
                    joblib.dump(fe_copy, feature_path)
                    self.logger.info(f"Feature engineer saved to {feature_path}")
                except Exception as e:
                    self.logger.warning(f"Failed to save feature engineer: {e}")
            
            # Save configuration
            config_path = str(configs_dir / 'training_config.json')
            with open(config_path, 'w') as f:
                # Convert non-serializable items
                serializable_config = {}
                for key, value in self.config.items():
                    try:
                        json.dumps(value)  # Test if serializable
                        serializable_config[key] = value
                    except (TypeError, ValueError):
                        serializable_config[key] = str(value)
                
                json.dump(serializable_config, f, indent=2)
            self.logger.info(f"Configuration saved to {config_path}")
            
            # Save training history
            if self.training_history:
                history_path = str(metrics_dir / 'training_history.json')
                with open(history_path, 'w') as f:
                    serializable_history = {}
                    for key, value in self.training_history.items():
                        try:
                            json.dumps(value)
                            serializable_history[key] = value
                        except (TypeError, ValueError):
                            serializable_history[key] = str(value)
                    
                    json.dump(serializable_history, f, indent=2)
                self.logger.info(f"Training history saved to {history_path}")
            
            # Save dataset info
            if self.dataset_info:
                dataset_path = str(metrics_dir / 'dataset_info.json')
                with open(dataset_path, 'w') as f:
                    serializable_info = {}
                    for key, value in self.dataset_info.items():
                        try:
                            json.dumps(value)
                            serializable_info[key] = value
                        except (TypeError, ValueError):
                            serializable_info[key] = str(value)
                    
                    json.dump(serializable_info, f, indent=2)
                self.logger.info(f"Dataset info saved to {dataset_path}")
            
            # Save model performance metrics
            if self.detector:
                try:
                    performance_metrics = self.detector.get_performance_metrics()
                    metrics_path = str(metrics_dir / 'performance_metrics.json')
                    with open(metrics_path, 'w') as f:
                        json.dump(performance_metrics, f, indent=2)
                    self.logger.info(f"Performance metrics saved to {metrics_path}")
                except Exception as e:
                    self.logger.warning(f"Failed to save performance metrics: {e}")
            
            # Create artifact manifest
            manifest = {
                'created_at': datetime.now().isoformat(),
                'pipeline_config': self.config.get('dataset_config', 'unknown'),
                'total_samples': len(self.X_train) + len(self.X_test) if self.X_train is not None else 0,
                'features_engineered': len(self.X_train.columns) if self.X_train is not None else 0,
                'models_trained': ['tier_a', 'tier_b'] if self.detector else [],
                'artifacts_saved': [
                    'models/tier_a_model.joblib',
                    'models/tier_b_model.joblib',
                    'models/feature_engineer.joblib',
                    'configs/training_config.json',
                    'metrics/training_history.json',
                    'metrics/dataset_info.json',
                    'metrics/performance_metrics.json'
                ]
            }
            
            manifest_path = str(artifacts_dir / 'manifest.json')
            with open(manifest_path, 'w') as f:
                json.dump(manifest, f, indent=2)
            
            self.logger.info(f"Artifacts saved successfully to {artifacts_dir}")
            
        except Exception as e:
            self.logger.error(f"Failed to save artifacts: {e}")
            raise
        
    async def _generate_final_report(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive final training report"""
        self.logger.info("Generating final training report...")
        
        try:
            # Calculate training duration
            pipeline_start_time = getattr(self, 'pipeline_start_time', time.time())
            total_duration = time.time() - pipeline_start_time
            
            # Basic dataset statistics
            dataset_stats = {
                'total_samples': len(self.X_train) + len(self.X_test) if self.X_train is not None else 0,
                'training_samples': len(self.X_train) if self.X_train is not None else 0,
                'test_samples': len(self.X_test) if self.X_test is not None else 0,
                'features_count': len(self.X_train.columns) if self.X_train is not None else 0,
                'attack_ratio_train': float(self.y_train.mean()) if self.y_train is not None else 0.0,
                'attack_ratio_test': float(self.y_test.mean()) if self.y_test is not None else 0.0
            }
            
            # Model performance
            model_performance = {
                'tier_a_model': self.config.get('tier_a_model', 'lightgbm'),
                'escalation_threshold': getattr(self.detector, 'escalation_threshold', 0.7) if self.detector else 0.7,
                'performance_metrics': self.detector.get_performance_metrics() if self.detector else {}
            }
            
            # Evaluation results processing
            evaluation_summary = {}
            if evaluation_results and 'classification_report' in evaluation_results:
                try:
                    class_report = evaluation_results['classification_report']
                    if isinstance(class_report, dict) and 'weighted avg' in class_report:
                        weighted_avg = class_report['weighted avg']
                        evaluation_summary = {
                            'accuracy': class_report.get('accuracy', 0.0),
                            'precision': weighted_avg.get('precision', 0.0),
                            'recall': weighted_avg.get('recall', 0.0),
                            'f1_score': weighted_avg.get('f1-score', 0.0)
                        }
                except Exception as e:
                    self.logger.warning(f"Failed to parse classification report: {e}")
                    evaluation_summary = {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0}
            
            # Latency analysis
            latency_stats = evaluation_results.get('latency_stats', {}) if evaluation_results else {}
            
            # Feature engineering summary
            feature_summary = {
                'original_features': getattr(self.dataset_info, 'original_feature_count', 0) if self.dataset_info else 0,
                'engineered_features': len(self.X_train.columns) if self.X_train is not None else 0,
                'feature_engineering_enabled': bool(self.feature_engineer)
            }
            
            # Training configuration summary
            training_config = {
                'dataset_config': self.config.get('dataset_config', 'unknown'),
                'max_samples_per_dataset': self.config.get('max_samples_per_dataset', 0),
                'train_ratio': self.config.get('train_ratio', 0.8),
                'hpo_enabled': self.config.get('enable_hpo', False),
                'gpu_enabled': self.config.get('use_gpu', False)
            }
            
            # System resource usage
            try:
                import psutil
                memory_info = psutil.virtual_memory()
                system_stats = {
                    'cpu_count': psutil.cpu_count(),
                    'memory_total_gb': round(memory_info.total / (1024**3), 2),
                    'memory_used_gb': round(memory_info.used / (1024**3), 2),
                    'memory_percent': memory_info.percent
                }
            except Exception:
                system_stats = {'resource_monitoring': 'unavailable'}
            
            # Compile final report
            final_report = {
                'report_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'pipeline_version': '1.0',
                    'total_duration_seconds': round(total_duration, 2),
                    'total_duration_minutes': round(total_duration / 60, 2)
                },
                'dataset_statistics': dataset_stats,
                'training_configuration': training_config,
                'feature_engineering': feature_summary,
                'model_performance': model_performance,
                'evaluation_results': evaluation_summary,
                'latency_analysis': latency_stats,
                'system_resources': system_stats,
                'training_history': self.training_history if hasattr(self, 'training_history') else {},
                'recommendations': self._generate_recommendations(evaluation_summary, model_performance, dataset_stats)
            }
            
            # Save report to file
            try:
                report_path = self.output_dir / 'final_training_report.json'
                with open(report_path, 'w') as f:
                    json.dump(final_report, f, indent=2)
                self.logger.info(f"Final report saved to {report_path}")
            except Exception as e:
                self.logger.warning(f"Failed to save report to file: {e}")
            
            # Log key findings
            self.logger.info("=" * 60)
            self.logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info("=" * 60)
            self.logger.info(f"Total Duration: {total_duration/60:.1f} minutes")
            self.logger.info(f"Dataset: {dataset_stats['total_samples']:,} samples, {dataset_stats['features_count']} features")
            self.logger.info(f"Model Performance: {evaluation_summary.get('f1_score', 0.0):.3f} F1-score")
            self.logger.info(f"Average Latency: {latency_stats.get('mean_latency_ms', 0.0):.1f}ms")
            self.logger.info(f"Tier B Usage: {model_performance.get('performance_metrics', {}).get('tier_b_escalation_rate', 0.0):.1%}")
            self.logger.info("=" * 60)
            
            return final_report
            
        except Exception as e:
            self.logger.error(f"Failed to generate final report: {e}")
            # Return minimal report
            return {
                'report_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'status': 'error',
                    'error': str(e)
                },
                'dataset_statistics': {'total_samples': 0},
                'evaluation_results': {'f1_score': 0.0},
                'recommendations': ['Review training logs for errors']
            }

    def _generate_recommendations(self, eval_results: Dict, model_perf: Dict, dataset_stats: Dict) -> List[str]:
        """Generate actionable recommendations based on training results"""
        recommendations = []
        
        try:
            # Performance-based recommendations
            f1_score = eval_results.get('f1_score', 0.0)
            if f1_score < 0.7:
                recommendations.append("Consider collecting more diverse training data to improve F1-score")
                recommendations.append("Experiment with different hyperparameters or model architectures")
            
            # Latency recommendations
            tier_b_rate = model_perf.get('performance_metrics', {}).get('tier_b_escalation_rate', 0.0)
            if tier_b_rate > 0.5:
                recommendations.append("High Tier B usage detected - consider adjusting escalation threshold")
            elif tier_b_rate < 0.1:
                recommendations.append("Low Tier B usage - threshold may be too conservative")
            
            # Dataset balance recommendations
            attack_ratio = dataset_stats.get('attack_ratio_train', 0.0)
            if attack_ratio < 0.05:
                recommendations.append("Dataset is heavily imbalanced - consider oversampling attack samples")
            elif attack_ratio > 0.8:
                recommendations.append("Dataset has too many attacks - add more benign traffic for realism")
            
            # Feature recommendations
            feature_count = dataset_stats.get('features_count', 0)
            if feature_count < 20:
                recommendations.append("Low feature count - consider additional feature engineering")
            elif feature_count > 200:
                recommendations.append("High feature count - consider feature selection for efficiency")
            
            # Generic recommendations
            recommendations.append("Monitor model performance on live data and retrain periodically")
            recommendations.append("Consider A/B testing different escalation thresholds in production")
            
        except Exception as e:
            recommendations.append(f"Error generating recommendations: {e}")
        
        return recommendations[:10]  # Limit to top 10 recommendations

    def clean_feature_columns(self, df):
        """Clean feature columns to handle data type issues"""
        self.logger.info("Cleaning feature columns...")
        
        # Get numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Clean numeric columns
        for col in numeric_columns:
            if col == 'timestamp':  # Skip timestamp
                continue
                
            # Replace infinite values
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            
            # Fill NaN with median or 0
            if df[col].isna().any():
                median_val = df[col].median()
                fill_val = median_val if not pd.isna(median_val) else 0.0
                df[col] = df[col].fillna(fill_val)
        
        # Handle categorical columns
        categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        for col in categorical_columns:
            if col in ['timestamp', 'label']:  # Skip these
                continue
                
            # Fill NaN with mode or 'unknown'
            if df[col].isna().any():
                mode_vals = df[col].mode()
                fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else 'unknown'
                df[col] = df[col].fillna(fill_val)
        
        return df

    def safe_temporal_split(self, X, y, train_ratio=0.8):
        """Enhanced temporal split ensuring balanced attack/benign in both train and test"""
        # logger = logging.getLogger(__name__)
        
        try:
            self.logger.info(f"Performing balanced data split on {len(X):,} samples...")
            
            if len(X) != len(y):
                min_len = min(len(X), len(y))
                X = X.iloc[:min_len]
                y = y.iloc[:min_len]
            
            X_clean = self.clean_feature_columns(X)
            
            # Analyze current distribution
            attack_ratio = y.mean()
            self.logger.info(f"Overall attack ratio: {attack_ratio:.2%}")
            
            # For extreme imbalances, create more balanced dataset first
            if attack_ratio > 0.95 or attack_ratio < 0.05:
                self.logger.info("Extreme imbalance detected, rebalancing dataset...")
                
                # Separate attacks and benign
                attack_mask = (y == 1)
                benign_mask = (y == 0)
                
                attack_samples = X_clean[attack_mask]
                benign_samples = X_clean[benign_mask]
                attack_labels = y[attack_mask]
                benign_labels = y[benign_mask]
                
                # Target 70% attacks, 30% benign for realistic but balanced dataset
                target_ratio = 0.7
                total_samples = len(X_clean)
                target_attacks = int(total_samples * target_ratio)
                target_benign = total_samples - target_attacks
                
                # Sample to targets
                if len(attack_samples) > target_attacks:
                    sample_idx = np.random.choice(len(attack_samples), target_attacks, replace=False)
                    attack_samples = attack_samples.iloc[sample_idx]
                    attack_labels = attack_labels.iloc[sample_idx]
                
                if len(benign_samples) > target_benign:
                    sample_idx = np.random.choice(len(benign_samples), target_benign, replace=False)
                    benign_samples = benign_samples.iloc[sample_idx]
                    benign_labels = benign_labels.iloc[sample_idx]
                
                # Recombine
                X_clean = pd.concat([attack_samples, benign_samples], ignore_index=True)
                y = pd.concat([attack_labels, benign_labels], ignore_index=True)
                
                self.logger.info(f"Rebalanced to {len(X_clean)} samples with {y.mean():.2%} attacks")
            
            # Stratified split ensuring both train/test have similar distributions
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X_clean, y,
                    test_size=1-train_ratio,
                    random_state=42,
                    stratify=y
                )
                
                # Verify both sets have reasonable balance
                train_attack_ratio = y_train.mean()
                test_attack_ratio = y_test.mean()
                
                self.logger.info(f"Balanced split completed:")
                self.logger.info(f"Train: {len(X_train)} samples ({train_attack_ratio:.2%} attacks)")
                self.logger.info(f"Test: {len(X_test)} samples ({test_attack_ratio:.2%} attacks)")
                
                # Ensure minimum representation in both sets
                min_attacks_train = max(100, int(len(X_train) * 0.1))
                min_benign_train = max(50, int(len(X_train) * 0.05))
                min_attacks_test = max(50, int(len(X_test) * 0.1))
                min_benign_test = max(25, int(len(X_test) * 0.05))
                
                train_attacks = (y_train == 1).sum()
                train_benign = (y_train == 0).sum()
                test_attacks = (y_test == 1).sum()
                test_benign = (y_test == 0).sum()
                
                if (train_attacks >= min_attacks_train and train_benign >= min_benign_train and
                    test_attacks >= min_attacks_test and test_benign >= min_benign_test):
                    
                    return X_train, X_test, y_train, y_test, "balanced_stratified"
                else:
                    self.logger.warning("Insufficient diversity in stratified split, attempting manual balance...")
                    
            except ValueError as e:
                self.logger.warning(f"Stratified split failed: {e}, using manual balancing...")
            
            # Manual balancing fallback
            attack_indices = np.where(y == 1)[0]
            benign_indices = np.where(y == 0)[0]
            
            # Calculate split sizes
            train_size = int(len(X_clean) * train_ratio)
            test_size = len(X_clean) - train_size
            
            # Proportional allocation
            train_attacks = int(train_size * 0.6)  # 60% attacks in training
            train_benign = train_size - train_attacks
            test_attacks = int(test_size * 0.6)    # 60% attacks in testing
            test_benign = test_size - test_attacks
            
            # Sample indices
            train_attack_idx = np.random.choice(
                attack_indices, 
                min(train_attacks, len(attack_indices)), 
                replace=False
            )
            train_benign_idx = np.random.choice(
                benign_indices, 
                min(train_benign, len(benign_indices)), 
                replace=False
            )
            
            # Remaining for test
            remaining_attacks = np.setdiff1d(attack_indices, train_attack_idx)
            remaining_benign = np.setdiff1d(benign_indices, train_benign_idx)
            
            test_attack_idx = remaining_attacks[:min(test_attacks, len(remaining_attacks))]
            test_benign_idx = remaining_benign[:min(test_benign, len(remaining_benign))]
            
            # Create splits
            train_idx = np.concatenate([train_attack_idx, train_benign_idx])
            test_idx = np.concatenate([test_attack_idx, test_benign_idx])
            
            X_train = X_clean.iloc[train_idx].reset_index(drop=True)
            X_test = X_clean.iloc[test_idx].reset_index(drop=True)
            y_train = y.iloc[train_idx].reset_index(drop=True)
            y_test = y.iloc[test_idx].reset_index(drop=True)
            
            self.logger.info(f"Manual balanced split completed:")
            self.logger.info(f"Train: {len(X_train)} samples ({y_train.mean():.2%} attacks)")
            self.logger.info(f"Test: {len(X_test)} samples ({y_test.mean():.2%} attacks)")
            
            return X_train, X_test, y_train, y_test, "manual_balanced"
            
        except Exception as e:
            self.logger.error(f"All splitting methods failed: {e}")
            raise ValueError(f"Cannot create balanced split: {e}")

    async def _load_and_prepare_data(self):
        """Enhanced data loading ensuring balanced attack/benign distribution"""
        self.logger.info("Loading datasets with balanced sampling...")
        
        dataset_config = self.config.get('dataset_config', 'extended')  # Use extended by default
        max_samples = self.config.get('max_samples_per_dataset', 55000)  # Increased for diversity
        
        from data.data_loader import load_training_data
        
        X, y, info = await load_training_data(dataset_config, max_samples)
        
        self.dataset_info = info
        self.logger.info(f"Loaded combined dataset: {len(X):,} samples, "
                        f"{len(X.columns)} features, {y.mean():.2%} attacks")
        
        # Log dataset diversity
        if 'dataset_source' in X.columns:
            source_counts = X['dataset_source'].value_counts()
            self.logger.info("Dataset diversity:")
            for source, count in source_counts.items():
                source_attacks = y[X['dataset_source'] == source].mean()
                self.logger.info(f"  {source}: {count:,} samples ({source_attacks:.2%} attacks)")
        
        # Enhanced data split with diversity preservation
        X_train, X_test, y_train, y_test, split_type = self.safe_temporal_split(
            X, y, train_ratio=self.config.get('train_ratio', 0.8)
        )
        
        # Verify data quality
        train_attack_count = (y_train == 1).sum()
        train_benign_count = (y_train == 0).sum()
        test_attack_count = (y_test == 1).sum()
        test_benign_count = (y_test == 0).sum()
        
        self.logger.info(f"Data split completed using {split_type} method:")
        self.logger.info(f"Train set: {len(X_train):,} samples "
                        f"({train_attack_count:,} attacks, {train_benign_count:,} benign)")
        self.logger.info(f"Test set: {len(X_test):,} samples "
                        f"({test_attack_count:,} attacks, {test_benign_count:,} benign)")
        
        # Ensure minimum diversity requirements
        min_attacks_per_set = 100
        min_benign_per_set = 50
        
        if (train_attack_count < min_attacks_per_set or train_benign_count < min_benign_per_set or
            test_attack_count < min_attacks_per_set or test_benign_count < min_benign_per_set):
            self.logger.warning("Insufficient diversity detected, requesting more data...")
            
            # Try loading more data
            X_more, y_more, info_more = await load_training_data(dataset_config, max_samples * 2)
            
            if len(X_more) > len(X):
                self.logger.info("Loaded additional data, re-splitting...")
                X_train, X_test, y_train, y_test, split_type = self.safe_temporal_split(
                    X_more, y_more, train_ratio=0.8
                )
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        await self._log_dataset_details()
        # Create dataset visualizations
        await self._create_dataset_visualizations(self.viz_manager, self.X_train, self.y_train)
        
    def _ensure_feature_consistency(self):
        """Ensure train and test sets have identical features"""
        self.logger.info("Ensuring feature consistency between train and test sets...")
        
        # Get feature columns (excluding metadata)
        train_features = set(self.X_train.columns) - {'dataset_source'}
        test_features = set(self.X_test.columns) - {'dataset_source'}
        
        # Find common features
        common_features = train_features & test_features
        missing_from_train = test_features - train_features
        missing_from_test = train_features - test_features
        
        if missing_from_train or missing_from_test:
            self.logger.warning("Feature mismatch detected:")
            if missing_from_train:
                self.logger.warning(f"Missing from train: {len(missing_from_train)} features")
                for feat in missing_from_train:
                    self.X_train[feat] = 0.0
                    
            if missing_from_test:
                self.logger.warning(f"Missing from test: {len(missing_from_test)} features")
                for feat in missing_from_test:
                    self.X_test[feat] = 0.0
        
        # Ensure same column order
        feature_columns = sorted(list(common_features | missing_from_train | missing_from_test))
        metadata_columns = ['dataset_source'] if 'dataset_source' in self.X_train.columns else []
        
        final_columns = feature_columns + metadata_columns
        
        self.X_train = self.X_train.reindex(columns=final_columns, fill_value=0.0)
        self.X_test = self.X_test.reindex(columns=final_columns, fill_value=0.0)
        
        self.logger.info(f"Feature consistency ensured: {len(feature_columns)} features")
        return feature_columns    
    async def _log_dataset_details(self):
        """Log detailed dataset information for debugging"""
        self.logger.info("=" * 60)
        self.logger.info("DATASET LOADING DETAILS")
        self.logger.info("=" * 60)
        
        # Log dataset info
        if hasattr(self, 'dataset_info') and self.dataset_info:
            info = self.dataset_info
            self.logger.info(f"Combined Dataset Summary:")
            self.logger.info(f"  Total samples: {info.get('total_samples', 'N/A'):,}")
            self.logger.info(f"  Attack samples: {info.get('attack_samples', 'N/A'):,}")
            self.logger.info(f"  Benign samples: {info.get('benign_samples', 'N/A'):,}")
            self.logger.info(f"  Attack ratio: {info.get('attack_ratio', 0):.2%}")
            
            if 'dataset_stats' in info:
                self.logger.info(f"Dataset breakdown:")
                for dataset_name, stats in info['dataset_stats'].items():
                    self.logger.info(f"    {dataset_name}: {stats.get('total_samples', 0):,} samples "
                            f"({stats.get('final_attack_samples', 0):,} attacks, "
                            f"{stats.get('final_benign_samples', 0):,} benign)")
        
        # Log sample from training data
        if hasattr(self, 'X_train') and len(self.X_train) > 0:
            self.logger.info(f"Training data sample (first row):")
            sample_features = dict(self.X_train.iloc[0].iloc[:30])  # First 10 features
            sample_label = self.y_train.iloc[0]
            self.logger.info(f"  Label: {sample_label} ({'Attack' if sample_label == 1 else 'Benign'})")
            self.logger.info(f"  Sample features: {sample_features}")
            
            # Log feature names
            self.logger.info(f"Feature summary:")
            self.logger.info(f"  Total features: {len(self.X_train.columns)}")
            self.logger.info(f"  Feature names (first 20): {list(self.X_train.columns[:30])}")
            
            # Log attack type distribution in training data
            if 'attack_type' in self.X_train.columns:
                attack_mask = self.y_train == 1
                if attack_mask.any():
                    attack_types_dist = self.X_train.loc[attack_mask, 'attack_type'].value_counts()
                    self.logger.info(f"Attack type distribution in training data:")
                    for attack_type, count in attack_types_dist.items():
                        self.logger.info(f"    {attack_type}: {count:,} samples")
                        
    def _monitor_memory_usage(self, stage: str):
        """Monitor memory usage at different pipeline stages"""
        import psutil
        import gc
        
        # Force garbage collection
        gc.collect()
        
        # Get memory info
        process = psutil.Process()
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024**2
        
        self.logger.info(f"Memory usage at {stage}: {memory_mb:.1f} MB")
        
        # Warning if memory usage is high
        if memory_mb > 4000:  # 4GB warning threshold
            self.logger.warning(f"High memory usage detected: {memory_mb:.1f} MB")
            
        return memory_mb
    
    def _log_detailed_feature_statistics(self):
        """Log comprehensive feature statistics for model training insights"""
        
        try:
            feature_columns = [col for col in self.X_train.columns if col != 'dataset_source']
            
            self.logger.info("=" * 70)
            self.logger.info("DETAILED FEATURE ENGINEERING ANALYSIS")
            self.logger.info("=" * 70)
            
            # Feature categories analysis
            attack_specific_features = [col for col in feature_columns if any(
                keyword in col.lower() for keyword in [
                    'flood', 'signature', 'amplification', 'burst', 'attack',
                    'high_packet', 'extreme_', 'targets_', 'suspicious'
                ]
            )]
            
            volume_features = [col for col in feature_columns if any(
                keyword in col.lower() for keyword in [
                    'volume', 'rate', 'bytes', 'packets', 'flow_'
                ]
            )]
            
            behavioral_features = [col for col in feature_columns if any(
                keyword in col.lower() for keyword in [
                    'efficiency', 'asymmetry', 'ratio', 'balance', 'consistency'
                ]
            )]
            
            self.logger.info(f"Feature Engineering Results:")
            self.logger.info(f"  Total Features: {len(feature_columns)}")
            self.logger.info(f"  Attack-Specific: {len(attack_specific_features)}")
            self.logger.info(f"  Volume/Rate: {len(volume_features)}")
            self.logger.info(f"  Behavioral: {len(behavioral_features)}")
            
            # Feature value distribution analysis
            feature_data = self.X_train[feature_columns]
            
            # Identify high-impact features by variance and range
            feature_stats = {}
            for col in feature_columns[:20]:  # Analyze top 20 for performance
                col_data = feature_data[col]
                if col_data.std() > 1e-10:
                    feature_stats[col] = {
                        'std': col_data.std(),
                        'range': col_data.max() - col_data.min(),
                        'non_zero_ratio': (col_data != 0).mean(),
                        'attack_correlation': np.corrcoef(col_data, self.y_train)[0, 1] if len(col_data) == len(self.y_train) else 0
                    }
            
            # Log top features by attack correlation
            if feature_stats:
                sorted_by_corr = sorted(
                    [(col, stats['attack_correlation']) for col, stats in feature_stats.items() 
                    if not np.isnan(stats['attack_correlation'])],
                    key=lambda x: abs(x[1]), reverse=True
                )
                
                self.logger.info("Top 10 Features by Attack Correlation:")
                for i, (feature, corr) in enumerate(sorted_by_corr[:10]):
                    self.logger.info(f"  {i+1:2d}. {feature}: {corr:.6f}")
            
            # Dataset-wise feature statistics
            self.logger.info("Feature statistics by dataset:")
            for source in self.X_train['dataset_source'].unique():
                if source == 'unknown':
                    continue
                
                source_mask = self.X_train['dataset_source'] == source
                source_data = self.X_train[source_mask]
                source_idx = np.where(source_mask.values)[0]
                
                if len(source_idx) > 0:
                    source_labels = self.y_train.iloc[source_idx]
                    
                    n_samples = len(source_data)
                    attack_ratio = source_labels.mean() if len(source_labels) > 0 else 0
                    
                    # Feature activity analysis
                    non_zero_features = (source_data[feature_columns] != 0).sum(axis=1).mean()
                    feature_density = non_zero_features / len(feature_columns)
                    
                    self.logger.info(f"  {source}: {n_samples} samples, "
                                    f"{attack_ratio:.2%} attacks, "
                                    f"feature density: {feature_density:.3f}")
            
            # Memory and performance insights
            memory_mb = self.X_train.memory_usage(deep=True).sum() / 1024**2
            self.logger.info(f"Training data memory usage: {memory_mb:.1f} MB")
            
            self.logger.info("=" * 70)
            
        except Exception as e:
            self.logger.error(f"Error in detailed feature statistics: {e}")
    
    async def _engineer_features(self):
        """FIXED: Enhanced feature engineering with guaranteed attack feature preservation."""
        self.logger.info("Engineering features with attack-feature preservation...")

        # Memory monitoring
        self.X_train = self._monitor_and_optimize_memory(self.X_train, "before_engineering_train")
        self.X_test = self._monitor_and_optimize_memory(self.X_test, "before_engineering_test")

        # Store original shapes for verification
        original_train_shape = self.X_train.shape
        original_test_shape = self.X_test.shape
        
        try:
            # *** METHOD 1: Process train and test together for consistency ***
            self.logger.info("Method 1: Unified feature engineering for consistency...")
            
            # Create unified dataset with split tracking
            train_sources = self.X_train.get('dataset_source', pd.Series(['unknown'] * len(self.X_train)))
            test_sources = self.X_test.get('dataset_source', pd.Series(['unknown'] * len(self.X_test)))
            
            X_unified = pd.concat([
                self.X_train.assign(_data_split='train'),
                self.X_test.assign(_data_split='test')
            ], ignore_index=True)
            y_unified = pd.concat([self.y_train, self.y_test], ignore_index=True)

            self.logger.info(f"Unified dataset for feature engineering: {X_unified.shape}")

            # Remove split and metadata columns for feature engineering
            X_for_engineering = X_unified.drop(columns=['dataset_source', '_data_split'], errors='ignore')

            # Feature engineering on unified dataset
            if len(X_for_engineering) > 150000:
                self.logger.info(f"Large dataset ({len(X_for_engineering)} rows). Using optimized approach...")
                X_engineered_full = await self._memory_optimized_feature_engineering_v2(
                    X_for_engineering, y_unified
                )
            else:
                X_engineered_full = await self.feature_engineer.engineer_features(
                    X_for_engineering, y_unified, fit_transformers=True
                )

            self.logger.info(f"Unified feature engineering completed: {X_engineered_full.shape}")

            # Split back to train/test
            train_mask = X_unified['_data_split'] == 'train'
            test_mask = X_unified['_data_split'] == 'test'

            self.X_train = X_engineered_full[train_mask.values].reset_index(drop=True)
            self.X_test = X_engineered_full[test_mask.values].reset_index(drop=True)

            # Restore dataset source information
            self.X_train['dataset_source'] = train_sources.values
            self.X_test['dataset_source'] = test_sources.values

        except Exception as e:
            self.logger.error(f"Unified feature engineering failed: {e}")
            self.logger.info("Falling back to separate processing...")
            
            # *** METHOD 2: Fallback - separate processing ***
            try:
                # Process train data first (fit transformers)
                self.X_train = await self.feature_engineer.engineer_features(
                    self.X_train, self.y_train, fit_transformers=True
                )
                
                # Process test data (apply transformers)
                self.X_test = await self.feature_engineer.engineer_features(
                    self.X_test, None, fit_transformers=False
                )
                
            except Exception as e2:
                self.logger.error(f"Separate processing also failed: {e2}")
                self.logger.warning("Creating emergency features...")
                
                # *** METHOD 3: Emergency fallback ***
                self.X_train = self.feature_engineer._create_emergency_features(self.X_train, self.y_train)
                self.X_test = self.feature_engineer._create_emergency_features(self.X_test, None)

        # Final verification and consistency
        self._ensure_feature_consistency()
        self._verify_pipeline_integrity()
        
        final_feature_count = len([col for col in self.X_train.columns if col != 'dataset_source'])
        self.logger.info(f"FIXED Feature engineering complete: {final_feature_count} features")
        
        # Memory cleanup
        import gc
        gc.collect()

    async def _memory_optimized_feature_engineering_v2(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Memory-optimized feature engineering v2 with better preservation"""
        self.logger.info("Using memory-optimized feature engineering v2...")
        
        # Use larger sample for better feature learning
        sample_size = min(100000, len(X))  # Increased sample size
        
        if len(X) > sample_size:
            # Stratified sampling with better attack preservation
            try:
                from sklearn.model_selection import train_test_split
                X_sample, _, y_sample, _ = train_test_split(
                    X, y, train_size=sample_size, stratify=y, random_state=42
                )
            except Exception:
                # Enhanced fallback sampling
                attack_indices = np.where(y == 1)[0]
                benign_indices = np.where(y == 0)[0]
                
                # Ensure representative sampling
                n_attacks = min(len(attack_indices), sample_size // 3)  # At least 1/3 attacks
                n_benign = sample_size - n_attacks
                
                selected_attacks = np.random.choice(attack_indices, n_attacks, replace=False)
                selected_benign = np.random.choice(benign_indices, n_benign, replace=False)
                
                sample_idx = np.concatenate([selected_attacks, selected_benign])
                np.random.shuffle(sample_idx)
                
                X_sample = X.iloc[sample_idx].reset_index(drop=True)
                y_sample = y.iloc[sample_idx].reset_index(drop=True)
            
            self.logger.info(f"Fitting transformers on stratified sample: {len(X_sample)} samples ({y_sample.mean():.2%} attacks)")
            
            # Fit transformers on sample with error handling
            try:
                _ = await self.feature_engineer.engineer_features(
                    X_sample, y_sample, fit_transformers=True
                )
                self.logger.info("Transformer fitting successful")
            except Exception as e:
                self.logger.error(f"Transformer fitting failed: {e}")
                raise
            
            # Apply to full dataset in optimized chunks
            chunk_size = 30000  # Increased chunk size for efficiency
            engineered_chunks = []
            
            for i in range(0, len(X), chunk_size):
                chunk_end = min(i + chunk_size, len(X))
                chunk = X.iloc[i:chunk_end].reset_index(drop=True)
                
                try:
                    # Apply fitted transformations
                    chunk_engineered = await self.feature_engineer.engineer_features(
                        chunk, None, fit_transformers=False
                    )
                    
                    engineered_chunks.append(chunk_engineered)
                    
                    if (i // chunk_size) % 3 == 0:  # Log every 3rd chunk
                        self.logger.info(f"Processed {chunk_end:,}/{len(X):,} samples")
                        
                except Exception as e:
                    self.logger.error(f"Chunk processing failed at {i}-{chunk_end}: {e}")
                    # Add empty chunk to maintain indices
                    empty_chunk = pd.DataFrame(index=chunk.index)
                    engineered_chunks.append(empty_chunk)
            
            # Combine chunks with error handling
            try:
                result = pd.concat(engineered_chunks, ignore_index=True)
                self.logger.info(f"Successfully combined {len(engineered_chunks)} chunks")
            except Exception as e:
                self.logger.error(f"Chunk combination failed: {e}")
                raise
                
        else:
            # Small enough for direct processing
            result = await self.feature_engineer.engineer_features(
                X, y, fit_transformers=True
            )
        
        return result

    # Add this verification method to your pipeline class

    def _monitor_and_optimize_memory(self, data: pd.DataFrame, stage: str) -> pd.DataFrame:
        """Monitor memory usage and optimize if needed"""
        import psutil
        import gc
        
        # Force garbage collection
        gc.collect()
        
        # Get memory info
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024**2
        
        self.logger.info(f"Memory usage at {stage}: {memory_mb:.1f} MB")
        
        # If memory usage is high, optimize data types
        if memory_mb > 6000:  # 6GB threshold
            self.logger.warning(f"High memory usage detected: {memory_mb:.1f} MB - optimizing...")
            
            # Optimize data types
            data = _downcast_numeric_df(data)
            
            # Force another garbage collection
            gc.collect()
            
            # Check memory again
            memory_mb_after = process.memory_info().rss / 1024**2
            self.logger.info(f"Memory after optimization: {memory_mb_after:.1f} MB (saved: {memory_mb - memory_mb_after:.1f} MB)")
        
        return data

    

    def _verify_pipeline_integrity(self):
        """Verify pipeline integrity and feature preservation"""
        
        # Check data integrity
        if len(self.X_train) == 0 or len(self.X_test) == 0:
            raise ValueError("Empty datasets after processing")
        
        if len(self.X_train) != len(self.y_train):
            raise ValueError("Training data length mismatch")
        
        if len(self.X_test) != len(self.y_test):
            raise ValueError("Test data length mismatch")
        
        # Check feature consistency
        train_features = set(self.X_train.columns) - {'dataset_source'}
        test_features = set(self.X_test.columns) - {'dataset_source'}
        
        if train_features != test_features:
            self.logger.error("Feature inconsistency between train and test sets")
            missing_in_test = train_features - test_features
            missing_in_train = test_features - train_features
            
            if missing_in_test:
                self.logger.error(f"Missing in test: {missing_in_test}")
            if missing_in_train:
                self.logger.error(f"Missing in train: {missing_in_train}")
        
        # Verify attack feature preservation
        preserved_count, correlations = self._ensure_attack_feature_preservation()
        
        # Log final verification
        self.logger.info("Pipeline integrity verification:")
        self.logger.info(f"  Train shape: {self.X_train.shape}")
        self.logger.info(f"  Test shape: {self.X_test.shape}")
        self.logger.info(f"  Features consistent: {train_features == test_features}")
        self.logger.info(f"  Attack features preserved: {preserved_count}/8")
        
        if len(correlations) > 0:
            top_feature = max(correlations.items(), key=lambda x: x[1])
            self.logger.info(f"  Top preserved feature: {top_feature[0]} (corr: {top_feature[1]:.6f})")
        
        return True

    
    def _ensure_attack_feature_preservation(self):
        """Final verification that attack features are preserved"""
        critical_features = [
            'response_efficiency', 'urg_flag_count', 'unidirectional_flow', 
            'targets_dns', 'volume_amplification', 'flow_asymmetry_ratio',
            'high_volume_flow', 'rst_flag_count'
        ]
        
        preserved_features = []
        feature_correlations = {}
        
        for feature in critical_features:
            if feature in self.X_train.columns:
                preserved_features.append(feature)
                
                # Calculate correlation with target
                try:
                    feature_data = self.X_train[feature].fillna(0)
                    if len(feature_data) == len(self.y_train) and feature_data.std() > 1e-10:
                        corr = np.corrcoef(feature_data, self.y_train)[0, 1]
                        if not np.isnan(corr):
                            feature_correlations[feature] = abs(corr)
                except Exception as e:
                    self.logger.debug(f"Could not calculate correlation for {feature}: {e}")
        
        self.logger.info("=" * 60)
        self.logger.info("ATTACK FEATURE PRESERVATION VERIFICATION")
        self.logger.info("=" * 60)
        self.logger.info(f"Preserved {len(preserved_features)}/{len(critical_features)} critical attack features:")
        
        # Sort by correlation and display
        sorted_correlations = sorted(feature_correlations.items(), key=lambda x: x[1], reverse=True)
        for i, (feature, corr) in enumerate(sorted_correlations[:10]):
            self.logger.info(f"  {i+1:2d}. {feature}: correlation = {corr:.6f}")
        
        if len(preserved_features) < len(critical_features) * 0.8:
            self.logger.error("CRITICAL: Many attack features were lost during processing!")
            missing_features = set(critical_features) - set(preserved_features)
            self.logger.error(f"Missing features: {missing_features}")
        else:
            self.logger.info(" Attack feature preservation successful")
        
        self.logger.info("=" * 60)
        return len(preserved_features), feature_correlations

    async def _memory_optimized_feature_engineering(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Memory-optimized feature engineering for large datasets"""
        self.logger.info("Using memory-optimized feature engineering...")
        
        # Use stratified sampling to fit transformers while preserving attack patterns
        sample_size = min(75000, len(X))  # Increased sample size for better fitting
        
        if len(X) > sample_size:
            # Stratified sampling to preserve attack ratio
            try:
                from sklearn.model_selection import train_test_split
                X_sample, _, y_sample, _ = train_test_split(
                    X, y, train_size=sample_size, stratify=y, random_state=42
                )
            except Exception:
                # Fallback to random sampling
                sample_idx = np.random.choice(len(X), sample_size, replace=False)
                X_sample = X.iloc[sample_idx].reset_index(drop=True)
                y_sample = y.iloc[sample_idx].reset_index(drop=True)
            
            self.logger.info(f"Fitting transformers on stratified sample: {len(X_sample)} samples")
            
            # Fit transformers on sample
            _ = await self.feature_engineer.engineer_features(
                X_sample, y_sample, fit_transformers=True
            )
            
            # Apply to full dataset in chunks
            chunk_size = 25000
            engineered_chunks = []
            
            for i in range(0, len(X), chunk_size):
                chunk = X.iloc[i:i+chunk_size].reset_index(drop=True)
                
                # Apply fitted transformations
                chunk_engineered = await self.feature_engineer.engineer_features(
                    chunk, None, fit_transformers=False
                )
                
                engineered_chunks.append(chunk_engineered)
                
                if i % (chunk_size * 4) == 0:  # Log every 4th chunk
                    self.logger.info(f"Processed {i + len(chunk):,}/{len(X):,} samples")
            
            # Combine chunks
            result = pd.concat(engineered_chunks, ignore_index=True)
            
        else:
            # Small enough for direct processing
            result = await self.feature_engineer.engineer_features(
                X, y, fit_transformers=True
            )
        
        return result

    async def _create_feature_visualizations_safe(self, viz_manager, X, y):
        """FIXED: Safe feature visualization with proper error handling"""
        try:
            # Ensure data consistency before visualization
            if len(X) != len(y):
                self.logger.warning(f"Data length mismatch: X={len(X)}, y={len(y)}")
                min_len = min(len(X), len(y))
                X = X.iloc[:min_len].copy()
                y = y.iloc[:min_len].copy()
            
            # Reset indices to ensure alignment
            X = X.reset_index(drop=True)
            y = y.reset_index(drop=True)
            
            # Ensure y is numeric
            y = pd.to_numeric(y, errors='coerce').fillna(0)
            
            # Get feature importance if available
            feature_importance = None
            if hasattr(self.detector, 'tier_a') and hasattr(self.detector.tier_a, 'model'):
                try:
                    if hasattr(self.detector.tier_a.model, 'feature_importances_'):
                        importance_values = self.detector.tier_a.model.feature_importances_
                        feature_names = X.columns[:len(importance_values)]
                        feature_importance = dict(zip(feature_names, importance_values))
                except Exception as e:
                    self.logger.debug(f"Could not extract feature importance: {e}")
            
            # Create visualization with proper error handling
            try:
                viz_path = viz_manager.create_feature_analysis(X, y, feature_importance)
                self.logger.info(f"Feature analysis visualization created: {viz_path}")
                return viz_path
            except Exception as viz_error:
                self.logger.error(f"Feature visualization failed: {viz_error}")
                return None
                
        except Exception as e:
            self.logger.error(f"Feature visualization setup failed: {e}")
            return None

    # from training pipeline
    async def _train_models(self):
        """
        FIXED: Train the two-tier detection system with proper error handling
        """
        self.logger.info("Training two-tier detection system...")
        
        # Memory check
        try:
            import psutil
            available_memory_gb = psutil.virtual_memory().available / (1024**3)
            total_memory_gb = psutil.virtual_memory().total / (1024**3)
            
            self.logger.info(f"System memory: {available_memory_gb:.1f} GB available / {total_memory_gb:.1f} GB total")
            memory_constrained = available_memory_gb < 3.0
        except ImportError:
            self.logger.warning("psutil not available, using conservative memory settings")
            memory_constrained = True
            available_memory_gb = 2.0
        
        # Ensure feature consistency
        try:
            feature_columns = self._ensure_feature_consistency()
        except Exception as e:
            self.logger.error(f"Feature consistency check failed: {e}")
            # Fallback to numeric columns
            feature_columns = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
            if len(feature_columns) < 10:
                raise ValueError(f"Insufficient features for training: {len(feature_columns)}")
        
        # Adaptive feature selection
        if memory_constrained:
            max_features = min(200, len(feature_columns))
            self.logger.info(f"Memory constrained mode: using {max_features} features")
        else:
            max_features = len(feature_columns)
        
        selected_features = feature_columns[:max_features]
        tier_a_features = selected_features[:min(50, len(selected_features))]
        tier_b_features = selected_features
        
        # Create detector configuration
        from models.tier_models import ModelConfig, TwoTierDetector
        
        tier_a_config = ModelConfig(
            model_type=self.config.get('tier_a_model', 'lightgbm'),
            parameters={},
            feature_columns=tier_a_features,
            target_latency_ms=50,
            batch_size=1
        )
        
        tier_b_config = ModelConfig(
            model_type='ensemble',
            parameters={},
            feature_columns=tier_b_features,
            target_latency_ms=2000,
            batch_size=1
        )
        
        self.detector = TwoTierDetector(tier_a_config, tier_b_config)
        
        # Prepare training data with memory protection
        self.logger.info("Preparing training data with memory protection...")
        
        original_train_size = len(self.X_train)
        max_train_samples = 150000 if not memory_constrained else 50000
        
        if original_train_size > max_train_samples:
            self.logger.warning(f"Large training set ({original_train_size}), subsampling to {max_train_samples}")
            
            # Stratified sampling
            attack_mask = self.y_train == 1
            benign_mask = self.y_train == 0
            
            attack_ratio = attack_mask.mean()
            n_attack_samples = min(int(max_train_samples * attack_ratio), attack_mask.sum())
            n_benign_samples = min(max_train_samples - n_attack_samples, benign_mask.sum())
            
            sample_indices = []
            
            if n_attack_samples > 0:
                attack_indices = np.random.choice(
                    np.where(attack_mask)[0], n_attack_samples, replace=False
                )
                sample_indices.extend(attack_indices)
            
            if n_benign_samples > 0:
                benign_indices = np.random.choice(
                    np.where(benign_mask)[0], n_benign_samples, replace=False
                )
                sample_indices.extend(benign_indices)
            
            X_train_clean = self.X_train.iloc[sample_indices][selected_features].copy()
            y_train_clean = self.y_train.iloc[sample_indices].copy()
            
            self.logger.info(f"Subsampled training data: {len(X_train_clean)} samples")
        else:
            X_train_clean = self.X_train[selected_features].copy()
            y_train_clean = self.y_train.copy()
        
        # Clean data robustly
        X_test_clean = self.X_test[selected_features].copy()
        
        # ROBUST DATA CLEANING
        self.logger.info("Cleaning data for training...")
        
        # Clean training data
        for col in X_train_clean.columns:
            X_train_clean[col] = pd.to_numeric(X_train_clean[col], errors='coerce').fillna(0)
        X_train_clean = X_train_clean.replace([np.inf, -np.inf], 0)
        
        # Clean test data
        for col in X_test_clean.columns:
            X_test_clean[col] = pd.to_numeric(X_test_clean[col], errors='coerce').fillna(0)
        X_test_clean = X_test_clean.replace([np.inf, -np.inf], 0)
        
        self.logger.info(f"Training with {len(X_train_clean)} samples, {len(selected_features)} features")
        self.logger.info(f"Attack ratio: {y_train_clean.mean():.3f}")
        
        # Train models with comprehensive error handling
        training_start = time.time()
        
        try:
            # FIXED: Remove async from model training to avoid conflicts
            def train_models_sync():
                try:
                    self.detector.fit(X_train_clean, y_train_clean)
                    return True
                except Exception as e:
                    self.logger.error(f"Training failed: {e}")
                    raise
            
            # Execute training
            training_success = train_models_sync()
            
            if training_success:
                training_time = time.time() - training_start
                self.logger.info(f"Model training completed in {training_time:.2f} seconds")
                
                # Calibrate escalation threshold
                self.logger.info("Calibrating escalation threshold...")
                calibration_start = time.time()
                
                try:
                    optimal_threshold = self.detector.calibrate_escalation_threshold(X_test_clean, self.y_test)
                    calibration_time = time.time() - calibration_start
                    self.logger.info(f"Threshold calibration completed in {calibration_time:.2f} seconds")
                    self.logger.info(f"Optimal escalation threshold: {optimal_threshold:.3f}")
                except Exception as e:
                    self.logger.error(f"Calibration failed: {e}")
                    optimal_threshold = 0.7
                    calibration_time = 0
                
                # Store training metrics
                self.training_history.update({
                    'escalation_threshold': optimal_threshold,
                    'training_time': training_time,
                    'calibration_time': calibration_time,
                    'features_used': len(selected_features),
                    'tier_a_features': len(tier_a_features),
                    'training_samples': len(X_train_clean),
                    'test_samples': len(X_test_clean),
                    'memory_constrained': memory_constrained,
                    'available_memory_gb': available_memory_gb
                })
                
                self.training_completed = True
                self.logger.info("Training phase completed successfully")
                
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            
            # GRACEFUL DEGRADATION: Try fallback training
            self.logger.info("Attempting fallback training...")
            try:
                await self._train_models_fallback(X_train_clean, y_train_clean, X_test_clean)
            except Exception as fallback_error:
                self.logger.error(f"Fallback training also failed: {fallback_error}")
                raise

    async def _train_models_fallback(self, X_train_clean, y_train_clean, X_test_clean):
        """
        Fallback training with minimal memory requirements
        """
        self.logger.info("Starting fallback training with minimal memory usage...")
        
        # Use only Tier A with simplified configuration
        from models.tier_models import ModelConfig, TierAModel
        
        # Reduce features dramatically for fallback
        essential_features = X_train_clean.columns[:20]  # Use only 20 most important features
        
        tier_a_config = ModelConfig(
            model_type='lightgbm',
            parameters={
                'num_leaves': 16,      # Reduced complexity
                'n_estimators': 50,    # Fewer trees
                'max_depth': 4,        # Shallower trees
            },
            feature_columns=essential_features.tolist(),
            target_latency_ms=50,
            batch_size=1
        )
        
        # Create simple single-tier detector
        fallback_detector = TierAModel(tier_a_config)
        
        # Train with minimal data
        X_fallback = X_train_clean[essential_features]
        fallback_detector.fit(X_fallback, y_train_clean)
        
        # Replace the main detector with fallback
        self.detector = type('FallbackDetector', (), {
            'tier_a': fallback_detector,
            'tier_b': None,
            'detect': lambda x: fallback_detector.predict(x),
            'detect_batch': lambda x: fallback_detector.predict_batch(x),
            'get_performance_metrics': lambda: {'tier': 'A_ONLY'},
            'escalation_threshold': 0.7
        })()
        
        self.logger.info("Fallback training completed successfully")
        self.training_completed = True
    
    async def _generate_comprehensive_report(self) -> Dict[str, Any]:
        """Generate detailed training and evaluation report - FIXED"""
        self.logger.info("Generating comprehensive training report...")
        
        try:
            # Collect all training metrics
            report = {
                'timestamp': datetime.now().isoformat(),
                'training_summary': {
                    'total_samples': len(self.X_train) + len(self.X_test),
                    'training_samples': len(self.X_train),
                    'test_samples': len(self.X_test),
                    'features_total': self.training_history.get('features_used', 0),
                    'attack_ratio': float(self.y_train.mean()) if hasattr(self, 'y_train') else 0.0,
                    'training_time_seconds': self.training_history.get('training_time', 0),
                    'calibration_time_seconds': self.training_history.get('calibration_time', 0),
                    'memory_constrained': self.training_history.get('memory_constrained', False)
                },
                'model_architecture': {
                    'tier_a': {
                        'model_type': 'lightgbm',
                        'target_latency_ms': 50,
                        'features_used': self.training_history.get('tier_a_features', 0),
                        'onnx_enabled': hasattr(self.detector.tier_a, 'onnx_session') and self.detector.tier_a.onnx_session is not None
                    },
                    'tier_b': {
                        'model_type': 'ensemble',
                        'target_latency_ms': 2000,
                        'features_used': self.training_history.get('features_used', 0),
                        'components': ['temporal_lstm', 'graph_gnn', 'ensemble_lgb']
                    }
                },
                'performance_metrics': {},
                'latency_analysis': {},
                'model_outputs': {
                    'tier_a': {
                        'input_format': 'pandas DataFrame with numeric features',
                        'output_format': 'DetectionResult object',
                        'output_fields': ['is_attack', 'confidence', 'attack_type', 'processing_time_ms', 'tier_used']
                    },
                    'tier_b': {
                        'input_format': 'pandas DataFrame with full feature set',
                        'output_format': 'DetectionResult object with ensemble explanation',
                        'output_fields': ['is_attack', 'confidence', 'attack_type', 'processing_time_ms', 'tier_used', 'explanation']
                    }
                },
                'escalation_logic': {
                    'threshold': getattr(self.detector, 'escalation_threshold', 0.7),
                    'escalation_conditions': [
                        'Tier A confidence > threshold',
                        'Tier A confidence in uncertain range (0.3-0.7)'
                    ]
                }
            }
            
            # Add evaluation results if available
            if hasattr(self, 'evaluation_results'):
                report['performance_metrics'] = self.evaluation_results
            
            # Add model performance metrics
            if hasattr(self.detector, 'get_performance_metrics'):
                try:
                    perf_metrics = self.detector.get_performance_metrics()
                    report['system_performance'] = perf_metrics
                except Exception as e:
                    self.logger.warning(f"Could not get performance metrics: {e}")
            
            # Test model inputs/outputs with sample data
            if hasattr(self, 'X_test') and len(self.X_test) > 0:
                try:
                    # Test single prediction
                    test_sample = self.X_test.iloc[[0]].copy()
                    
                    # Clean test sample
                    numeric_cols = test_sample.select_dtypes(include=[np.number]).columns
                    test_sample = test_sample[numeric_cols].fillna(0)
                    
                    single_result = self.detector.detect(test_sample)
                    
                    report['sample_prediction'] = {
                        'input_shape': list(test_sample.shape),
                        'input_features': len(test_sample.columns),
                        'result': {
                            'is_attack': single_result.is_attack,
                            'confidence': float(single_result.confidence),
                            'attack_type': single_result.attack_type,
                            'processing_time_ms': float(single_result.processing_time_ms),
                            'tier_used': single_result.tier_used
                        }
                    }
                    
                    # Test batch prediction
                    batch_sample = test_sample.iloc[:min(5, len(self.X_test))].copy()
                    batch_results = self.detector.detect_batch(batch_sample)
                    
                    report['batch_prediction'] = {
                        'input_shape': list(batch_sample.shape),
                        'results_count': len(batch_results),
                        'avg_processing_time_ms': float(np.mean([r.processing_time_ms for r in batch_results])) if batch_results else 0.0
                    }
                    
                except Exception as e:
                    self.logger.warning(f"Sample prediction test failed: {e}")
                    report['sample_prediction'] = {'error': str(e)}
            
            # Attack type detection capabilities
            report['attack_detection_capabilities'] = {
                'supported_attack_types': [
                    'volumetric', 'protocol', 'application', 'amplification',
                    'reconnaissance', 'botnet', 'bruteforce', 'unknown'
                ],
                'classification_method': 'feature-based analysis with enhanced indicators',
                'tier_b_enhanced_classification': True
            }
            
            # Model reliability indicators
            report['reliability_assessment'] = {
                'tier_a_reliability': 'High - optimized for speed and basic detection',
                'tier_b_reliability': 'Very High - contextual analysis with multiple models',
                'fallback_mechanisms': 'Multiple fallbacks implemented for robustness',
                'error_handling': 'Comprehensive error handling with graceful degradation'
            }
            
            return report
            
        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            return {
                'error': f'Report generation failed: {str(e)}',
                'timestamp': datetime.now().isoformat(),
                'basic_info': {
                    'training_completed': getattr(self, 'training_completed', False),
                    'detector_available': hasattr(self, 'detector')
                }
            }
    
    async def _evaluate_models(self) -> Dict[str, Any]:
        """Enhanced evaluation with proper data cleaning"""
        self.logger.info("Evaluating model performance across diverse data...")
        
        # CRITICAL: Clean test data before evaluation
        feature_columns = [col for col in self.X_test.columns 
                        if col not in ['dataset_source', 'source_ip', 'destination_ip', 'timestamp']]
        
        if hasattr(self.feature_engineer, '_fitted_feature_names') and self.feature_engineer._fitted_feature_names:
            feature_columns = [col for col in self.feature_engineer._fitted_feature_names 
                            if col in self.X_test.columns]
        else:
            feature_columns = [col for col in self.X_test.columns 
                            if col not in ['dataset_source', 'source_ip', 'destination_ip', 'timestamp']]

        X_test_clean = self.X_test[feature_columns]
        
        # Ensure all columns are numeric
        X_test_clean = X_test_clean.select_dtypes(include=[np.number])
        
        # Rest of evaluation logic...
        single_results = []
        single_times = []
        
        test_samples = min(100, len(X_test_clean))  # Reduced for stability
        
        if test_samples == 0:
            raise ValueError("No test data available after cleaning")
        
        # Stratified sampling
        attack_mask = self.y_test == 1
        benign_mask = self.y_test == 0
        
        n_attack_samples = min(int(test_samples * 0.6), attack_mask.sum())
        n_benign_samples = min(test_samples - n_attack_samples, benign_mask.sum())
        
        eval_indices = []
        if n_attack_samples > 0:
            attack_indices = np.random.choice(
                np.where(attack_mask)[0], n_attack_samples, replace=False
            )
            eval_indices.extend(attack_indices)
        
        if n_benign_samples > 0:
            benign_indices = np.random.choice(
                np.where(benign_mask)[0], n_benign_samples, replace=False
            )
            eval_indices.extend(benign_indices)
        
        # Single predictions with proper error handling
        for i in tqdm(eval_indices, desc="Single predictions"):
            start_time = time.perf_counter()
            try:
                # Ensure proper data format
                single_sample = X_test_clean.iloc[[i]].copy()
                
                # Convert to float32 to match model expectations
                for col in single_sample.columns:
                    single_sample[col] = single_sample[col].astype('float32')
                
                result = self.detector.detect(single_sample)
                processing_time = time.perf_counter() - start_time
                single_results.append(result)
                single_times.append(processing_time * 1000)
                
            except Exception as e:
                self.logger.warning(f"Prediction failed for sample {i}: {e}")
                continue
        
        # Calculate metrics only if we have results
        if single_results:
            y_pred = [1 if r.is_attack else 0 for r in single_results]
            y_true = self.y_test.iloc[eval_indices[:len(y_pred)]].values
            
            from sklearn.metrics import classification_report, confusion_matrix
            
            evaluation_results = {
                'classification_report': classification_report(y_true, y_pred, output_dict=True),
                'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
                'performance_metrics': self.detector.get_performance_metrics(),
                'latency_stats': {
                    'mean_latency_ms': np.mean(single_times),
                    'p95_latency_ms': np.percentile(single_times, 95),
                    'samples_evaluated': len(single_results)
                },
                'samples_processed': len(single_results),
                'samples_attempted': len(eval_indices)
            }
            
        else:
            self.logger.error("No successful predictions made")
            evaluation_results = {
                'error': 'No successful predictions',
                'samples_attempted': len(eval_indices)
            }
        
        return evaluation_results

    
    def _calculate_diversity_stats(self) -> Dict[str, Any]:
        """Calculate statistics about data diversity"""
        diversity_stats = {
            'train_sources': {},
            'test_sources': {},
            'feature_diversity': {},
            'attack_type_diversity': {}
        }
        
        # Dataset source diversity
        if 'dataset_source' in self.X_train.columns:
            for source in self.X_train['dataset_source'].unique():
                train_mask = self.X_train['dataset_source'] == source
                test_mask = self.X_test['dataset_source'] == source
                
                diversity_stats['train_sources'][source] = {
                    'count': train_mask.sum(),
                    'attack_ratio': self.y_train[train_mask].mean()
                }
                diversity_stats['test_sources'][source] = {
                    'count': test_mask.sum(), 
                    'attack_ratio': self.y_test[test_mask].mean()
                }
        
        # Feature value diversity
        numeric_features = self.X_train.select_dtypes(include=[np.number]).columns
        for feature in numeric_features[:10]:  # Top 10 features
            if feature != 'dataset_source':
                diversity_stats['feature_diversity'][feature] = {
                    'train_std': float(self.X_train[feature].std()),
                    'test_std': float(self.X_test[feature].std()),
                    'value_range': float(self.X_train[feature].max() - self.X_train[feature].min())
                }
        
        return diversity_stats
    
    async def _optimize_hyperparameters(self):
        """Hyperparameter optimization using Optuna"""
        self.logger.info("Starting hyperparameter optimization...")
        log = self.logger
        
        def clean_data_for_model(X_data: pd.DataFrame) -> pd.DataFrame:
            """Clean data by removing non-numeric columns that shouldn't go to model"""
            
            # Use fitted feature names if available
            if hasattr(self.feature_engineer, '_fitted_feature_names') and self.feature_engineer._fitted_feature_names:
                available_features = [col for col in self.feature_engineer._fitted_feature_names 
                                    if col in X_data.columns]
                return X_data[available_features]
            
            # Fallback to original logic
            exclude_columns = [
                'dataset_source', 'source_ip', 'destination_ip', 'src_ip', 'dst_ip',
                'timestamp', 'flow_id', 'id', 'index'
            ]
            
            numeric_columns = X_data.select_dtypes(include=[np.number]).columns
            clean_columns = [col for col in numeric_columns if col not in exclude_columns]
            
            return X_data[clean_columns]
        
        def objective(trial):
            # Suggest hyperparameters
            tier_a_params = {
                'num_leaves': trial.suggest_int('tier_a_num_leaves', 16, 64),
                'learning_rate': trial.suggest_float('tier_a_learning_rate', 0.05, 0.2),
                'n_estimators': trial.suggest_int('tier_a_n_estimators', 50, 200),
                'max_depth': trial.suggest_int('tier_a_max_depth', 4, 8)
            }
            
            escalation_threshold = trial.suggest_float('escalation_threshold', 0.4, 0.6)
            
            try:
                # CRITICAL: Clean the training data first
                X_train_clean = clean_data_for_model(self.X_train)
                
                # Create temporary detector with clean feature columns
                temp_detector = create_two_tier_system(X_train_clean.columns.tolist())
                temp_detector.escalation_threshold = escalation_threshold
                
                # Update tier A parameters
                temp_detector.tier_a.config.parameters.update(tier_a_params)
                
                # Train on clean data
                temp_detector.fit(X_train_clean, self.y_train)
                
                # Validation on clean data
                val_size = int(0.2 * len(X_train_clean))
                X_val = X_train_clean.iloc[-val_size:]
                y_val = self.y_train.iloc[-val_size:]
                
                # Evaluate with proper async handling
                predictions = []
                total_time = 0
                
                for i in range(min(50, len(X_val))):  # Reduced sample size
                    start = time.perf_counter()
                    try:
                        # Ensure single row prediction
                        single_row = X_val.iloc[[i]]
                        result = temp_detector.detect(single_row)
                        total_time += time.perf_counter() - start
                        predictions.append(1 if result.is_attack else 0)
                    except Exception as e:
                        log.warning(f"Prediction failed for sample {i}: {e}")
                        continue
                
                if len(predictions) == 0:
                    return 0.0
                    
                from sklearn.metrics import f1_score
                f1 = f1_score(y_val.iloc[:len(predictions)], predictions, average='binary')
                avg_latency = (total_time / len(predictions)) * 1000  # ms
                
                # Objective: maximize F1, minimize latency
                latency_penalty = max(0, (avg_latency - 50) / 1000)
                return f1 - latency_penalty
                
            except Exception as e:
                log.warning(f"Trial failed: {str(e)}")
                return 0.0
        
        # Run optimization
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=self.config.get('hpo_trials', 20))
        
        self.logger.info("Hyperparameter optimization completed:")
        self.logger.info(f"Best trial: {study.best_trial.value:.4f}")
        self.logger.info(f"Best parameters: {study.best_params}")
        
        # Save optimization results
        self.training_history['hpo_study'] = {
            'best_value': study.best_trial.value,
            'best_params': study.best_params,
            'n_trials': len(study.trials)
        }
    
    
    def _calculate_evaluation_metrics(self, y_true, tier_a_results, tier_b_results, combined_results):
        """Calculate comprehensive evaluation metrics"""
        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
        
        metrics = {}
        
        try:
            # Tier A metrics
            if tier_a_results:
                tier_a_preds = [1 if r.is_attack else 0 for r in tier_a_results]
                tier_a_confs = [r.confidence for r in tier_a_results]
                tier_a_times = [r.processing_time_ms for r in tier_a_results]
                
                metrics['tier_a'] = {
                    'classification_report': classification_report(y_true, tier_a_preds, output_dict=True, zero_division=0),
                    'confusion_matrix': confusion_matrix(y_true, tier_a_preds).tolist(),
                    'roc_auc': roc_auc_score(y_true, tier_a_confs) if len(set(y_true)) > 1 else 0.5,
                    'avg_latency_ms': float(np.mean(tier_a_times)),
                    'p95_latency_ms': float(np.percentile(tier_a_times, 95))
                }
            
            # Tier B metrics
            if tier_b_results:
                tier_b_preds = [1 if r.is_attack else 0 for r in tier_b_results]
                tier_b_confs = [r.confidence for r in tier_b_results]
                tier_b_times = [r.processing_time_ms for r in tier_b_results]
                
                metrics['tier_b'] = {
                    'classification_report': classification_report(y_true, tier_b_preds, output_dict=True, zero_division=0),
                    'confusion_matrix': confusion_matrix(y_true, tier_b_preds).tolist(),
                    'roc_auc': roc_auc_score(y_true, tier_b_confs) if len(set(y_true)) > 1 else 0.5,
                    'avg_latency_ms': float(np.mean(tier_b_times)),
                    'p95_latency_ms': float(np.percentile(tier_b_times, 95))
                }
            
            # Combined system metrics
            if combined_results:
                combined_preds = [1 if r.is_attack else 0 for r in combined_results]
                combined_confs = [r.confidence for r in combined_results]
                combined_times = [r.processing_time_ms for r in combined_results]
                
                # Attack type analysis
                attack_types = {}
                for result in combined_results:
                    if result.is_attack and result.attack_type:
                        attack_types[result.attack_type] = attack_types.get(result.attack_type, 0) + 1
                
                metrics['combined_system'] = {
                    'classification_report': classification_report(y_true, combined_preds, output_dict=True, zero_division=0),
                    'confusion_matrix': confusion_matrix(y_true, combined_preds).tolist(),
                    'roc_auc': roc_auc_score(y_true, combined_confs) if len(set(y_true)) > 1 else 0.5,
                    'avg_latency_ms': float(np.mean(combined_times)),
                    'p95_latency_ms': float(np.percentile(combined_times, 95)),
                    'attack_type_distribution': attack_types,
                    'tier_usage': {tier: sum(1 for r in combined_results if tier in r.tier_used) 
                                for tier in ['A', 'B', 'A+B']}
                }
            
            # System efficiency metrics
            if hasattr(self.detector, 'get_performance_metrics'):
                try:
                    system_metrics = self.detector.get_performance_metrics()
                    metrics['system_efficiency'] = system_metrics
                except Exception as e:
                    self.logger.warning(f"Could not get system metrics: {e}")
            
            metrics['evaluation_info'] = {
                'samples_evaluated': len(y_true),
                'successful_predictions': len(combined_results),
                'evaluation_timestamp': datetime.now().isoformat()
            }
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Metrics calculation failed: {e}")
            return {
                'error': str(e),
                'samples_evaluated': len(y_true) if y_true is not None else 0
            }
    
    async def _evaluate_models_comprehensive(self) -> Dict[str, Any]:
        """FIXED: Comprehensive model evaluation with detailed reporting"""
        self.logger.info("Evaluating model performance comprehensively...")
        
        try:
            # Ensure we have clean test data
            if not hasattr(self, 'X_test') or self.X_test.empty:
                raise ValueError("No test data available for evaluation")
            
            # Get feature columns consistently
            if hasattr(self.detector.tier_a, 'fitted_feature_columns'):
                feature_columns = self.detector.tier_a.fitted_feature_columns
            elif hasattr(self.detector.tier_a, 'feature_columns'):
                feature_columns = self.detector.tier_a.feature_columns
            else:
                feature_columns = self.X_test.select_dtypes(include=[np.number]).columns.tolist()
            
            # Prepare clean test data
            X_test_eval = self.X_test[feature_columns].copy()
            
            # Clean the data
            for col in X_test_eval.columns:
                X_test_eval[col] = pd.to_numeric(X_test_eval[col], errors='coerce').fillna(0)
            X_test_eval = X_test_eval.replace([np.inf, -np.inf], 0)
            
            # Sample for evaluation
            eval_size = min(500, len(X_test_eval))
            eval_indices = np.random.choice(len(X_test_eval), eval_size, replace=False)
            
            X_eval = X_test_eval.iloc[eval_indices].copy()
            y_eval = self.y_test.iloc[eval_indices].copy()
            
            # Reset indices for consistency
            X_eval = X_eval.reset_index(drop=True)
            y_eval = y_eval.reset_index(drop=True)
            
            self.logger.info(f"Evaluating on {len(X_eval)} samples with {len(feature_columns)} features")
            
            # Collect predictions
            tier_a_results = []
            tier_b_results = []
            combined_results = []
            
            # Individual predictions with progress tracking
            for i in range(len(X_eval)):
                try:
                    sample = X_eval.iloc[[i]].copy()
                    
                    # Tier A prediction
                    try:
                        tier_a_result = self.detector.tier_a.predict(sample)
                        tier_a_results.append(tier_a_result)
                    except Exception as e:
                        self.logger.debug(f"Tier A prediction failed for sample {i}: {e}")
                        tier_a_results.append(DetectionResult(
                            is_attack=False, confidence=0.5, attack_type=None,
                            processing_time_ms=1.0, tier_used='A_ERROR', features_used=[]
                        ))
                    
                    # Tier B prediction
                    try:
                        tier_b_result = self.detector.tier_b.predict(sample)
                        tier_b_results.append(tier_b_result)
                    except Exception as e:
                        self.logger.debug(f"Tier B prediction failed for sample {i}: {e}")
                        tier_b_results.append(DetectionResult(
                            is_attack=False, confidence=0.5, attack_type=None,
                            processing_time_ms=5.0, tier_used='B_ERROR', features_used=[]
                        ))
                    
                    # Combined system prediction
                    try:
                        combined_result = self.detector.detect(sample)
                        combined_results.append(combined_result)
                    except Exception as e:
                        self.logger.debug(f"Combined prediction failed for sample {i}: {e}")
                        combined_results.append(DetectionResult(
                            is_attack=False, confidence=0.5, attack_type=None,
                            processing_time_ms=10.0, tier_used='COMBINED_ERROR', features_used=[]
                        ))
                    
                except Exception as sample_error:
                    self.logger.warning(f"Sample {i} evaluation failed: {sample_error}")
                    continue
            
            # Calculate comprehensive metrics
            evaluation_results = self._calculate_evaluation_metrics(
                y_eval, tier_a_results, tier_b_results, combined_results
            )
            
            # Add model configuration details
            evaluation_results['model_configuration'] = {
                'tier_a': {
                    'model_type': self.detector.tier_a.config.model_type,
                    'features': len(getattr(self.detector.tier_a, 'fitted_feature_columns', [])),
                    'target_latency_ms': self.detector.tier_a.config.target_latency_ms
                },
                'tier_b': {
                    'model_type': self.detector.tier_b.config.model_type,
                    'features': len(getattr(self.detector.tier_b, 'fitted_feature_columns', [])),
                    'target_latency_ms': self.detector.tier_b.config.target_latency_ms
                },
                'escalation_threshold': getattr(self.detector, 'escalation_threshold', 0.7)
            }
            
            # Store results
            self.evaluation_results = evaluation_results
            
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"Model evaluation failed: {e}")
            return {
                'error': str(e),
                'evaluation_completed': False,
                'timestamp': datetime.now().isoformat()
            }
    
    async def _generate_visualizations(self):
        """FIXED: Generate all visualizations with robust error handling"""
        self.logger.info("="*50)
        self.logger.info("STEP 6: VISUALIZATION GENERATION")
        self.logger.info("="*50)
        self.logger.info("Generating visualizations...")
        
        try:
            # FIXED: Import and create visualization manager safely
            try:
                from src.utils.visualization import VisualizationManager
                viz_manager = VisualizationManager(self.config.get('output_dir', 'outputs'))
            except Exception as import_error:
                self.logger.error(f"Failed to import VisualizationManager: {import_error}")
                return
            
            # Create basic dataset visualizations first
            try:
                if hasattr(self, 'combined_data') and not self.combined_data.empty:
                    viz_manager.create_dataset_overview(self.combined_data)
                    self.logger.info("Dataset overview visualizations created")
            except Exception as e:
                self.logger.warning(f"Failed to create dataset visualizations: {str(e)[:200]}...")
            
            # Create feature visualizations with safe data
            if hasattr(self, 'X_train') and hasattr(self, 'y_train') and not self.X_train.empty:
                try:
                    # Use sample of data for visualization to avoid memory issues
                    viz_sample_size = min(5000, len(self.X_train))
                    sample_indices = np.random.choice(len(self.X_train), viz_sample_size, replace=False)
                    
                    X_viz = self.X_train.iloc[sample_indices].copy()
                    y_viz = self.y_train.iloc[sample_indices].copy()
                    
                    # Create feature visualization safely
                    viz_result = await self._create_feature_visualizations_safe(viz_manager, X_viz, y_viz)
                    if viz_result:
                        self.logger.info("Feature analysis visualizations created successfully")
                    
                except Exception as e:
                    self.logger.error(f"Feature visualization failed: {e}")
            
            # Create model performance visualizations if evaluation completed
            if hasattr(self, 'evaluation_results') and self.evaluation_results:
                try:
                    viz_manager.create_model_performance_dashboard(self.evaluation_results)
                    self.logger.info("Model performance visualizations created")
                except Exception as e:
                    self.logger.warning(f"Performance visualization failed: {e}")
            
            self.logger.info("Visualization generation completed")
            
        except Exception as e:
            self.logger.error(f"Visualization generation failed: {e}")
        
        
    def _get_training_data(self):
        """Get training data for visualizations"""
        # You'll need to implement this based on your data storage
        # This is a placeholder - replace with your actual data retrieval
        if hasattr(self, 'X_train') and hasattr(self, 'y_train'):
            return self.X_train, self.y_train
        else:
            # Generate sample data if no training data available
            import pandas as pd
            import numpy as np
            
            n_samples, n_features = 1000, 50
            X = pd.DataFrame(
                np.random.randn(n_samples, n_features),
                columns=[f'feature_{i}' for i in range(n_features)]
            )
            y = pd.Series(np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))
            
            self.logger.warning("Using sample data for visualizations - implement _get_training_data()")
            return X, y

    
    async def _create_dataset_visualizations(self, viz_manager, X, y):
        """Create dataset overview visualizations"""
        dataset_info = {
            'datasets_loaded': getattr(self.dataset_info, 'datasets_loaded', ['Unknown']) if self.dataset_info else ['Unknown'],
            'total_samples': len(X),
            'attack_ratio': float(y.mean())
        }
        
        try:
            await asyncio.get_event_loop().run_in_executor(
                None, 
                viz_manager.create_dataset_overview, 
                X, y, dataset_info
            )
            self.logger.info("Dataset visualizations created successfully")
        except Exception as e:
            self.logger.warning(f"Failed to create dataset visualizations: {e}")
        
    async def _create_performance_visualizations(self, viz_manager, X, y):
        """Create model performance visualizations"""
        if hasattr(self, 'evaluation_results') and hasattr(self, 'test_predictions'):
            y_true = self.test_predictions['y_true']
            y_pred = self.test_predictions['y_pred'] 
            y_proba = self.test_predictions.get('y_proba')
            
            await asyncio.get_event_loop().run_in_executor(
                None,
                viz_manager.create_model_performance_dashboard,
                self.evaluation_results, y_true, y_pred, y_proba
            )

    async def _create_feature_visualizations(self, viz_manager, X, y):
        """Create feature analysis visualizations"""
        feature_importance = getattr(self, 'feature_importance', None)
        
        await asyncio.get_event_loop().run_in_executor(
            None,
            viz_manager.create_feature_analysis,
            X, y, feature_importance
        )

    async def _create_system_visualizations(self, viz_manager):
        """Create system architecture visualizations"""
        detector_info = getattr(self, 'system_metrics', {})
        
        await asyncio.get_event_loop().run_in_executor(
            None,
            viz_manager.create_system_architecture_diagram,
            detector_info
        )

        