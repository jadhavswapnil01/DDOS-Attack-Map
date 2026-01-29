"""
Advanced Logging Setup for DDoS Detection System
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import json
import traceback
import torch


class ColorFormatter(logging.Formatter):
    """Custom formatter with colors for console output"""
    
    # Color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green  
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }
    
    def format(self, record):
        # Add color to levelname
        levelname = record.levelname
        if levelname in self.COLORS:
            colored_levelname = f"{self.COLORS[levelname]}{levelname}{self.COLORS['RESET']}"
            record.levelname = colored_levelname
        
        # Format the message
        formatted = super().format(record)
        
        # Reset levelname for other handlers
        record.levelname = levelname
        
        return formatted


class StructuredFormatter(logging.Formatter):
    """JSON structured logging formatter"""
    
    def format(self, record):
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
        
        # Add extra fields
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname', 
                          'filename', 'module', 'exc_info', 'exc_text', 'stack_info',
                          'lineno', 'funcName', 'created', 'msecs', 'relativeCreated',
                          'thread', 'threadName', 'processName', 'process', 'getMessage']:
                log_entry[key] = value
        
        return json.dumps(log_entry)


class MLFlowHandler(logging.Handler):
    """Custom handler to log to MLFlow"""
    
    def __init__(self):
        super().__init__()
        self.logs = []
    
    def emit(self, record):
        try:
            log_entry = {
                'timestamp': datetime.fromtimestamp(record.created).isoformat(),
                'level': record.levelname,
                'message': record.getMessage(),
                'logger': record.name
            }
            self.logs.append(log_entry)
            
            # Log to MLFlow if available
            try:
                import mlflow
                mlflow.log_text(
                    text=record.getMessage(),
                    artifact_file=f"logs/{record.levelname.lower()}.log"
                )
            except ImportError:
                pass  # MLFlow not available
            except Exception:
                pass  # MLFlow not active
                
        except Exception:
            self.handleError(record)
    
    def get_logs(self):
        return self.logs.copy()


class ProgressHandler(logging.Handler):
    """Handler that integrates with tqdm progress bars"""
    
    def __init__(self):
        super().__init__()
    
    def emit(self, record):
        try:
            # Use tqdm.write to avoid interfering with progress bars
            from tqdm import tqdm
            tqdm.write(self.format(record))
        except ImportError:
            # Fallback to print
            print(self.format(record))
        except Exception:
            self.handleError(record)


def setup_logging(log_level: str = 'INFO', 
                 log_file: Optional[str] = None,
                 structured_logging: bool = False,
                 enable_mlflow: bool = False) -> logging.Logger:
    """
    Setup comprehensive logging for the DDoS detection system
    
    Args:
        log_level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        log_file: Path to log file (optional)
        structured_logging: Enable JSON structured logging
        enable_mlflow: Enable MLFlow logging integration
    
    Returns:
        Configured logger
    """
    
    # Create main logger
    logger = logging.getLogger('ddos_detection')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    if structured_logging:
        console_formatter = StructuredFormatter()
    else:
        console_formatter = ColorFormatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Rotating file handler
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        
        if structured_logging:
            file_formatter = StructuredFormatter()
        else:
            file_formatter = logging.Formatter(
                fmt='%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"Logging to file: {log_path}")
    
    # MLFlow handler if enabled
    if enable_mlflow:
        try:
            mlflow_handler = MLFlowHandler()
            mlflow_handler.setLevel(logging.INFO)
            logger.addHandler(mlflow_handler)
            logger.info("MLFlow logging enabled")
        except Exception as e:
            logger.warning(f"Failed to setup MLFlow logging: {e}")
    
    # Progress handler for tqdm integration
    progress_handler = ProgressHandler()
    progress_handler.setLevel(logging.WARNING)  # Only warnings and errors
    progress_handler.setFormatter(
        ColorFormatter(fmt='%(levelname)s: %(message)s')
    )
    logger.addHandler(progress_handler)
    
    # Set levels for external libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('asyncio').setLevel(logging.WARNING)
    
    # MLflow and optuna can be verbose
    logging.getLogger('mlflow').setLevel(logging.WARNING)
    logging.getLogger('optuna').setLevel(logging.WARNING)
    
    logger.info(f"Logging setup complete - Level: {log_level}")
    return logger


def create_training_logger(output_dir: str, 
                          log_level: str = 'INFO',
                          run_id: Optional[str] = None) -> logging.Logger:
    """
    Create a specialized logger for training runs
    
    Args:
        output_dir: Directory for log files
        log_level: Logging level
        run_id: Optional run identifier
        
    Returns:
        Configured logger
    """
    
    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    log_file = Path(output_dir) / f"training_{run_id}.log"
    
    return setup_logging(
        log_level=log_level,
        log_file=str(log_file),
        structured_logging=False,
        enable_mlflow=True
    )


def create_inference_logger(log_level: str = 'INFO') -> logging.Logger:
    """
    Create a logger optimized for inference/production use
    
    Args:
        log_level: Logging level
        
    Returns:
        Configured logger for inference
    """
    
    return setup_logging(
        log_level=log_level,
        log_file=None,  # No file logging in production
        structured_logging=True,  # JSON for log aggregation
        enable_mlflow=False
    )


class LoggingContext:
    """Context manager for temporary logging configuration"""
    
    def __init__(self, logger_name: str, level: str, handlers: list = None):
        self.logger_name = logger_name
        self.level = level
        self.handlers = handlers or []
        self.original_level = None
        self.original_handlers = []
    
    def __enter__(self):
        logger = logging.getLogger(self.logger_name)
        self.original_level = logger.level
        self.original_handlers = logger.handlers.copy()
        
        # Set new configuration
        logger.setLevel(getattr(logging, self.level.upper()))
        
        for handler in self.handlers:
            logger.addHandler(handler)
        
        return logger
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        logger = logging.getLogger(self.logger_name)
        
        # Restore original configuration
        logger.setLevel(self.original_level)
        logger.handlers = self.original_handlers


def log_function_call(func):
    """Decorator to log function calls with timing"""
    
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        start_time = time.time()
        
        logger.debug(f"Calling {func.__name__} with args={len(args)}, kwargs={list(kwargs.keys())}")
        
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            logger.debug(f"Completed {func.__name__} in {duration:.4f}s")
            return result
            
        except Exception as e:
            duration = time.time() - start_time
            logger.error(f"Failed {func.__name__} after {duration:.4f}s: {e}")
            raise
    
    return wrapper


def log_model_metrics(metrics: dict, prefix: str = ""):
    """Log model performance metrics with proper formatting"""
    
    logger = logging.getLogger('ddos_detection.metrics')
    
    logger.info("=" * 50)
    logger.info(f"{prefix}MODEL PERFORMANCE METRICS")
    logger.info("=" * 50)
    
    for metric_name, value in metrics.items():
        if isinstance(value, dict):
            logger.info(f"{metric_name}:")
            for sub_metric, sub_value in value.items():
                if isinstance(sub_value, float):
                    logger.info(f"  {sub_metric}: {sub_value:.4f}")
                else:
                    logger.info(f"  {sub_metric}: {sub_value}")
        elif isinstance(value, float):
            logger.info(f"{metric_name}: {value:.4f}")
        else:
            logger.info(f"{metric_name}: {value}")
    
    logger.info("=" * 50)


# Example usage and testing
if __name__ == "__main__":
    import time
    
    # Test basic logging setup
    logger = setup_logging(
        log_level='DEBUG',
        log_file='test_logs/ddos_system.log',
        structured_logging=False,
        enable_mlflow=False
    )
    
    # Test different log levels
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.critical("This is a critical message")
    
    # Test structured logging
    structured_logger = setup_logging(
        log_level='INFO',
        structured_logging=True
    )
    
    structured_logger.info("Structured log message", extra={
        'user_id': '12345',
        'action': 'model_prediction',
        'latency_ms': 45.2
    })
    
    # Test function decorator
    @log_function_call
    def sample_function(x, y, debug=False):
        time.sleep(0.1)
        return x + y
    
    result = sample_function(1, 2, debug=True)
    print(f"Function result: {result}")
    
    # Test metrics logging
    sample_metrics = {
        'accuracy': 0.9542,
        'precision': 0.9234,
        'recall': 0.8876,
        'f1_score': 0.9051,
        'confusion_matrix': [[850, 23], [45, 182]],
        'latency_stats': {
            'mean_ms': 42.5,
            'p95_ms': 67.8,
            'p99_ms': 89.2
        }
    }
    
    log_model_metrics(sample_metrics, "TRAINING ")