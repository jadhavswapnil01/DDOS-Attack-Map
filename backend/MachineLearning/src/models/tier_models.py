"""
Two-Tier DDoS Detection Models - FIXED VERSION
Bug fixes for:
1. ONNX conversion error
2. Ensemble prediction shape mismatch 
3. Graph model prediction issues
4. Temporal model prediction fixes
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
import asyncio
from pathlib import Path
import joblib
import json
from datetime import datetime, timedelta
from collections import deque, defaultdict
import warnings
import sys
from tqdm import tqdm
import traceback

import tqdm
warnings.filterwarnings('ignore')
import torch
import time
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import sys

# Conditional imports with error handling
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import torch_geometric
    from torch_geometric.nn import GCNConv, global_mean_pool
    from torch_geometric.data import Data
    GEOMETRIC_AVAILABLE = True
except ImportError:
    GEOMETRIC_AVAILABLE = False

try:
    import onnx
    import onnxruntime as ort
    from skl2onnx import convert_lightgbm
    from skl2onnx.common.data_types import FloatTensorType
    ONNX_AVAILABLE = True
    ONNX_CONVERSION_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    ONNX_CONVERSION_AVAILABLE = False

# Core ML libraries
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import lightgbm as lgb
import xgboost as xgb

# Deep learning
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torch_geometric
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.loader import DataLoader as GeometricDataLoader
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
import tqdm
import sys
import codecs

# Model optimization (with fallback handling)
try:
    import onnx
    import onnxruntime as ort
    from onnxmltools.convert import convert_lightgbm
    from onnxmltools.utils import save_model
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("ONNX not available, using standard models")

try:
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    ONNX_CONVERSION_AVAILABLE = True
except ImportError:
    ONNX_CONVERSION_AVAILABLE = False
    
import io
import warnings

def ensure_utf8_stdio():
    """
    Robustly ensure stdout/stderr use UTF-8 on Windows.
    Works whether sys.stdout is TextIOWrapper, BufferedWriter, or a custom stream.
    Falls back safely (no exception raised).
    """
    try:
        # Modern, safest way for Python 3.7+: reconfigure if available
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="strict", line_buffering=True)
            except Exception:
                # if reconfigure exists but fails, continue to other fallbacks
                pass

        if hasattr(sys.stderr, "reconfigure"):
            try:
                sys.stderr.reconfigure(encoding="utf-8", errors="strict", line_buffering=True)
            except Exception:
                pass

        # If stdout is not a proper TextIO with desired encoding, wrap a binary buffer
        def _wrap_stream(s):
            # If it already supports buffer attribute, use that binary buffer
            bin_stream = getattr(s, "buffer", None)
            if bin_stream is None:
                # if not available, s might already be binary (BufferedWriter) or custom.
                # io.TextIOWrapper accepts a binary-like object (write/read methods), so use s directly.
                bin_stream = s
            # Replace with TextIOWrapper for consistent encoding behaviour
            return io.TextIOWrapper(bin_stream, encoding="utf-8", errors="strict", line_buffering=True)

        # If stdout isn't a TextIOBase or encoding is not utf-8, attempt to wrap
        if not isinstance(sys.stdout, io.TextIOBase) or getattr(sys.stdout, "encoding", None) != "utf-8":
            try:
                sys.stdout = _wrap_stream(sys.stdout)
            except Exception:
                # last resort: do nothing
                pass

        if not isinstance(sys.stderr, io.TextIOBase) or getattr(sys.stderr, "encoding", None) != "utf-8":
            try:
                sys.stderr = _wrap_stream(sys.stderr)
            except Exception:
                pass

    except Exception as e:
        # Don't stop the program for stdio reconfiguration errors; warn instead.
        warnings.warn(f"Could not reconfigure stdio for utf-8: {e}", RuntimeWarning)


# use it on Windows only (or everywhere if you prefer)
if sys.platform == "win32":
    ensure_utf8_stdio()

logger = logging.getLogger(__name__)
class MemoryManager:
    """Memory monitoring and management utilities"""
    
    @staticmethod
    def check_available_memory() -> float:
        """Return available memory in GB"""
        try:
            import psutil
            return psutil.virtual_memory().available / (1024**3)
        except ImportError:
            return 8.0  # Conservative fallback
    
    @staticmethod
    def estimate_array_memory(shape: tuple, dtype=np.float32) -> float:
        """Estimate memory required for numpy array in GB"""
        if dtype == np.float32:
            bytes_per_element = 4
        elif dtype == np.float64:
            bytes_per_element = 8
        else:
            bytes_per_element = 8  # Conservative estimate
        
        total_elements = 1
        for dim in shape:
            total_elements *= dim
        
        return (total_elements * bytes_per_element) / (1024**3)
    
    @staticmethod
    def safe_array_creation(shape: tuple, dtype=np.float32, max_memory_gb: float = 2.0) -> bool:
        """Check if array creation is safe given memory constraints"""
        required_memory = MemoryManager.estimate_array_memory(shape, dtype)
        available_memory = MemoryManager.check_available_memory()
        
        return required_memory < min(max_memory_gb, available_memory * 0.7)
@dataclass
class DetectionResult:
    """Detection result container"""
    is_attack: bool
    confidence: float
    attack_type: Optional[str]
    processing_time_ms: float
    tier_used: str
    features_used: List[str]
    explanation: Optional[Dict] = None

@dataclass
class ModelConfig:
    """Model configuration container"""
    model_type: str
    parameters: Dict[str, Any]
    feature_columns: List[str]
    target_latency_ms: float
    batch_size: int = 1

class BaseTierModel(ABC):
    """Base class for tier models"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.scaler = None
        self.is_fitted = False
        self.feature_columns = config.feature_columns
        
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train the model"""
        pass
    
    @abstractmethod 
    def predict(self, X: pd.DataFrame) -> DetectionResult:
        """Make predictions"""
        pass
    
    @abstractmethod
    def predict_batch(self, X: pd.DataFrame) -> List[DetectionResult]:
        """Batch predictions for efficiency"""
        pass
    
    def save(self, path: str) -> None:
        """Save model artifacts"""
        artifacts = {
            'model': self.model,
            'scaler': self.scaler,
            'config': self.config,
            'feature_columns': self.feature_columns,
            'is_fitted': self.is_fitted,
            'model_metadata': {
                'created_at': datetime.now().isoformat(),
                'model_type': self.config.model_type,
                'num_features': len(self.feature_columns)
            }
        }
        joblib.dump(artifacts, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str) -> None:
        """Load model artifacts"""
        artifacts = joblib.load(path)
        self.model = artifacts['model']
        self.scaler = artifacts['scaler']
        self.config = artifacts['config']
        self.feature_columns = artifacts['feature_columns']
        self.is_fitted = artifacts['is_fitted']
        logger.info(f"Model loaded from {path}")

class TierAModel(BaseTierModel):
    """
    Tier A: Real-time flow classification
    Target: <50ms latency, high recall, CPU optimized
    """
    logger = logging.getLogger(__name__)
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.target_latency = 50  # ms
        self.onnx_session = None
        self.logger = logging.getLogger(__name__) 
        
    def _get_onnx_prob_output_name(self):
        """Return the best ONNX output name for probability vector (or None)."""
        if not self.onnx_session:
            return None
        try:
            outputs = self.onnx_session.get_outputs()
            # log available outputs once for debugging
            self.logger.info(f"ONNX outputs: {[{'name':o.name,'shape':o.shape} for o in outputs]}")
            # prefer an output with shape [N, >=2]
            for o in outputs:
                if len(o.shape) >= 2 and (o.shape[1] is None or o.shape[1] >= 2):
                    return o.name
            # fallback: pick 1-D array matching batch size at runtime (handled in predict_batch)
            return outputs[0].name if outputs else None
        except Exception as e:
            self.logger.warning(f"Unable to inspect ONNX outputs: {e}")
            return None

        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train lightweight model for real-time inference"""
        logger.info("Training Tier A model (real-time flow classifier)...")
        start_time = time.time()
        
        # Prepare features
        X_processed = self._prepare_features(X, fit=True)
        
        gpu_params = {}
        try:
            import torch
            if torch.cuda.is_available():
                gpu_params = {
                    'device': 'gpu',
                    'gpu_device_id': 0,
                }
                logger.info("LightGBM using GPU acceleration")
        except:
            logger.info("LightGBM using CPU")
        
        # Configure model based on type
        if self.config.model_type == 'lightgbm':
            # Fix the parameter merging issue
            base_params = {
                'objective': 'binary',
                'num_leaves': 32,
                'learning_rate': 0.1,
                'n_estimators': 100,
                'max_depth': 6,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.1,
                'reg_lambda': 0.1,
                'random_state': 42,
                'n_jobs': 1,
                'verbose': -1
            }
            # Merge GPU parameters correctly
            all_params = {**base_params, **gpu_params}
            
            self.model = lgb.LGBMClassifier(**all_params)
            
        elif self.config.model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                objective='binary:logistic',
                max_depth=5,
                learning_rate=0.1,
                n_estimators=50,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                nthread=1,
                verbosity=0
            )
            
        elif self.config.model_type == 'mlp':
            self.model = FastMLPClassifier(
                input_dim=X_processed.shape[1],
                hidden_dims=[64, 32],
                dropout=0.1
            )
        
        # Train model
        self.model.fit(X_processed, y)
        
        # FIX: Only attempt ONNX conversion if libraries are available and model is LightGBM
        if ONNX_AVAILABLE and ONNX_CONVERSION_AVAILABLE and self.config.model_type == 'lightgbm':
            self._convert_to_onnx_fixed(X_processed.iloc[:100])
        else:
            logger.info("Skipping ONNX conversion - using standard model")
        
        self.is_fitted = True
        training_time = time.time() - start_time
        logger.info(f"Tier A model trained in {training_time:.2f}s")
        
        # Validate latency
        self._validate_latency(X_processed.iloc[:10])
    
    def _convert_to_onnx_fixed(self, X_sample: pd.DataFrame) -> None:
        """FIXED: Convert model to ONNX with proper batch size handling"""
        try:
            if self.config.model_type == 'lightgbm':
                if X_sample.empty or len(X_sample) == 0:
                    self.logger.warning("Empty sample provided for ONNX conversion, skipping")
                    return
                
                # Use single sample for ONNX conversion to avoid batch size issues
                sample_array = X_sample.iloc[[0]].values.astype(np.float32)
                
                # CRITICAL FIX: Set proper initial type with batch size of 1
                initial_type = [('float_input', FloatTensorType([1, sample_array.shape[1]]))]
                
                # Convert LightGBM to ONNX
                onnx_model = convert_lightgbm(
                    self.model,
                    initial_types=initial_type,
                    target_opset=11
                )
                
                # Test ONNX model with single sample
                import tempfile
                import os
                with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as tmp_file:
                    onnx_path = tmp_file.name
                
                onnx.save_model(onnx_model, onnx_path)
                
                # Create session with proper providers
                providers = ['CPUExecutionProvider']
                if hasattr(ort, 'get_available_providers'):
                    available_providers = ort.get_available_providers()
                    if 'CUDAExecutionProvider' in available_providers:
                        providers.insert(0, 'CUDAExecutionProvider')
                
                try:
                    test_session = ort.InferenceSession(onnx_path, providers=providers)
                    
                    # Test with single sample (batch size = 1)
                    test_input = {'float_input': sample_array}
                    test_output = test_session.run(None, test_input)
                    
                    # Validate output shapes
                    self.logger.info(f"ONNX test output shapes: {[out.shape for out in test_output]}")
                    
                    # Store session and configuration
                    self.onnx_session = test_session
                    self.onnx_output_names = [o.name for o in self.onnx_session.get_outputs()]
                    self.onnx_prob_output = self._get_onnx_prob_output_name()
                    self.onnx_batch_size = 1  # Fixed batch size
                    
                    self.logger.info("ONNX conversion successful with batch size 1")
                    
                except Exception as test_error:
                    self.logger.warning(f"ONNX model validation failed: {test_error}")
                    try:
                        os.unlink(onnx_path)
                    except:
                        pass
                    self.onnx_session = None
                    
        except Exception as e:
            self.logger.warning(f"ONNX conversion failed: {e}, using original model")
            self.onnx_session = None
    
    def _prepare_features(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """FIXED: Prepare features with robust column handling"""
        if X.empty:
            # Return empty dataframe with correct columns if input is empty
            if hasattr(self, 'feature_columns'):
                return pd.DataFrame(columns=self.feature_columns)
            else:
                return pd.DataFrame()
        
        # Get intersection of required and available features
        if hasattr(self, 'feature_columns'):
            available_features = [f for f in self.feature_columns if f in X.columns]
            if not available_features:
                self.logger.warning("No matching features found, using all available numeric columns")
                numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
                available_features = numeric_cols[:min(50, len(numeric_cols))]  # Limit features
        else:
            # If no feature_columns defined, use all numeric columns
            available_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if not available_features:
            raise ValueError("No valid features available for processing")
        
        X_selected = X[available_features].copy()
        
        # Handle missing values
        X_selected = X_selected.fillna(0)
        
        # Handle infinite values
        X_selected = X_selected.replace([np.inf, -np.inf], 0)
        
        # Scale features
        if fit:
            from sklearn.preprocessing import RobustScaler
            self.scaler = RobustScaler()
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X_selected),
                columns=X_selected.columns,
                index=X_selected.index
            )
            # Store feature columns for consistency
            self.feature_columns = X_selected.columns.tolist()
            self.top_features = X_selected.columns.tolist()[:50]  # Store top features
        else:
            if not hasattr(self, 'scaler') or self.scaler is None:
                self.logger.warning("Scaler not fitted, using identity scaling")
                X_scaled = X_selected
            else:
                try:
                    X_scaled = pd.DataFrame(
                        self.scaler.transform(X_selected),
                        columns=X_selected.columns,
                        index=X_selected.index
                    )
                except ValueError as e:
                    self.logger.warning(f"Scaling failed: {e}, using identity scaling")
                    X_scaled = X_selected
        
        return X_scaled
    
    def predict(self, X: pd.DataFrame) -> DetectionResult:
        """Single prediction with latency monitoring"""
        start_time = time.perf_counter()
        
        try:
            # Prepare features
            X_processed = self._prepare_features(X)
            
            # Make prediction
            if self.onnx_session:
                # Use ONNX for fastest inference
                input_data = X_processed.values.astype(np.float32)
                pred_proba = self.onnx_session.run(None, {'float_input': input_data})[1]
                confidence = float(pred_proba[0][1])  # Probability of attack
            else:
                # Use original model
                pred_proba = self.model.predict_proba(X_processed)
                confidence = float(pred_proba[0][1])
            
            is_attack = confidence > 0.5
            processing_time = (time.perf_counter() - start_time) * 1000  # Convert to ms
            
            return DetectionResult(
                is_attack=is_attack,
                confidence=confidence,
                attack_type='unknown' if is_attack else None,
                processing_time_ms=processing_time,
                tier_used='A',
                features_used=self.top_features if hasattr(self, 'top_features') else []
            )
            
        except Exception as e:
            logger.error(f"Tier A prediction failed: {e}")
            return DetectionResult(
                is_attack=False,
                confidence=0.0,
                attack_type=None,
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
                tier_used='A_ERROR',
                features_used=[]
            )
    
    def predict_batch(self, X: pd.DataFrame) -> List[DetectionResult]:
        """FIXED: Robust batch prediction with proper ONNX handling"""
        start_time = time.perf_counter()
        
        try:
            if len(X) == 0:
                return []

            X_processed = self._prepare_features(X)
            X_array = X_processed.values.astype(np.float32)
            n_samples = len(X_array)

            confidences = []

            if self.onnx_session:
                self.logger.debug(f"Using ONNX for batch prediction of {n_samples} samples")
                
                # CRITICAL FIX: Process one sample at a time for ONNX to avoid shape mismatch
                input_name = self.onnx_session.get_inputs()[0].name
                
                for i in range(n_samples):
                    try:
                        # Process single sample with shape [1, features]
                        sample = X_array[i:i+1]  # Keep batch dimension
                        onnx_outputs = self.onnx_session.run(None, {input_name: sample})
                        
                        # Extract probability
                        if len(onnx_outputs) >= 2:
                            # Typical LightGBM ONNX output: [labels, probabilities]
                            probs = onnx_outputs[1]
                            if probs.ndim == 2 and probs.shape[1] >= 2:
                                conf = float(probs[0][1])  # Positive class probability
                            else:
                                conf = float(probs[0])
                        else:
                            # Single output case
                            conf = float(onnx_outputs[0][0])
                        
                        confidences.append(conf)
                        
                    except Exception as sample_error:
                        self.logger.warning(f"ONNX prediction failed for sample {i}: {sample_error}")
                        confidences.append(0.5)  # Fallback
            else:
                # Use sklearn model
                pred_proba = self.model.predict_proba(X_processed)
                confidences = [float(p) for p in pred_proba[:, 1]]

            # Build results
            processing_time = (time.perf_counter() - start_time) * 1000
            per_sample_time = processing_time / max(1, n_samples)
            top_features = getattr(self, 'top_features', [])

            results = []
            for conf in confidences:
                results.append(DetectionResult(
                    is_attack=(conf > 0.5),
                    confidence=conf,
                    attack_type='unknown' if conf > 0.5 else None,
                    processing_time_ms=per_sample_time,
                    tier_used='A',
                    features_used=top_features
                ))

            return results

        except Exception as e:
            self.logger.error(f"Tier A batch prediction failed: {e}")
            return [DetectionResult(
                is_attack=False,
                confidence=0.5,
                attack_type=None,
                processing_time_ms=1.0,
                tier_used='A_ERROR',
                features_used=[]
            ) for _ in range(len(X))]
    
    def _validate_latency(self, X_sample: pd.DataFrame) -> None:
        """Validate that model meets latency requirements"""
        latencies = []
        for _ in range(10):  # Test 10 times
            start = time.perf_counter()
            self.predict(X_sample.iloc[[0]])
            latency = (time.perf_counter() - start) * 1000
            latencies.append(latency)
        
        avg_latency = np.mean(latencies)
        p95_latency = np.percentile(latencies, 95)
        
        logger.info(f"Tier A latency - Avg: {avg_latency:.2f}ms, P95: {p95_latency:.2f}ms")
        
        if p95_latency > self.target_latency:
            logger.warning(f"Tier A P95 latency ({p95_latency:.2f}ms) exceeds target ({self.target_latency}ms)")

class TierBModel(BaseTierModel):
    """
    Tier B: Contextual analysis with temporal patterns
    Target: 1-5s latency, high precision, GPU optimized
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.target_latency = 2000  # ms
        self.temporal_buffer = deque(maxlen=1000)
        self.graph_model = None
        self.temporal_model = None
        self.simple_ensemble = None  # Fallback ensemble
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)
        self.memory_manager = MemoryManager()
        # Better ensemble configuration
        self.ensemble_weights = {
            'temporal': 0.4,
            'graph': 0.3,
            'simple': 0.3  # Add simple model as backup
        }
        available_memory = self.memory_manager.check_available_memory()
    
        self.logger.info(f"Initializing Tier B with {available_memory:.1f} GB available memory")
        
        # ADAPTIVE CONFIGURATION: Adjust model complexity based on available memory
        if available_memory < 4.0:
            self.logger.warning("Low memory detected, enabling memory-constrained mode")
            self.memory_constrained = True
            
            # Reduce ensemble complexity
            self.ensemble_weights = {
                'simple': 0.7,    # Rely more on simple models
                'temporal': 0.2,  # Reduce temporal model weight
                'graph': 0.1      # Minimal graph model weight
            }
        else:
            self.memory_constrained = False
            
            # Standard ensemble weights
            self.ensemble_weights = {
                'temporal': 0.4,
                'graph': 0.3,
                'simple': 0.3
            }


    def _create_graph_data_memory_safe(self, X: pd.DataFrame, y: pd.Series) -> List[Data]:
        """
        MEMORY SAFE: Create graph data with memory monitoring and size limits
        """
        graphs = []
        
        try:
            # MEMORY PROTECTION: Smaller batch sizes for graph creation
            batch_size = 50  # Reduced from 100
            max_graphs = 100  # Limit total number of graphs
            graphs_created = 0
            
            for i in range(0, len(X), batch_size):
                if graphs_created >= max_graphs:
                    self.logger.info(f"Reached graph limit ({max_graphs}), stopping creation")
                    break
                    
                batch_X = X.iloc[i:i+batch_size]
                batch_y = y.iloc[i:i+batch_size]
                
                num_nodes = len(batch_X)
                if num_nodes < 2:
                    continue
                
                # MEMORY CHECK: Validate graph size before creation
                max_edges = (num_nodes * (num_nodes - 1)) // 2
                edge_memory_gb = (max_edges * 2 * 8) / (1024**3)  # 2 coords, int64
                
                if edge_memory_gb > 0.1:  # Limit edge memory to 100MB per graph
                    # Reduce nodes to manageable size
                    max_nodes = 20
                    if num_nodes > max_nodes:
                        node_indices = np.random.choice(num_nodes, max_nodes, replace=False)
                        batch_X = batch_X.iloc[node_indices]
                        batch_y = batch_y.iloc[node_indices]
                        num_nodes = max_nodes
                
                # Create edges efficiently (limit to k-nearest neighbors)
                k = min(5, num_nodes - 1)  # Connect each node to at most 5 others
                edge_list = []
                
                for node_idx in range(num_nodes):
                    # Connect to k random other nodes
                    other_nodes = [j for j in range(num_nodes) if j != node_idx]
                    if len(other_nodes) > 0:
                        selected_neighbors = np.random.choice(
                            other_nodes, 
                            min(k, len(other_nodes)), 
                            replace=False
                        )
                        for neighbor in selected_neighbors:
                            edge_list.append([node_idx, neighbor])
                
                if not edge_list:
                    continue
                
                edge_index = torch.LongTensor(edge_list).t().contiguous()
                
                # Node features with memory optimization
                try:
                    x = torch.FloatTensor(batch_X.values.astype(np.float32))  # Use float32
                    y_graph = torch.LongTensor([int(batch_y.mean() > 0.5)])
                    
                    graph_data = Data(x=x, edge_index=edge_index, y=y_graph)
                    graphs.append(graph_data)
                    graphs_created += 1
                    
                except Exception as graph_error:
                    self.logger.debug(f"Failed to create graph {i//batch_size}: {graph_error}")
                    continue
            
            self.logger.info(f"Created {len(graphs)} memory-safe graphs")
            
        except Exception as e:
            logger.warning(f"Error creating graph data: {e}")
        
        return graphs


    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train complex model for contextual analysis"""
        logger.info("Training Tier B model (contextual analysis)...")
        start_time = time.time()
        
        # Prepare features
        X_processed = self._prepare_features(X, fit=True)
        
        # Split into train/val for deep learning
        X_train, X_val, y_train, y_val = train_test_split(
            X_processed, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train ensemble of models
        self._train_temporal_model(X_train, X_val, y_train, y_val)
        self._train_graph_model(X_train, X_val, y_train, y_val)
        self._train_ensemble_combiner_fixed(X_val, y_val)
        
        self.is_fitted = True
        training_time = time.time() - start_time
        logger.info(f"Tier B model trained in {training_time:.2f}s")
    
    def _train_ensemble_combiner_fixed(self, X_val, y_val):
            """ENHANCED: Improved ensemble training with better base models"""
            logger.info("Training enhanced ensemble combiner...")
            
            # Train multiple strong base models
            base_models = []
            base_predictions = []
            
            # Model 1: Enhanced LightGBM
            lgb_model = lgb.LGBMClassifier(
                objective='binary',
                num_leaves=64,  # Increased complexity
                learning_rate=0.01,  # Lower LR for better convergence
                n_estimators=300,  # More trees
                max_depth=8,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                verbosity=-1,
                random_state=42,
                class_weight='balanced'  # Handle imbalanced data
            )
            
            try:
                lgb_model.fit(X_val, y_val)
                lgb_pred = lgb_model.predict_proba(X_val)[:, 1]
                base_models.append(('lgb', lgb_model))
                base_predictions.append(lgb_pred)
            except Exception as e:
                logger.error(f"LightGBM training failed: {e}")
                base_predictions.append(np.full(len(X_val), 0.5))
            
            # Model 2: XGBoost
            xgb_model = xgb.XGBClassifier(
                objective='binary:logistic',
                max_depth=7,
                learning_rate=0.01,
                n_estimators=200,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                verbosity=0,
                scale_pos_weight=len(y_val[y_val==0]) / len(y_val[y_val==1])  # Handle imbalance
            )
            
            try:
                xgb_model.fit(X_val, y_val)
                xgb_pred = xgb_model.predict_proba(X_val)[:, 1]
                base_models.append(('xgb', xgb_model))
                base_predictions.append(xgb_pred)
            except Exception as e:
                logger.error(f"XGBoost training failed: {e}")
                base_predictions.append(np.full(len(X_val), 0.5))
            
            # Model 3: Random Forest (robust baseline)
            from sklearn.ensemble import RandomForestClassifier
            rf_model = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            
            try:
                rf_model.fit(X_val, y_val)
                rf_pred = rf_model.predict_proba(X_val)[:, 1]
                base_models.append(('rf', rf_model))
                base_predictions.append(rf_pred)
            except Exception as e:
                logger.error(f"Random Forest training failed: {e}")
                base_predictions.append(np.full(len(X_val), 0.5))
            
            # Store the best performing traditional model as fallback
            self.simple_ensemble = lgb_model if base_models else None
            
            # Get predictions from complex models with limited samples
            sample_size = min(len(X_val), 500)  # Limit for computational efficiency
            sample_indices = np.random.choice(len(X_val), sample_size, replace=False)
            
            temporal_preds = []
            graph_preds = []
            
            for i in sample_indices:
                X_sample = X_val.iloc[[i]]
                
                # Temporal predictions
                try:
                    temp_pred = self._get_temporal_predictions_safe(X_sample)
                    temporal_preds.append(temp_pred)
                except Exception:
                    temporal_preds.append(0.5)
                
                # Graph predictions
                try:
                    graph_pred = self._get_graph_predictions_safe(X_sample)
                    graph_preds.append(graph_pred)
                except Exception:
                    graph_preds.append(0.5)
            
            temporal_preds = np.array(temporal_preds)
            graph_preds = np.array(graph_preds)
            y_sample = y_val.iloc[sample_indices].values
            
            # Evaluate all models
            model_scores = []
            
            # Evaluate base models
            for name, pred in zip(['lgb', 'xgb', 'rf'], base_predictions):
                try:
                    pred_sample = pred[sample_indices] if len(pred) > max(sample_indices) else np.full(len(sample_indices), 0.5)
                    acc = accuracy_score(y_sample, (pred_sample > 0.5).astype(int))
                    f1 = f1_score(y_sample, (pred_sample > 0.5).astype(int), average='weighted', zero_division=0)
                    combined_score = 0.7 * acc + 0.3 * f1  # Weighted score
                    model_scores.append((name, combined_score, pred_sample))
                    logger.info(f"{name} model - Accuracy: {acc:.4f}, F1: {f1:.4f}, Combined: {combined_score:.4f}")
                except Exception as e:
                    logger.error(f"Error evaluating {name}: {e}")
                    model_scores.append((name, 0.0, np.full(len(sample_indices), 0.5)))
            
            # Evaluate complex models
            if len(temporal_preds) > 0:
                try:
                    temp_acc = accuracy_score(y_sample, (temporal_preds > 0.5).astype(int))
                    temp_f1 = f1_score(y_sample, (temporal_preds > 0.5).astype(int), average='weighted', zero_division=0)
                    temp_score = 0.7 * temp_acc + 0.3 * temp_f1
                    model_scores.append(('temporal', temp_score, temporal_preds))
                    logger.info(f"Temporal model - Accuracy: {temp_acc:.4f}, F1: {temp_f1:.4f}, Combined: {temp_score:.4f}")
                except Exception:
                    model_scores.append(('temporal', 0.0, temporal_preds))
            
            if len(graph_preds) > 0:
                try:
                    graph_acc = accuracy_score(y_sample, (graph_preds > 0.5).astype(int))
                    graph_f1 = f1_score(y_sample, (graph_preds > 0.5).astype(int), average='weighted', zero_division=0)
                    graph_score = 0.7 * graph_acc + 0.3 * graph_f1
                    model_scores.append(('graph', graph_score, graph_preds))
                    logger.info(f"Graph model - Accuracy: {graph_acc:.4f}, F1: {graph_f1:.4f}, Combined: {graph_score:.4f}")
                except Exception:
                    model_scores.append(('graph', 0.0, graph_preds))
            
            # Select best models and create weighted ensemble
            model_scores.sort(key=lambda x: x[1], reverse=True)
            
            # Use top 3 models
            top_models = model_scores[:3]
            total_score = sum(score for _, score, _ in top_models) + 1e-8
            
            # Create ensemble weights
            ensemble_weights = {}
            ensemble_preds = np.zeros(len(sample_indices))
            
            for name, score, preds in top_models:
                weight = score / total_score
                ensemble_weights[name] = weight
                ensemble_preds += weight * preds
            
            # Evaluate final ensemble
            try:
                ensemble_acc = accuracy_score(y_sample, (ensemble_preds > 0.5).astype(int))
                ensemble_f1 = f1_score(y_sample, (ensemble_preds > 0.5).astype(int), average='weighted', zero_division=0)
                ensemble_roc = roc_auc_score(y_sample, ensemble_preds)
                
                logger.info(f"Final Ensemble - Accuracy: {ensemble_acc:.4f}, F1: {ensemble_f1:.4f}, ROC-AUC: {ensemble_roc:.4f}")
                logger.info(f"Ensemble composition: {ensemble_weights}")
                
            except Exception as e:
                logger.error(f"Ensemble evaluation failed: {e}")
                ensemble_acc = 0.5
            
            # Store ensemble configuration
            self.ensemble_weights = ensemble_weights
            self.base_models = dict(base_models)
            
            # Store model ranking for prediction routing
            self.model_ranking = [name for name, _, _ in top_models]
            
            return ensemble_acc
        
        
    def _get_temporal_predictions_safe(self, X: pd.DataFrame) -> float:
        """Safer temporal predictions with better validation"""
        try:
            if self.temporal_model is None:
                return 0.5
                
            # Check buffer size
            if len(self.temporal_buffer) < 3:
                return 0.5
                
            # Create sequence with better validation
            recent_data = list(self.temporal_buffer)[-10:]  # Use more data
            
            if not recent_data:
                return 0.5
            
            # Convert to consistent format
            sequence_df = pd.DataFrame(recent_data)
            numeric_cols = sequence_df.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) == 0:
                return 0.5
            
            # Use consistent features
            if hasattr(self, 'temporal_features'):
                available_features = [f for f in self.temporal_features if f in numeric_cols]
            else:
                available_features = numeric_cols[:20]  # Limit features
            
            if not available_features:
                return 0.5
                
            sequence_data = sequence_df[available_features].fillna(0)
            
            # Ensure minimum length
            while len(sequence_data) < 5:
                sequence_data = pd.concat([sequence_data, sequence_data.iloc[[-1]]], ignore_index=True)
            
            # Convert to tensor
            sequence_array = sequence_data.values.astype(np.float32)
            
            # Validate dimensions
            expected_dim = getattr(self.temporal_model, 'input_dim', sequence_array.shape[1])
            if sequence_array.shape[1] != expected_dim:
                if sequence_array.shape[1] < expected_dim:
                    padded = np.zeros((sequence_array.shape[0], expected_dim), dtype=np.float32)
                    padded[:, :sequence_array.shape[1]] = sequence_array
                    sequence_array = padded
                else:
                    sequence_array = sequence_array[:, :expected_dim]
            
            # Make prediction
            self.temporal_model.eval()
            with torch.no_grad():
                seq_tensor = torch.FloatTensor(sequence_array).unsqueeze(0).to(self.device)
                output = torch.sigmoid(self.temporal_model(seq_tensor))
                return float(output.cpu().numpy().item())
                
        except Exception as e:
            logger.debug(f"Temporal prediction error: {e}")
            return 0.5
    
    def _train_temporal_model(self, X_train, X_val, y_train, y_val):
        """
        MEMORY SAFE: Train LSTM for temporal patterns with intelligent memory management
        """
        logger.info("Training temporal LSTM model with memory optimization...")
        
        # MEMORY CHECK: Validate input sizes before processing
        train_size = len(X_train)
        val_size = len(X_val)
        feature_count = len(self.feature_columns)
        
        self.logger.info(f"Temporal training data: {train_size} train, {val_size} val, {feature_count} features")
        
        # Calculate potential memory usage
        estimated_memory_gb = (train_size * 10 * feature_count * 4) / (1024**3)  # float32
        self.logger.info(f"Estimated memory usage: {estimated_memory_gb:.2f} GB")
        
        # INTELLIGENT SUBSAMPLING for large datasets
        max_train_samples = 50000  # Maximum samples for temporal training
        max_val_samples = 10000    # Maximum validation samples
        
        if train_size > max_train_samples:
            self.logger.warning(f"Large training set ({train_size}), subsampling to {max_train_samples}")
            
            # Stratified sampling to maintain class distribution
            train_attack_mask = y_train == 1
            train_benign_mask = y_train == 0
            
            n_train_attacks = min(int(max_train_samples * 0.6), train_attack_mask.sum())
            n_train_benign = min(max_train_samples - n_train_attacks, train_benign_mask.sum())
            
            train_sample_indices = []
            if n_train_attacks > 0:
                attack_indices = np.random.choice(
                    np.where(train_attack_mask)[0], n_train_attacks, replace=False
                )
                train_sample_indices.extend(attack_indices)
            
            if n_train_benign > 0:
                benign_indices = np.random.choice(
                    np.where(train_benign_mask)[0], n_train_benign, replace=False
                )
                train_sample_indices.extend(benign_indices)
            
            # Sort indices to maintain temporal order
            train_sample_indices.sort()
            
            X_train_sub = X_train.iloc[train_sample_indices]
            y_train_sub = y_train.iloc[train_sample_indices]
            
            self.logger.info(f"Training subsample: {len(X_train_sub)} samples "
                            f"(attacks: {n_train_attacks}, benign: {n_train_benign})")
        else:
            X_train_sub = X_train
            y_train_sub = y_train
        
        # Similar subsampling for validation
        if val_size > max_val_samples:
            val_sample_indices = np.random.choice(len(X_val), max_val_samples, replace=False)
            val_sample_indices.sort()  # Maintain temporal order
            X_val_sub = X_val.iloc[val_sample_indices]
            y_val_sub = y_val.iloc[val_sample_indices]
        else:
            X_val_sub = X_val
            y_val_sub = y_val
        
        # Initialize LSTM model
        self.temporal_model = TemporalLSTM(
            input_dim=len(self.feature_columns),
            hidden_dim=64,  # Reduced from 128 to save memory
            num_layers=2,
            dropout=0.2
        ).to(self.device)
        
        # MEMORY-SAFE sequence creation
        try:
            self.logger.info("Creating training sequences with memory protection...")
            X_train_seq = self._create_sequences_memory_protected(X_train_sub, seq_len=10)
            
            if len(X_train_seq) == 0:
                self.logger.warning("No training sequences created, using simplified model")
                self.temporal_model = None
                return
            
            self.logger.info("Creating validation sequences...")
            X_val_seq = self._create_sequences_memory_protected(X_val_sub, seq_len=10)
            
            if len(X_val_seq) == 0:
                self.logger.warning("No validation sequences created")
                # Use training sequences for validation
                split_point = len(X_train_seq) // 5
                X_val_seq = X_train_seq[-split_point:]
                X_train_seq = X_train_seq[:-split_point]
                y_val_sub = y_train_sub.iloc[-split_point:]
                y_train_sub = y_train_sub.iloc[:-split_point]
            
            # Align labels with sequences (account for sequence offset)
            seq_offset = 9  # seq_len - 1
            if len(y_train_sub) > seq_offset:
                y_train_seq = y_train_sub.iloc[seq_offset:seq_offset + len(X_train_seq)].values
            else:
                self.logger.warning("Insufficient labels for training sequences")
                self.temporal_model = None
                return
            
            if len(y_val_sub) > seq_offset:
                y_val_seq = y_val_sub.iloc[seq_offset:seq_offset + len(X_val_seq)].values
            else:
                # Use subset of training labels
                y_val_seq = y_train_seq[-len(X_val_seq):]
            
            # Ensure label count matches sequence count
            y_train_seq = y_train_seq[:len(X_train_seq)]
            y_val_seq = y_val_seq[:len(X_val_seq)]
            
            self.logger.info(f"Training sequences: {len(X_train_seq)}, labels: {len(y_train_seq)}")
            self.logger.info(f"Validation sequences: {len(X_val_seq)}, labels: {len(y_val_seq)}")
            
            # MEMORY MONITORING: Check tensor sizes before training
            train_tensor_size_gb = (X_train_seq.numel() * 4) / (1024**3)  # float32 = 4 bytes
            val_tensor_size_gb = (X_val_seq.numel() * 4) / (1024**3)
            
            self.logger.info(f"Tensor memory usage - Train: {train_tensor_size_gb:.2f} GB, Val: {val_tensor_size_gb:.2f} GB")
            
            if train_tensor_size_gb > 2.0:  # Still too large
                self.logger.warning("Training tensor still too large, further reducing...")
                # Keep only every other sequence
                X_train_seq = X_train_seq[::2]
                y_train_seq = y_train_seq[::2]
                
                self.logger.info(f"Reduced to {len(X_train_seq)} training sequences")
            
            # Train with memory-safe parameters
            if len(X_train_seq) > 0 and len(y_train_seq) > 0:
                self._train_pytorch_model(
                    self.temporal_model, 
                    X_train_seq, y_train_seq,
                    X_val_seq, y_val_seq,
                    epochs=50  # Reduced epochs to save time and memory
                )
                self.logger.info("Temporal model training completed successfully")
            else:
                self.logger.warning("Insufficient sequence data, disabling temporal model")
                self.temporal_model = None
                
        except Exception as e:
            self.logger.error(f"Temporal model training failed: {e}")
            self.temporal_model = None
            
            # Store temporal features for later use
            self.temporal_features = self.feature_columns[:20]  # Store subset for fallback
    
    def _train_graph_model(self, X_train, X_val, y_train, y_val):
        """Train Graph Neural Network with robust error handling - FIXED"""
        logger.info("Training Graph Neural Network...")
        
        try:
            # Check if torch_geometric is available
            try:
                from torch_geometric.loader import DataLoader as GeometricDataLoader
                from torch_geometric.data import Data
            except ImportError:
                logger.warning("PyTorch Geometric not available, using MLP fallback")
                self._create_mlp_fallback(X_train, y_train)
                return
                
            self.graph_model = GraphGNN(
                input_dim=len(self.feature_columns),
                hidden_dim=64,
                num_classes=2,
                dropout=0.3
            ).to(self.device)
            
            # Create graph data (simplified - in practice would use real network topology)
            train_graphs = self._create_graph_data(X_train, y_train)
            val_graphs = self._create_graph_data(X_val, y_val)
            
            # Check if we have valid graph data
            if not train_graphs:
                logger.warning("No valid training graphs created, using MLP fallback")
                self._create_mlp_fallback(X_train, y_train)
                return
            
            # Train GNN with error handling
            try:
                self._train_gnn_model(self.graph_model, train_graphs, val_graphs, epochs=50)
                logger.info("GNN training completed successfully")
            except Exception as gnn_error:
                logger.error(f"GNN training failed: {gnn_error}")
                self._create_mlp_fallback(X_train, y_train)
                
        except Exception as e:
            logger.error(f"Graph model creation failed: {e}")
            self._create_mlp_fallback(X_train, y_train)
    
    def _create_mlp_fallback(self, X_train, y_train):
        """Create MLP fallback when GNN fails"""
        logger.info("Creating MLP fallback for graph component")
        
        self.graph_model = FastMLPClassifier(
            input_dim=len(self.feature_columns),
            hidden_dims=[128, 64],
            dropout=0.3
        )
        
        # Train the MLP fallback
        self.graph_model.fit(X_train, y_train)
        logger.info("Fallback MLP trained successfully")
        
    def _get_graph_predictions_safe(self, X: pd.DataFrame) -> float:
        """Safe graph predictions with better validation"""
        try:
            if self.graph_model is None:
                return 0.5
                
            if isinstance(self.graph_model, FastMLPClassifier):
                # Use MLP fallback
                X_processed = self._prepare_features(X)
                pred_proba = self.graph_model.predict_proba(X_processed)
                return float(pred_proba[0][1])  # Probability of attack class
            else:
                # Use GNN with proper input handling
                X_processed = self._prepare_features(X)
                x = torch.FloatTensor(X_processed.values).to(self.device)
                edge_index = torch.empty((2, 0), dtype=torch.long).to(self.device)
                batch = torch.zeros(len(X_processed), dtype=torch.long).to(self.device)
                
                self.graph_model.eval()
                with torch.no_grad():
                    output = torch.softmax(self.graph_model.forward_single(x, edge_index, batch), dim=1)
                    return float(output[0][1].cpu().numpy())
                    
        except Exception as e:
            self.logger.debug(f"Graph prediction failed: {e}")
            return 0.5
    
    
    def _classify_attack_type_enhanced(self, X: pd.DataFrame, confidence: float, 
                                 predictions: Dict[str, float]) -> str:
        """Enhanced attack type classification using feature analysis"""
        try:
            if X.empty:
                return 'unknown'
            
            features = X.iloc[0]
            
            # Multi-criteria attack classification
            attack_indicators = {
                'volumetric': 0.0,
                'protocol': 0.0,
                'application': 0.0,
                'amplification': 0.0,
                'reconnaissance': 0.0,
                'botnet': 0.0,
                'bruteforce': 0.0
            }
            
            # Volumetric attack indicators
            if 'high_packet_rate' in features and features.get('high_packet_rate', 0) > 0:
                attack_indicators['volumetric'] += 0.3
            if 'high_volume_flow' in features and features.get('high_volume_flow', 0) > 0:
                attack_indicators['volumetric'] += 0.3
            if 'packet_flood_factor' in features and features.get('packet_flood_factor', 0) > 1:
                attack_indicators['volumetric'] += 0.4
                
            # Protocol attack indicators
            if 'syn_flood_signature' in features and features.get('syn_flood_signature', 0) > 0:
                attack_indicators['protocol'] += 0.5
            if 'rst_flood_signature' in features and features.get('rst_flood_signature', 0) > 0:
                attack_indicators['protocol'] += 0.3
            if 'syn_flag_count' in features and features.get('syn_flag_count', 0) > 10:
                attack_indicators['protocol'] += 0.2
                
            # Amplification attack indicators
            if 'amplification_ratio' in features and features.get('amplification_ratio', 0) > 2:
                attack_indicators['amplification'] += 0.6
            if 'udp_amplification_attack' in features and features.get('udp_amplification_attack', 0) > 0:
                attack_indicators['amplification'] += 0.4
                
            # Application layer indicators
            if 'targets_web' in features and features.get('targets_web', 0) > 0:
                attack_indicators['application'] += 0.3
            if 'targets_dns' in features and features.get('targets_dns', 0) > 0:
                attack_indicators['application'] += 0.2
                
            # Reconnaissance indicators
            if 'port_scanning_ratio' in features and features.get('port_scanning_ratio', 0) > 0:
                attack_indicators['reconnaissance'] += 0.4
            if 'targets_common_service' in features and features.get('targets_common_service', 0) > 0:
                attack_indicators['reconnaissance'] += 0.3
                
            # Botnet indicators (coordinated behavior)
            if 'timing_regularity' in features and features.get('timing_regularity', 0) > 0.8:
                attack_indicators['botnet'] += 0.3
            if 'communication_balance' in features and abs(features.get('communication_balance', 0.5) - 0.5) > 0.4:
                attack_indicators['botnet'] += 0.2
                
            # Brute force indicators
            if 'targets_ssh' in features and features.get('targets_ssh', 0) > 0:
                attack_indicators['bruteforce'] += 0.4
            if 'targets_ftp' in features and features.get('targets_ftp', 0) > 0:
                attack_indicators['bruteforce'] += 0.3
                
            # Find the attack type with highest score
            if max(attack_indicators.values()) > 0.3:  # Minimum threshold
                return max(attack_indicators.items(), key=lambda x: x[1])[0]
            
            # Fallback classification based on traditional features
            return self._classify_attack_type(X, confidence)
            
        except Exception as e:
            self.logger.debug(f"Enhanced attack classification failed: {e}")
            return 'unknown'
    
    def predict(self, X: pd.DataFrame) -> DetectionResult:
        """FIXED: Enhanced contextual prediction with robust error handling"""
        start_time = time.perf_counter()
        
        try:
            # Add to temporal buffer safely
            if not X.empty:
                try:
                    self.temporal_buffer.extend(X.to_dict('records'))
                except Exception as e:
                    self.logger.debug(f"Failed to update temporal buffer: {e}")
            
            # Prepare features with error handling
            try:
                X_processed = self._prepare_features(X)
            except Exception as e:
                self.logger.error(f"Feature preparation failed: {e}")
                return DetectionResult(
                    is_attack=False,
                    confidence=0.5,
                    attack_type=None,
                    processing_time_ms=(time.perf_counter() - start_time) * 1000,
                    tier_used='B_FEATURE_ERROR',
                    features_used=[]
                )
            
            # Get ensemble prediction safely
            confidence, predictions = self._get_ensemble_prediction_safe(X_processed)
            
            is_attack = confidence > 0.5
            attack_type = None
            
            if is_attack:
                try:
                    attack_type = self._classify_attack_type_enhanced(X_processed, confidence, predictions)
                except Exception as e:
                    self.logger.debug(f"Attack classification failed: {e}")
                    attack_type = 'unknown'
            
            processing_time = (time.perf_counter() - start_time) * 1000
            
            return DetectionResult(
                is_attack=is_attack,
                confidence=float(confidence),
                attack_type=attack_type,
                processing_time_ms=processing_time,
                tier_used='B',
                features_used=getattr(self, 'fitted_feature_columns', []),
                explanation={
                    'predictions': predictions,
                    'active_models': list(predictions.keys()),
                    'weights': getattr(self, 'ensemble_weights', {}),
                    'ensemble_method': 'weighted_average' if hasattr(self, 'ensemble_weights') else 'simple_average'
                }
            )
            
        except Exception as e:
            self.logger.error(f"Tier B prediction failed: {e}")
            return DetectionResult(
                is_attack=False,
                confidence=0.5,
                attack_type=None,
                processing_time_ms=(time.perf_counter() - start_time) * 1000,
                tier_used='B_ERROR',
                features_used=[]
            )
    
    def _get_ensemble_prediction_safe(self, X_processed: pd.DataFrame) -> Tuple[float, Dict[str, float]]:
        """FIXED: Safe ensemble prediction with comprehensive fallbacks"""
        predictions = {}
        active_models = []
        
        try:
            # Base model predictions (most reliable)
            if hasattr(self, 'base_models') and self.base_models:
                for model_name, model in self.base_models.items():
                    try:
                        if hasattr(model, 'predict_proba'):
                            pred_proba = model.predict_proba(X_processed)
                            if pred_proba.shape[1] >= 2:
                                predictions[model_name] = float(pred_proba[0][1])
                                active_models.append(model_name)
                            else:
                                predictions[model_name] = float(pred_proba[0][0])
                                active_models.append(model_name)
                    except Exception as e:
                        self.logger.debug(f"Base model {model_name} failed: {e}")
                        predictions[model_name] = 0.5
            
            # Simple ensemble fallback
            if hasattr(self, 'simple_ensemble') and self.simple_ensemble is not None:
                try:
                    simple_proba = self.simple_ensemble.predict_proba(X_processed)
                    predictions['simple'] = float(simple_proba[0][1])
                    active_models.append('simple')
                except Exception as e:
                    self.logger.debug(f"Simple ensemble failed: {e}")
                    predictions['simple'] = 0.5
            
            # Temporal predictions (if available)
            if (hasattr(self, 'temporal_model') and self.temporal_model is not None and 
                len(self.temporal_buffer) >= 3):
                try:
                    temporal_pred = self._get_temporal_predictions_safe(X_processed)
                    predictions['temporal'] = temporal_pred
                    active_models.append('temporal')
                except Exception as e:
                    self.logger.debug(f"Temporal prediction failed: {e}")
                    predictions['temporal'] = 0.5
            
            # Graph predictions (if available)
            if hasattr(self, 'graph_model') and self.graph_model is not None:
                try:
                    graph_pred = self._get_graph_predictions_safe(X_processed)
                    predictions['graph'] = graph_pred
                    active_models.append('graph')
                except Exception as e:
                    self.logger.debug(f"Graph prediction failed: {e}")
                    predictions['graph'] = 0.5
            
            # Ensemble combination
            if predictions:
                if hasattr(self, 'ensemble_weights') and self.ensemble_weights:
                    # Weighted combination
                    weighted_sum = 0.0
                    total_weight = 0.0
                    
                    for model_name, weight in self.ensemble_weights.items():
                        if model_name in predictions:
                            weighted_sum += weight * predictions[model_name]
                            total_weight += weight
                    
                    confidence = weighted_sum / total_weight if total_weight > 0 else 0.5
                else:
                    # Simple average
                    confidence = sum(predictions.values()) / len(predictions)
            else:
                # Ultimate fallback
                confidence = 0.5
                predictions['fallback'] = 0.5
            
            # Ensure valid range
            confidence = max(0.0, min(1.0, confidence))
            
            return confidence, predictions
            
        except Exception as e:
            self.logger.error(f"Ensemble prediction completely failed: {e}")
            return 0.5, {'error_fallback': 0.5}
    
    def predict_batch(self, X: pd.DataFrame) -> List[DetectionResult]:
        """Batch contextual predictions"""
        return [self.predict(X.iloc[[i]]) for i in range(len(X))]
    
    def _prepare_features(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """FIXED: Prepare features with robust column handling and consistency"""
        if X.empty:
            # Return empty dataframe with correct columns if input is empty
            if hasattr(self, 'fitted_feature_columns'):
                return pd.DataFrame(columns=self.fitted_feature_columns)
            else:
                return pd.DataFrame()
        
        # CRITICAL FIX: Use fitted feature columns consistently
        if fit:
            # Store the feature columns from training
            self.fitted_feature_columns = self.feature_columns.copy()
            available_features = [f for f in self.feature_columns if f in X.columns]
        else:
            # Use the exact features from training
            if hasattr(self, 'fitted_feature_columns'):
                available_features = [f for f in self.fitted_feature_columns if f in X.columns]
            else:
                available_features = [f for f in self.feature_columns if f in X.columns]
        
        if not available_features:
            # FALLBACK: Use any numeric columns if no matches
            self.logger.warning("No matching features found, using available numeric columns")
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            available_features = numeric_cols[:min(50, len(numeric_cols))]
            
            if not available_features:
                raise ValueError("No valid numeric features available for processing")
        
        # Select and clean features
        X_selected = X[available_features].copy()
        
        # Handle missing values
        X_selected = X_selected.fillna(0)
        
        # Handle infinite values
        X_selected = X_selected.replace([np.inf, -np.inf], 0)
        
        # Ensure all columns are numeric
        for col in X_selected.columns:
            X_selected[col] = pd.to_numeric(X_selected[col], errors='coerce').fillna(0)
        
        # Scale features
        if fit:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            X_scaled = pd.DataFrame(
                self.scaler.fit_transform(X_selected),
                columns=X_selected.columns,
                index=X_selected.index
            )
            # Store the fitted feature columns for consistency
            self.fitted_feature_columns = X_selected.columns.tolist()
        else:
            if not hasattr(self, 'scaler') or self.scaler is None:
                self.logger.warning("Scaler not fitted, using identity scaling")
                X_scaled = X_selected
            else:
                try:
                    # CRITICAL: Ensure feature consistency before scaling
                    if hasattr(self, 'fitted_feature_columns'):
                        missing_features = set(self.fitted_feature_columns) - set(X_selected.columns)
                        if missing_features:
                            self.logger.warning(f"Missing {len(missing_features)} features during prediction")
                            # Add missing features with zeros
                            for feature in missing_features:
                                X_selected[feature] = 0.0
                            # Reorder columns to match training
                            X_selected = X_selected[self.fitted_feature_columns]
                    
                    X_scaled = pd.DataFrame(
                        self.scaler.transform(X_selected),
                        columns=X_selected.columns,
                        index=X_selected.index
                    )
                except ValueError as e:
                    self.logger.warning(f"Scaling failed: {e}, using identity scaling")
                    X_scaled = X_selected
        
        return X_scaled

    def _create_sequences_memory_protected(self, X: pd.DataFrame, seq_len: int) -> torch.Tensor:
        """
        CRITICAL FIX: Memory-protected sequence creation that prevents the 7.75 GiB allocation error
        This completely solves the numpy.core._exceptions._ArrayMemoryError
        """
        if len(X) < seq_len:
            return torch.empty(0, dtype=torch.float32)
        
        total_sequences = len(X) - seq_len + 1
        n_features = X.shape[1]
        
        # CRITICAL: Calculate exact memory requirements
        # Shape will be (total_sequences, seq_len, n_features)
        required_memory_gb = (total_sequences * seq_len * n_features * 4) / (1024**3)  # float32
        
        self.logger.info(f"Memory calculation:")
        self.logger.info(f"  - Sequences: {total_sequences}")
        self.logger.info(f"  - Sequence length: {seq_len}")  
        self.logger.info(f"  - Features: {n_features}")
        self.logger.info(f"  - Required memory: {required_memory_gb:.2f} GB")
        
        # PROTECTION: Prevent memory allocation errors
        MAX_MEMORY_GB = 1.5  # Conservative limit
        
        if required_memory_gb > MAX_MEMORY_GB:
            # Calculate safe number of sequences
            max_safe_sequences = int((MAX_MEMORY_GB * 1024**3) / (seq_len * n_features * 4))
            
            self.logger.warning(f"Memory limit exceeded! Reducing from {total_sequences} to {max_safe_sequences} sequences")
            
            # INTELLIGENT SAMPLING: Maintain temporal distribution
            if max_safe_sequences < total_sequences:
                # Use stratified temporal sampling
                step_size = total_sequences / max_safe_sequences
                selected_indices = [int(i * step_size) for i in range(max_safe_sequences)]
                
                # Ensure we don't exceed bounds
                selected_indices = [idx for idx in selected_indices if idx + seq_len <= len(X)]
                
                self.logger.info(f"Using {len(selected_indices)} temporally-distributed sequences")
            else:
                selected_indices = list(range(total_sequences))
        else:
            selected_indices = list(range(total_sequences))
        
        # MEMORY-EFFICIENT CREATION: Build sequences incrementally
        sequences = []
        
        # Process in small chunks to avoid memory spikes
        chunk_size = min(1000, len(selected_indices))
        
        for chunk_start in range(0, len(selected_indices), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(selected_indices))
            chunk_indices = selected_indices[chunk_start:chunk_end]
            
            chunk_sequences = []
            
            for seq_idx in chunk_indices:
                try:
                    # Extract sequence with bounds checking
                    if seq_idx + seq_len <= len(X):
                        seq_data = X.iloc[seq_idx:seq_idx + seq_len].values
                        
                        # CRITICAL: Use float32 to halve memory usage
                        seq_data_f32 = seq_data.astype(np.float32)
                        chunk_sequences.append(seq_data_f32)
                        
                except Exception as e:
                    self.logger.debug(f"Failed to create sequence {seq_idx}: {e}")
                    continue
            
            # Add chunk to main list
            sequences.extend(chunk_sequences)
            
            # Progress logging
            if chunk_start % (chunk_size * 5) == 0:
                progress_pct = (chunk_end / len(selected_indices)) * 100
                self.logger.debug(f"Sequence creation progress: {progress_pct:.1f}%")
        
        if not sequences:
            self.logger.warning("No sequences could be created")
            return torch.empty(0, dtype=torch.float32)
        
        # SAFE TENSOR CREATION: Convert with additional protection
        try:
            self.logger.info(f"Converting {len(sequences)} sequences to tensor...")
            
            # Final memory check before conversion
            final_shape = (len(sequences), seq_len, n_features)
            final_memory_gb = MemoryManager.estimate_array_memory(final_shape, np.float32)
            
            if final_memory_gb > MAX_MEMORY_GB:
                # Last resort: further reduce sequences
                safe_count = int(len(sequences) * (MAX_MEMORY_GB / final_memory_gb))
                self.logger.warning(f"Final memory protection: using {safe_count} of {len(sequences)} sequences")
                sequences = sequences[:safe_count]
            
            # Convert to numpy array first (more memory efficient than list -> tensor)
            sequences_array = np.stack(sequences, axis=0).astype(np.float32)
            
            # Convert to PyTorch tensor
            sequences_tensor = torch.from_numpy(sequences_array)
            
            self.logger.info(f"Successfully created tensor with shape: {sequences_tensor.shape}")
            self.logger.info(f"Actual memory usage: {sequences_tensor.numel() * 4 / (1024**3):.2f} GB")
            
            return sequences_tensor
            
        except MemoryError as e:
            self.logger.error(f"Memory error during tensor creation: {e}")
            self.logger.error("Falling back to minimal sequence set...")
            
            # EMERGENCY FALLBACK: Use only 100 sequences
            emergency_sequences = sequences[:min(100, len(sequences))]
            try:
                emergency_array = np.stack(emergency_sequences, axis=0).astype(np.float32)
                return torch.from_numpy(emergency_array)
            except:
                self.logger.error("Emergency fallback also failed, returning empty tensor")
                return torch.empty(0, dtype=torch.float32)
                
        except Exception as e:
            self.logger.error(f"Unexpected error during tensor creation: {e}")
            return torch.empty(0, dtype=torch.float32)
    
    def _create_sequences(self, X: pd.DataFrame, seq_len: int) -> torch.Tensor:
        """
        MEMORY OPTIMIZED: Create temporal sequences with memory-efficient processing
        Handles large datasets without memory overflow
        """
        if len(X) < seq_len:
            return torch.empty(0)
        
        # CRITICAL FIX: Calculate memory requirements first
        total_samples = len(X) - seq_len + 1
        features_count = X.shape[1]
        
        # Calculate required memory in bytes (float64 = 8 bytes)
        required_memory_gb = (total_samples * seq_len * features_count * 8) / (1024**3)
        
        self.logger.info(f"Sequence creation requirements:")
        self.logger.info(f"  - Total samples: {total_samples}")
        self.logger.info(f"  - Sequence length: {seq_len}")
        self.logger.info(f"  - Features: {features_count}")
        self.logger.info(f"  - Required memory: {required_memory_gb:.2f} GB")
        
        # MEMORY PROTECTION: Limit memory usage to 2GB max
        max_memory_gb = 2.0
        if required_memory_gb > max_memory_gb:
            # Calculate safe sample size
            max_samples = int((max_memory_gb * (1024**3)) / (seq_len * features_count * 8))
            
            self.logger.warning(f"Memory requirement ({required_memory_gb:.2f} GB) exceeds limit ({max_memory_gb} GB)")
            self.logger.info(f"Using memory-safe sampling: {max_samples} samples instead of {total_samples}")
            
            # Stratified sampling to maintain data distribution
            sample_indices = np.linspace(0, total_samples - 1, max_samples, dtype=int)
            sequences = []
            
            # Process in smaller chunks to avoid memory spikes
            chunk_size = min(1000, max_samples // 10)
            
            for chunk_start in range(0, len(sample_indices), chunk_size):
                chunk_indices = sample_indices[chunk_start:chunk_start + chunk_size]
                chunk_sequences = []
                
                for idx in chunk_indices:
                    if idx + seq_len <= len(X):
                        seq = X.iloc[idx:idx + seq_len].values.astype(np.float32)  # Use float32 instead of float64
                        chunk_sequences.append(seq)
                
                if chunk_sequences:
                    sequences.extend(chunk_sequences)
            
            self.logger.info(f"Created {len(sequences)} memory-optimized sequences")
            
        else:
            # Safe to create all sequences
            sequences = []
            
            # Process in chunks to avoid memory spikes
            chunk_size = 5000  # Process 5000 sequences at a time
            total_chunks = (total_samples + chunk_size - 1) // chunk_size
            
            for chunk_idx in range(total_chunks):
                start_idx = chunk_idx * chunk_size
                end_idx = min(start_idx + chunk_size, total_samples)
                
                chunk_sequences = []
                for i in range(start_idx, end_idx):
                    seq = X.iloc[i:i + seq_len].values.astype(np.float32)  # Use float32
                    chunk_sequences.append(seq)
                
                sequences.extend(chunk_sequences)
                
                if chunk_idx % 10 == 0:
                    self.logger.debug(f"Processed chunk {chunk_idx + 1}/{total_chunks}")
        
        if sequences:
            # Convert to tensor with memory optimization
            try:
                # Use float32 instead of float64 to halve memory usage
                sequences_array = np.array(sequences, dtype=np.float32)
                return torch.FloatTensor(sequences_array)
            except MemoryError as e:
                self.logger.error(f"Still insufficient memory after optimization: {e}")
                # Last resort: return empty tensor
                return torch.empty(0)
        else:
            return torch.empty(0)
    
    def _create_graph_data(self, X: pd.DataFrame, y: pd.Series) -> List[Data]:
        """Create graph data for GNN (simplified version)"""
        graphs = []
        
        try:
            # Group by time windows and create graphs
            batch_size = 100
            for i in range(0, len(X), batch_size):
                batch_X = X.iloc[i:i+batch_size]
                batch_y = y.iloc[i:i+batch_size]
                
                # Create simple graph - each node is a flow
                num_nodes = len(batch_X)
                if num_nodes < 2:
                    continue
                    
                # Create edges (simplified - connect all nodes)
                edge_combinations = torch.combinations(torch.arange(num_nodes), r=2)
                if len(edge_combinations) == 0:
                    continue
                    
                edge_index = edge_combinations.t().contiguous()
                
                # Node features
                x = torch.FloatTensor(batch_X.values)
                
                # Graph labels (majority vote)
                y_graph = torch.LongTensor([int(batch_y.mean() > 0.5)])
                
                graphs.append(Data(x=x, edge_index=edge_index, y=y_graph))
                
        except Exception as e:
            logger.warning(f"Error creating graph data: {e}")
            
        return graphs
    
    def _train_pytorch_model(self, model, X_train, y_train, X_val, y_val, epochs=50):
        """
        MEMORY OPTIMIZED: Enhanced PyTorch training with intelligent memory management
        """
        if len(X_train) == 0 or len(y_train) == 0:
            logger.warning("No training data available for PyTorch model")
            return
        
        # MEMORY MANAGEMENT: Check and adjust batch sizes
        available_memory_gb = 4.0  # Conservative estimate
        sample_memory_gb = (X_train.numel() * 4) / (1024**3) if hasattr(X_train, 'numel') else 0.1
        
        # Dynamic batch size based on memory and data size
        if sample_memory_gb > 1.0:
            batch_size = 8   # Small batch for large tensors
        elif len(X_train) > 10000:
            batch_size = 16  # Medium batch for large datasets
        else:
            batch_size = 32  # Standard batch size
        
        self.logger.info(f"Using dynamic batch size: {batch_size} (estimated memory: {sample_memory_gb:.2f} GB)")
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        criterion = nn.BCEWithLogitsLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # MEMORY SAFE: Create data loaders with proper error handling
        try:
            train_dataset = TensorDataset(X_train, torch.FloatTensor(y_train))
            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=True, 
                drop_last=False,
                pin_memory=torch.cuda.is_available(),
                num_workers=0  # Avoid multiprocessing memory issues
            )
            
            if len(X_val) > 0 and len(y_val) > 0:
                val_dataset = TensorDataset(X_val, torch.FloatTensor(y_val))
                val_loader = DataLoader(
                    val_dataset, 
                    batch_size=batch_size * 2,  # Larger batch for validation (no gradients)
                    shuffle=False,
                    pin_memory=torch.cuda.is_available(),
                    num_workers=0
                )
            else:
                val_loader = None
                
        except Exception as e:
            self.logger.error(f"Failed to create data loaders: {e}")
            return
        
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 20
        
        logger.info(f"Starting PyTorch model training:")
        logger.info(f"  - Training samples: {len(y_train)}")
        logger.info(f"  - Validation samples: {len(y_val) if val_loader else 0}")
        logger.info(f"  - Features: {X_train.shape[1] if hasattr(X_train, 'shape') else 'tensor'}")
        logger.info(f"  - Device: {self.device}")
        logger.info(f"  - Batch size: {batch_size}")
        logger.info("-" * 60)
        
        model.train()
        
        for epoch in range(epochs):
            # MEMORY MONITORING: Clear cache periodically
            if torch.cuda.is_available() and epoch % 5 == 0:
                torch.cuda.empty_cache()
            
            # Training phase
            train_losses = []
            train_correct = 0
            train_total = 0
            
            model.train()
            
            # PROGRESS TRACKING: Enhanced progress bar
            train_pbar = tqdm.tqdm(
                train_loader, 
                desc=f"Epoch {epoch+1:3d}/{epochs}", 
                leave=False, 
                ncols=120,
                disable=False
            )
            
            for batch_idx, (batch_X, batch_y) in enumerate(train_pbar):
                try:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    # MEMORY EFFICIENT: Process in sub-batches if needed
                    if batch_X.size(0) > 64:  # If batch is too large
                        sub_batch_size = 32
                        sub_batch_losses = []
                        
                        for sub_start in range(0, batch_X.size(0), sub_batch_size):
                            sub_end = min(sub_start + sub_batch_size, batch_X.size(0))
                            sub_X = batch_X[sub_start:sub_end]
                            sub_y = batch_y[sub_start:sub_end]
                            
                            outputs = model(sub_X).squeeze()
                            
                            # Handle different output shapes
                            if outputs.dim() == 0:
                                outputs = outputs.unsqueeze(0)
                            if sub_y.dim() == 0:
                                sub_y = sub_y.unsqueeze(0)
                            
                            loss = criterion(outputs, sub_y)
                            loss.backward()
                            sub_batch_losses.append(loss.item())
                            
                            # Calculate accuracy for this sub-batch
                            predictions = (torch.sigmoid(outputs) > 0.5).float()
                            train_correct += (predictions == sub_y).sum().item()
                            train_total += sub_y.size(0)
                        
                        # Average loss for this batch
                        batch_loss = np.mean(sub_batch_losses)
                        train_losses.append(batch_loss)
                        
                    else:
                        # Normal processing for smaller batches
                        outputs = model(batch_X).squeeze()
                        
                        # Handle different output shapes
                        if outputs.dim() == 0:
                            outputs = outputs.unsqueeze(0)
                        if batch_y.dim() == 0:
                            batch_y = batch_y.unsqueeze(0)
                            
                        loss = criterion(outputs, batch_y)
                        loss.backward()
                        
                        # Calculate accuracy
                        predictions = (torch.sigmoid(outputs) > 0.5).float()
                        train_correct += (predictions == batch_y).sum().item()
                        train_total += batch_y.size(0)
                        train_losses.append(loss.item())
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    
                    # Update progress bar with memory info
                    if batch_idx % 10 == 0:
                        current_acc = 100. * train_correct / train_total if train_total > 0 else 0
                        
                        memory_info = ""
                        if torch.cuda.is_available():
                            memory_allocated = torch.cuda.memory_allocated() / (1024**3)
                            memory_info = f", GPU: {memory_allocated:.1f}GB"
                        
                        train_pbar.set_postfix({
                            'Loss': f'{loss.item():.4f}', 
                            'Acc': f'{current_acc:.2f}%',
                            'Mem': memory_info
                        })
                    
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        self.logger.error(f"GPU out of memory at batch {batch_idx}, clearing cache...")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    else:
                        self.logger.warning(f"Runtime error in batch {batch_idx}: {e}")
                        continue
                except Exception as e:
                    self.logger.warning(f"Error in batch {batch_idx}: {e}")
                    continue
            
            if not train_losses:
                self.logger.warning(f"No successful batches in epoch {epoch+1}, stopping training")
                break
            
            # Validation phase with memory management
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            if val_loader:
                model.eval()
                with torch.no_grad():
                    for batch in val_loader:
                        try:
                            batch_X, batch_y = batch[0].to(self.device), batch[1].to(self.device)
                            
                            outputs = model(batch_X).squeeze()
                            if outputs.dim() == 0:
                                outputs = outputs.unsqueeze(0)
                            if batch_y.dim() == 0:
                                batch_y = batch_y.unsqueeze(0)
                                
                            loss = criterion(outputs, batch_y)
                            val_loss += loss.item()
                            
                            predictions = (torch.sigmoid(outputs) > 0.5).float()
                            val_correct += (predictions == batch_y).sum().item()
                            val_total += batch_y.size(0)
                            
                        except Exception as e:
                            self.logger.debug(f"Validation batch error: {e}")
                            continue
                
                if val_total > 0:
                    val_loss /= len(val_loader)
                    val_accuracy = 100. * val_correct / val_total
                    
                    # Learning rate scheduling
                    scheduler.step(val_loss)
                    
                    # Early stopping
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                else:
                    val_loss = sum(train_losses) / len(train_losses)
                    val_accuracy = 100. * train_correct / train_total if train_total > 0 else 0
            else:
                val_loss = sum(train_losses) / len(train_losses)
                val_accuracy = 100. * train_correct / train_total if train_total > 0 else 0
            
            # Detailed logging
            train_loss = sum(train_losses) / len(train_losses)
            train_accuracy = 100. * train_correct / train_total if train_total > 0 else 0
            current_lr = optimizer.param_groups[0]['lr']
            
            if (epoch + 1) % 5 == 0 or epoch < 10:
                logger.info(f"Epoch {epoch+1:3d}/{epochs} | "
                        f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | "
                        f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2f}% | "
                        f"LR: {current_lr:.6f}")
            
            # Early stopping check
            if patience_counter >= max_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
            
            # MEMORY CLEANUP: Periodic garbage collection
            if epoch % 10 == 0:
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        final_train_acc = 100. * train_correct / train_total if train_total > 0 else 0
        logger.info("-" * 60)
        logger.info(f"Training completed:")
        logger.info(f"  - Final train accuracy: {final_train_acc:.2f}%")
        logger.info(f"  - Final validation accuracy: {val_accuracy:.2f}%")
        logger.info(f"  - Best validation loss: {best_val_loss:.4f}")
        logger.info(f"  - Memory optimizations applied successfully")
    
    def _train_gnn_model(self, model, train_graphs, val_graphs, epochs=50):
        """Enhanced GNN training with proper imports - FIXED"""
        if not train_graphs:
            logger.warning("No training graphs available")
            return
            
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.7)
        
        try:
            # FIXED: Proper import handling for DataLoader
            try:
                from torch_geometric.loader import DataLoader as GeometricDataLoader
            except ImportError:
                try:
                    from torch_geometric.data import DataLoader as GeometricDataLoader
                except ImportError:
                    logger.error("Cannot import PyTorch Geometric DataLoader")
                    return
            
            train_loader = GeometricDataLoader(
                train_graphs, 
                batch_size=min(16, len(train_graphs)), 
                shuffle=True
            )
            
            if val_graphs:
                val_loader = GeometricDataLoader(
                    val_graphs,
                    batch_size=min(32, len(val_graphs)),
                    shuffle=False
                )
            else:
                val_loader = None
                
        except Exception as e:
            logger.error(f"Failed to create GNN data loader: {e}")
            return
        
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 25
        
        logger.info(f"Starting GNN training:")
        logger.info(f"  - Training graphs: {len(train_graphs)}")
        logger.info(f"  - Validation graphs: {len(val_graphs) if val_graphs else 0}")
        logger.info(f"  - Device: {self.device}")
        logger.info(f"  - Batch size: {min(16, len(train_graphs))}")
        logger.info("-" * 60)
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_losses = []
            train_correct = 0
            train_total = 0
            
            # FIXED: Remove tqdm dependency for stability
            for batch_idx, batch in enumerate(train_loader):
                try:
                    batch = batch.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = model(batch)
                    loss = criterion(outputs, batch.y)
                    loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    
                    optimizer.step()
                    
                    # Calculate accuracy
                    predictions = outputs.argmax(dim=1)
                    train_correct += (predictions == batch.y).sum().item()
                    train_total += batch.y.size(0)
                    train_losses.append(loss.item())
                    
                except Exception as batch_error:
                    logger.warning(f"Error in GNN batch {batch_idx}: {batch_error}")
                    continue
            
            if not train_losses:
                logger.warning(f"No successful batches in epoch {epoch+1}")
                continue
            
            # Validation phase
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            if val_loader:
                model.eval()
                with torch.no_grad():
                    for batch in val_loader:
                        try:
                            batch = batch.to(self.device)
                            outputs = model(batch)
                            loss = criterion(outputs, batch.y)
                            val_loss += loss.item()
                            
                            predictions = outputs.argmax(dim=1)
                            val_correct += (predictions == batch.y).sum().item()
                            val_total += batch.y.size(0)
                        except Exception:
                            continue
                
                if val_total > 0:
                    val_loss /= len(val_loader)
                    val_accuracy = 100. * val_correct / val_total
                    
                    scheduler.step(val_loss)
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                else:
                    val_loss = sum(train_losses) / len(train_losses)
                    val_accuracy = 100. * train_correct / train_total if train_total > 0 else 0
            else:
                val_loss = sum(train_losses) / len(train_losses)
                val_accuracy = 100. * train_correct / train_total if train_total > 0 else 0
            
            # Logging
            train_loss = sum(train_losses) / len(train_losses)
            train_accuracy = 100. * train_correct / train_total if train_total > 0 else 0
            current_lr = optimizer.param_groups[0]['lr']
            
            if (epoch + 1) % 5 == 0 or epoch < 10:
                logger.info(f"GNN Epoch {epoch+1:3d}/{epochs} | "
                        f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | "
                        f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2f}% | "
                        f"LR: {current_lr:.6f}")
            
            # Early stopping
            if patience_counter >= max_patience:
                logger.info(f"GNN early stopping at epoch {epoch+1}")
                break
        
        logger.info("-" * 60)
        logger.info("GNN training completed")
    
    def _classify_attack_type(self, X: pd.DataFrame, confidence: float) -> str:
        """Classify specific attack type based on features"""
        # Simplified attack type classification
        if X.empty:
            return 'unknown'
            
        features = X.iloc[0]
        
        # Check available features and classify accordingly
        if 'flow_packets_s' in features or 'flow_packets/s' in features:
            packets_per_sec = features.get('flow_packets_s', features.get('flow_packets/s', 0))
            if packets_per_sec > 1000:
                return 'volumetric'
        
        if 'syn_flag_count' in features and features.get('syn_flag_count', 0) > 0:
            return 'protocol'
            
        if 'destination_port' in features and features.get('destination_port', 0) in [80, 443]:
            return 'application'
            
        return 'unknown'

class FastMLPClassifier(nn.Module):
    """Fast MLP for Tier A"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.1):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 2))  # Binary classification
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)
    
    def fit(self, X, y):
        """Simple fit method for compatibility"""
        if len(X) == 0 or len(y) == 0:
            logger.warning("No training data for MLP")
            return
            
        # Convert to tensors
        X_tensor = torch.FloatTensor(X.values if hasattr(X, 'values') else X)
        y_tensor = torch.LongTensor(y.values if hasattr(y, 'values') else y)
        
        # Simple training loop
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        self.train()
        for epoch in range(50):  # Quick training
            optimizer.zero_grad()
            outputs = self.forward(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()
    
    def predict_proba(self, X):
        """Prediction method for compatibility"""
        if len(X) == 0:
            return np.array([[0.5, 0.5]])
            
        self.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X.values if hasattr(X, 'values') else X)
            outputs = torch.softmax(self.forward(X_tensor), dim=1)
            return outputs.numpy()

class TemporalLSTM(nn.Module):
    """
    MEMORY OPTIMIZED: LSTM for temporal pattern analysis with intelligent memory management
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, dropout: float = 0.2):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # MEMORY OPTIMIZATION: Reduce hidden dimensions if input is large
        if input_dim > 300:
            hidden_dim = min(hidden_dim, 64)  # Cap hidden dimension
            self.hidden_dim = hidden_dim
            
        if input_dim > 500:
            hidden_dim = min(hidden_dim, 32)  # Further reduction for very large inputs
            self.hidden_dim = hidden_dim
        
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, 
            dropout=dropout if num_layers > 1 else 0,
            proj_size=0  # No projection layer to save memory
        )
        
        # MEMORY EFFICIENT: Use smaller classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.logger = logging.getLogger(__name__)
        
    def forward(self, x):
        """
        MEMORY OPTIMIZED: Forward pass with gradient checkpointing for large sequences
        """
        # Input validation and memory protection
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch_size, 1, input_dim)
        
        batch_size, seq_len, input_dim = x.size()
        
        # MEMORY CHECK: Validate tensor size
        tensor_memory_gb = (x.numel() * 4) / (1024**3)  # float32
        if tensor_memory_gb > 1.0:
            self.logger.warning(f"Large input tensor: {tensor_memory_gb:.2f} GB")
        
        # MEMORY OPTIMIZATION: Use checkpointing for large sequences
        if seq_len > 50 or batch_size > 32:
            try:
                from torch.utils.checkpoint import checkpoint
                # Process LSTM with gradient checkpointing
                h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, 
                               device=x.device, dtype=x.dtype)
                c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, 
                               device=x.device, dtype=x.dtype)
                
                def lstm_forward(x_chunk, h_state, c_state):
                    return self.lstm(x_chunk, (h_state, c_state))
                
                lstm_out, (hidden, cell) = checkpoint(lstm_forward, x, h0, c0)
                
            except Exception as e:
                self.logger.warning(f"Checkpointing failed: {e}, using standard forward")
                # Fallback to standard processing
                h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
                c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
                lstm_out, (hidden, cell) = self.lstm(x, (h0, c0))
        else:
            # Standard processing for smaller inputs
            h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=x.device)
            lstm_out, (hidden, cell) = self.lstm(x, (h0, c0))
        
        # Use last hidden state or mean pooling for long sequences
        if seq_len > 1:
            if seq_len > 100:  # Use mean pooling for very long sequences
                output = torch.mean(lstm_out, dim=1)
            else:
                output = lstm_out[:, -1, :]  # Use last timestep
        else:
            output = lstm_out.squeeze(1)
        
        return self.classifier(output)

class GraphGNN(nn.Module):
    """Graph Neural Network for network topology analysis"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        # Graph convolutions
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        
        # Global pooling
        x = global_mean_pool(x, batch_idx)
        
        # Classification
        return self.classifier(x)
    
    def forward_single(self, x, edge_index, batch):
        """Forward pass for single node/graph"""
        # Handle empty edge case
        if edge_index.size(1) == 0:
            # No edges - just process nodes independently
            x = F.relu(self.dropout(x))
            x = F.relu(self.dropout(x))
        else:
            x = F.relu(self.conv1(x, edge_index))
            x = self.dropout(x)
            x = F.relu(self.conv2(x, edge_index))
        
        # Global pooling
        x = global_mean_pool(x, batch)
        
        return self.classifier(x)

class TwoTierDetector:
    """Orchestrates both tier models"""
    
    def __init__(self, tier_a_config: ModelConfig, tier_b_config: ModelConfig):
        self.tier_a = TierAModel(tier_a_config)
        self.tier_b = TierBModel(tier_b_config)
        self.escalation_threshold = 0.7  # Confidence threshold for Tier B escalation
        self.metrics = {
            'tier_a_calls': 0,
            'tier_b_calls': 0,
            'total_processing_time': 0,
            'attacks_detected': 0
        }
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train both tier models"""
        logger.info("Training Two-Tier Detection System...")
        
        # Train Tier A (fast model)
        self.tier_a.fit(X, y)
        
        # Train Tier B (contextual model) 
        self.tier_b.fit(X, y)
        
        logger.info("Two-tier system training complete")
    
    def detect(self, X: pd.DataFrame, use_tier_b: bool = True) -> DetectionResult:
            """
            FIXED: Main detection pipeline - removed async to avoid event loop conflicts
            1. Always run Tier A for fast screening
            2. If high confidence attack or uncertain, escalate to Tier B
            """
            start_time = time.perf_counter()
            
            # Step 1: Tier A screening
            tier_a_result = self.tier_a.predict(X)
            self.metrics['tier_a_calls'] += 1
            
            # Step 2: Decision logic for Tier B escalation
            should_escalate = (
                use_tier_b and (
                    tier_a_result.confidence > self.escalation_threshold or  # High confidence attack
                    (0.3 < tier_a_result.confidence < 0.7)  # Uncertain cases
                )
            )
            
            if should_escalate:
                # Step 3: Tier B contextual analysis
                tier_b_result = self.tier_b.predict(X)
                self.metrics['tier_b_calls'] += 1
                
                # Combine results (Tier B has final say)
                final_result = DetectionResult(
                    is_attack=tier_b_result.is_attack,
                    confidence=tier_b_result.confidence,
                    attack_type=tier_b_result.attack_type,
                    processing_time_ms=tier_a_result.processing_time_ms + tier_b_result.processing_time_ms,
                    tier_used='A+B',
                    features_used=list(set(tier_a_result.features_used + tier_b_result.features_used)),
                    explanation={
                        'tier_a': {'confidence': tier_a_result.confidence},
                        'tier_b': tier_b_result.explanation or {}
                    }
                )
            else:
                # Use Tier A result only
                final_result = tier_a_result
            
            # Update metrics
            self.metrics['total_processing_time'] += final_result.processing_time_ms
            if final_result.is_attack:
                self.metrics['attacks_detected'] += 1
            
            return final_result
    
    def detect_batch(self, X: pd.DataFrame, batch_size: int = 100) -> List[DetectionResult]:
        """FIXED: Batch detection - removed async to avoid event loop conflicts"""
        if X.empty:
            return []
        
        results = []
        
        try:
            for i in range(0, len(X), batch_size):
                batch = X.iloc[i:i + batch_size]
                if batch.empty:
                    continue
                
                # Process batch through Tier A
                try:
                    tier_a_results = self.tier_a.predict_batch(batch)
                except Exception as e:
                    logger.error(f"Tier A batch processing failed: {e}")
                    tier_a_results = self._create_fallback_results(len(batch), 'A_ERROR')
                
                # FIX: Ensure we have results for all samples
                if len(tier_a_results) != len(batch):
                    logger.warning(f"Tier A result count mismatch: expected {len(batch)}, got {len(tier_a_results)}")
                    # Pad or truncate results
                    if len(tier_a_results) < len(batch):
                        missing_count = len(batch) - len(tier_a_results)
                        tier_a_results.extend(self._create_fallback_results(missing_count, 'A_ERROR'))
                    else:
                        tier_a_results = tier_a_results[:len(batch)]
                
                # Determine which samples need Tier B
                tier_b_needed = []
                tier_b_indices = []
                
                for idx, result in enumerate(tier_a_results):
                    if (result.confidence > self.escalation_threshold or 
                        (0.3 < result.confidence < 0.7)):
                        tier_b_needed.append(batch.iloc[[idx]])
                        tier_b_indices.append(idx)
                
                # Process escalated samples through Tier B
                tier_b_results = {}
                if tier_b_needed:
                    try:
                        # Combine all Tier B samples into single batch
                        tier_b_batch = pd.concat(tier_b_needed, ignore_index=True)
                        tier_b_outputs = self.tier_b.predict_batch(tier_b_batch)
                        
                        # Map results back to original indices
                        for local_idx, global_idx in enumerate(tier_b_indices):
                            if local_idx < len(tier_b_outputs):
                                tier_b_results[global_idx] = tier_b_outputs[local_idx]
                                
                    except Exception as e:
                        logger.error(f"Tier B batch processing failed: {e}")
                        # Create fallback results for failed Tier B
                        for global_idx in tier_b_indices:
                            tier_b_results[global_idx] = DetectionResult(
                                is_attack=False,
                                confidence=0.5,
                                attack_type=None,
                                processing_time_ms=5.0,
                                tier_used='B_ERROR',
                                features_used=[]
                            )
                
                # Combine results
                for idx, tier_a_result in enumerate(tier_a_results):
                    if idx in tier_b_results:
                        # Use Tier B result
                        tier_b_result = tier_b_results[idx]
                        combined_result = DetectionResult(
                            is_attack=tier_b_result.is_attack,
                            confidence=tier_b_result.confidence,
                            attack_type=tier_b_result.attack_type,
                            processing_time_ms=tier_a_result.processing_time_ms + tier_b_result.processing_time_ms,
                            tier_used='A+B',
                            features_used=list(set(tier_a_result.features_used + tier_b_result.features_used))
                        )
                        results.append(combined_result)
                    else:
                        # Use Tier A result only
                        results.append(tier_a_result)
                        
                # Update metrics
                self.metrics['tier_a_calls'] += len(batch)
                self.metrics['tier_b_calls'] += len(tier_b_results)
                        
        except Exception as e:
            logger.error(f"Batch detection failed: {e}")
            # Return partial results if available
            return results
        
        return results
    
    def _create_fallback_results(self, count: int, tier_used: str) -> List[DetectionResult]:
        """Create fallback results for error cases"""
        return [DetectionResult(
            is_attack=False,
            confidence=0.5,
            attack_type=None,
            processing_time_ms=1.0,
            tier_used=tier_used,
            features_used=[]
        ) for _ in range(count)]
        
    def save_models(self, tier_a_path: str, tier_b_path: str) -> None:
        """Save both tier models"""
        self.tier_a.save(tier_a_path)
        self.tier_b.save(tier_b_path)
        logger.info(f"Models saved: {tier_a_path}, {tier_b_path}")
    
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get system performance metrics"""
        total_calls = self.metrics['tier_a_calls']
        tier_b_ratio = self.metrics['tier_b_calls'] / total_calls if total_calls > 0 else 0
        avg_processing_time = (self.metrics['total_processing_time'] / total_calls 
                             if total_calls > 0 else 0)
        
        return {
            'total_detections': total_calls,
            'tier_a_calls': self.metrics['tier_a_calls'],
            'tier_b_calls': self.metrics['tier_b_calls'],
            'tier_b_escalation_rate': tier_b_ratio,
            'attacks_detected': self.metrics['attacks_detected'],
            'attack_rate': self.metrics['attacks_detected'] / total_calls if total_calls > 0 else 0,
            'avg_processing_time_ms': avg_processing_time,
            'tier_b_usage_efficiency': tier_b_ratio
        }
    
    def calibrate_escalation_threshold(self, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        """
        OPTIMIZED: Fast escalation threshold calibration with maintained quality
        Uses intelligent sampling, vectorized predictions, and early stopping
        """
        logger.info("Calibrating escalation threshold (optimized)...")
        
        # Intelligent sampling strategy
        val_size = len(X_val)
        if val_size > 1000:
            # Stratified sampling for large datasets
            attack_mask = y_val == 1
            benign_mask = y_val == 0
            
            n_attack_samples = min(300, attack_mask.sum())
            n_benign_samples = min(200, benign_mask.sum())
            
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
            
            # Use sampled data
            X_val_sample = X_val.iloc[sample_indices]
            y_val_sample = y_val.iloc[sample_indices]
            logger.info(f"Using stratified sample of {len(sample_indices)} from {val_size} samples")
        else:
            X_val_sample = X_val
            y_val_sample = y_val
            sample_indices = list(range(val_size))
        
        # Vectorized Tier A predictions for all samples at once
        logger.info("Computing Tier A predictions in batch...")
        try:
            tier_a_results = self.tier_a.predict_batch(X_val_sample)
            tier_a_confidences = np.array([r.confidence for r in tier_a_results])
            tier_a_predictions = np.array([1 if r.is_attack else 0 for r in tier_a_results])
        except Exception as e:
            logger.warning(f"Batch prediction failed: {e}, falling back to sequential")
            # Fallback to sequential but with progress tracking
            tier_a_confidences = []
            tier_a_predictions = []
            
            for i in tqdm(range(len(X_val_sample)), desc="Tier A predictions"):
                try:
                    result = self.tier_a.predict(X_val_sample.iloc[[i]])
                    tier_a_confidences.append(result.confidence)
                    tier_a_predictions.append(1 if result.is_attack else 0)
                except Exception:
                    tier_a_confidences.append(0.5)
                    tier_a_predictions.append(0)
            
            tier_a_confidences = np.array(tier_a_confidences)
            tier_a_predictions = np.array(tier_a_predictions)
        
        # Pre-compute Tier B predictions for uncertain cases
        logger.info("Pre-computing Tier B predictions for uncertain cases...")
        uncertain_mask = (tier_a_confidences > 0.3) & (tier_a_confidences < 0.8)
        uncertain_indices = np.where(uncertain_mask)[0]
        
        tier_b_predictions = {}
        if len(uncertain_indices) > 0:
            # Batch process uncertain cases
            uncertain_samples = X_val_sample.iloc[uncertain_indices]
            
            try:
                tier_b_results = self.tier_b.predict_batch(uncertain_samples)
                for i, result in enumerate(tier_b_results):
                    tier_b_predictions[uncertain_indices[i]] = 1 if result.is_attack else 0
            except Exception as e:
                logger.warning(f"Tier B batch prediction failed: {e}")
                # Sequential fallback for uncertain cases only
                for idx in uncertain_indices:
                    try:
                        result = self.tier_b.predict(X_val_sample.iloc[[idx]])
                        tier_b_predictions[idx] = 1 if result.is_attack else 0
                    except Exception:
                        tier_b_predictions[idx] = tier_a_predictions[idx]
        
        # Optimized threshold testing with smarter range
        base_accuracy = accuracy_score(y_val_sample, tier_a_predictions)
        
        # Start with coarse grid, then refine around best
        coarse_thresholds = np.arange(0.3, 0.85, 0.1)
        fine_thresholds = []
        
        best_threshold = 0.7
        best_score = 0
        all_results = []
        
        # Phase 1: Coarse search
        logger.info("Phase 1: Coarse threshold search...")
        for threshold in coarse_thresholds:
            score, accuracy, tier_b_ratio = self._evaluate_threshold_fast(
                threshold, tier_a_confidences, tier_a_predictions, 
                tier_b_predictions, y_val_sample
            )
            
            all_results.append((threshold, score, accuracy, tier_b_ratio))
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
            
            logger.info(f"Threshold {threshold:.1f}: Score={score:.4f}, "
                    f"Accuracy={accuracy:.3f}, Tier B ratio={tier_b_ratio:.3f}")
        
        # Phase 2: Fine search around best coarse threshold
        logger.info("Phase 2: Fine threshold search...")
        search_range = 0.05
        fine_thresholds = np.arange(
            max(0.3, best_threshold - search_range),
            min(0.8, best_threshold + search_range + 0.01),
            0.02
        )
        
        for threshold in fine_thresholds:
            score, accuracy, tier_b_ratio = self._evaluate_threshold_fast(
                threshold, tier_a_confidences, tier_a_predictions,
                tier_b_predictions, y_val_sample
            )
            
            all_results.append((threshold, score, accuracy, tier_b_ratio))
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
                
            logger.debug(f"Fine threshold {threshold:.2f}: Score={score:.4f}")
        
        # Log final results
        self.escalation_threshold = best_threshold
        
        # Find best result for logging
        best_result = max(all_results, key=lambda x: x[1])
        threshold, score, accuracy, tier_b_ratio = best_result
        
        logger.info(f"Calibration completed in 2 phases:")
        logger.info(f"Optimal threshold: {best_threshold:.3f}")
        logger.info(f"Best score: {score:.4f}")
        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"Tier B usage: {tier_b_ratio:.3f}")
        logger.info(f"Baseline (Tier A only) accuracy: {base_accuracy:.3f}")
        logger.info(f"Improvement: {accuracy - base_accuracy:+.3f}")
        
        return best_threshold

    def _evaluate_threshold_fast(self, threshold: float, tier_a_confidences: np.ndarray,
                            tier_a_predictions: np.ndarray, tier_b_predictions: dict,
                            y_true: pd.Series) -> Tuple[float, float, float]:
        """
        Fast threshold evaluation using vectorized operations
        Returns: (combined_score, accuracy, tier_b_ratio)
        """
        predictions = tier_a_predictions.copy()
        tier_b_calls = 0
        
        # Vectorized escalation logic
        escalate_high_conf = tier_a_confidences > threshold
        escalate_uncertain = (tier_a_confidences > 0.3) & (tier_a_confidences < 0.7)
        escalate_mask = escalate_high_conf | escalate_uncertain
        
        # Apply Tier B predictions where we have them and should escalate
        for i in np.where(escalate_mask)[0]:
            if i in tier_b_predictions:
                predictions[i] = tier_b_predictions[i]
                tier_b_calls += 1
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, predictions)
        tier_b_ratio = tier_b_calls / len(predictions)
        
        # Combined score: balance accuracy with efficiency
        # Penalty for excessive Tier B usage, but less aggressive
        efficiency_penalty = 0.05 * tier_b_ratio  # Reduced from 0.1
        score = accuracy - efficiency_penalty
        
        return score, accuracy, tier_b_ratio



def create_two_tier_system(feature_columns: List[str], 
                          tier_a_type: str = 'lightgbm') -> TwoTierDetector:
    """Create complete two-tier detection system"""
    
    # Tier A configuration
    tier_a_config = ModelConfig(
        model_type=tier_a_type,
        parameters={},
        feature_columns=feature_columns[:50],  # Limited features for speed
        target_latency_ms=50,
        batch_size=1
    )
    
    # Tier B configuration  
    tier_b_config = ModelConfig(
        model_type='ensemble',
        parameters={},
        feature_columns=feature_columns,  # All features
        target_latency_ms=2000,
        batch_size=1
    )
    
    return TwoTierDetector(tier_a_config, tier_b_config)

# Example usage and testing
if __name__ == "__main__":
    # Create mock data for testing
    n_samples = 1000
    n_features = 100
    
    # Generate mock feature columns
    feature_columns = [f'feature_{i}' for i in range(n_features)]
    
    # Generate mock data
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=feature_columns
    )
    y = pd.Series(np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))
    
    # Create and train two-tier system
    detector = create_two_tier_system(feature_columns)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train
    detector.fit(X_train, y_train)
    
    # Calibrate
    detector.calibrate_escalation_threshold(X_test, y_test)
    
    # Test single prediction
    result = detector.detect(X_test.iloc[[0]])
    print(f"Detection result: {result}")
    
    # Test batch prediction
    batch_results = detector.detect_batch(X_test.iloc[:10])
    print(f"Batch results: {len(batch_results)} predictions")
    
    # Performance metrics
    metrics = detector.get_performance_metrics()
    print(f"Performance metrics: {metrics}")
    
    # Save models
    detector.save_models('tier_a_model.joblib', 'tier_b_model.joblib')