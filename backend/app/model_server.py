"""
ML Model Server for Live DDoS Attack Map
Handles model loading, inference, and SHAP explanations
"""

import asyncio
import logging
import os
import pickle
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

from .schemas import AttackEvent, ScoredEvent, MLModelInfo
import sys
import os

# Add the ml directory to Python path
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
ml_dir = os.path.join(parent_dir, 'ml')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))


from MachineLearning.feature_engineering import FeatureEngineer

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class MLModelServer:
    """ML Model server with real-time scoring and explanations"""
    
    def __init__(self, model_path: str = "ml/model.joblib"):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_engineer = FeatureEngineer()
        self.feature_names = []
        self.model_info = {}
        
        # SHAP explainer
        self.explainer = None
        self.shap_enabled = True
        
        # Performance tracking
        self.predictions_made = 0
        self.total_inference_time = 0.0
        self.last_prediction_time = None
        
        # Feature statistics for anomaly detection
        self.feature_stats = {}
        
    async def load_model(self) -> bool:
        """Load the trained ML model and associated artifacts"""
        try:
            # Try different possible paths
            possible_paths = [
                self.model_path,
                f"../{self.model_path}",
                os.path.join("MachineLearning", "model.joblib"),
                os.path.join("..", "MachineLearning", "model.joblib")
            ]
            
            model_loaded = False
            for path in possible_paths:
                if os.path.exists(path):
                    logger.info(f"Loading model from: {path}")
                    
                    # Load the model artifacts
                    artifacts = joblib.load(path)
                    
                    if isinstance(artifacts, dict):
                        # Model saved as artifacts dictionary
                        self.model = artifacts.get('model')
                        self.scaler = artifacts.get('scaler')
                        self.feature_names = artifacts.get('feature_names', [])
                        self.model_info = artifacts.get('model_info', {})
                        self.feature_stats = artifacts.get('feature_stats', {})
                    else:
                        # Legacy: model saved directly
                        self.model = artifacts
                        self.feature_names = getattr(self.model, 'feature_names_in_', [])
                    
                    model_loaded = True
                    break
            
            if not model_loaded:
                logger.warning("⚠️ No trained model found. Please run ml/train.py first.")
                return False
            
            # Initialize SHAP explainer if model is loaded
            if self.model and self.shap_enabled:
                try:
                    # Create a small sample dataset for SHAP initialization
                    sample_data = self._generate_sample_data()
                    
                    # Initialize appropriate SHAP explainer based on model type
                    model_type = type(self.model).__name__.lower()
                    
                    if 'lightgbm' in model_type or 'lgb' in model_type:
                        self.explainer = shap.TreeExplainer(self.model)
                    elif 'xgb' in model_type or 'xgboost' in model_type:
                        self.explainer = shap.TreeExplainer(self.model)
                    elif 'randomforest' in model_type or 'extratrees' in model_type:
                        self.explainer = shap.TreeExplainer(self.model)
                    else:
                        # Fallback to Permutation explainer for other models
                        self.explainer = shap.Explainer(self.model, sample_data)
                    
                    logger.info("✅ SHAP explainer initialized")
                    
                except Exception as e:
                    logger.warning(f"Failed to initialize SHAP explainer: {e}")
                    self.shap_enabled = False
            
            # Log model information
            logger.info("✅ ML model loaded successfully")
            if self.feature_names:
                logger.info(f"📊 Features: {len(self.feature_names)}")
            if self.model_info:
                logger.info(f"🎯 Model type: {self.model_info.get('algorithm', 'Unknown')}")
                test_auc = self.model_info.get('test_auc_pr', 'N/A')
                if isinstance(test_auc, (int, float)):
                    logger.info(f"📈 Test AUC: {test_auc:.3f}")
                else:
                    logger.info(f"📈 Test AUC: {test_auc}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            return False
    
    def _generate_sample_data(self) -> np.ndarray:
        """Generate sample data for SHAP explainer initialization"""
        if len(self.feature_names) == 0:
            # Default feature set
            n_features = 18
        else:
            n_features = len(self.feature_names)
        
        # Generate realistic sample data
        np.random.seed(42)
        sample_data = np.random.randn(100, n_features)
        
        # Apply some realistic ranges based on typical DDoS features
        feature_ranges = {
            0: (0, 100000),     # volume_rps
            1: (0, 1e9),        # volume_bps
            2: (64, 1500),      # packet_size_avg
            3: (0, 7200),       # duration
            4: (0, 10),         # path_entropy
            5: (1, 1000),       # user_agent_diversity
            6: (0, 1),          # header_anomaly_score
            7: (0, 20000),      # geo_distance
            8: (0, 1),          # asn_reputation
        }
        
        for i, (min_val, max_val) in feature_ranges.items():
            if i < n_features:
                sample_data[:, i] = np.random.uniform(min_val, max_val, 100)
        
        return sample_data
    
    async def score_event(self, event: AttackEvent) -> ScoredEvent:
        """Score an attack event with ML model and SHAP explanations"""
        start_time = time.time()
        
        try:
            # Extract features
            features = self.feature_engineer.extract_features_batch([event])
            if len(features) > 0:
                # Convert DataFrame row to dictionary
                features = features.iloc[0].to_dict()
            else:
                features = {}
            feature_vector = self._prepare_feature_vector(features)
            
            # Make prediction
            if self.model is None:
                # Fallback scoring when no model is available
                ml_score = self._fallback_scoring(features)
                prediction = "attack" if ml_score > 0.5 else "benign"
                confidence = abs(ml_score - 0.5) * 2
                shap_values = {}
            else:
                # Scale features if scaler is available
                if self.scaler:
                    feature_vector_scaled = self.scaler.transform([feature_vector])
                else:
                    feature_vector_scaled = [feature_vector]
                
                # Get prediction probability
                if hasattr(self.model, 'predict_proba'):
                    proba = self.model.predict_proba(feature_vector_scaled)[0]
                    ml_score = float(proba[1] if len(proba) > 1 else proba[0])
                else:
                    ml_score = float(self.model.predict(feature_vector_scaled)[0])
                
                # Ensure score is between 0 and 1
                ml_score = max(0.0, min(1.0, ml_score))
                
                prediction = "attack" if ml_score > 0.5 else "benign"
                confidence = abs(ml_score - 0.5) * 2
                
                # Get SHAP explanations
                shap_values = await self._get_shap_explanations(feature_vector)
            
            # Update performance tracking
            inference_time = time.time() - start_time
            self.predictions_made += 1
            self.total_inference_time += inference_time
            self.last_prediction_time = datetime.utcnow()
            
            # Create scored event
            scored_event = ScoredEvent(
                **event.dict(),
                ml_score=ml_score,
                ml_prediction=prediction,
                ml_confidence=confidence,
                shap_features=shap_values,
                features_used=list(features.keys()),
                model_version=self.model_info.get('version', '1.0'),
                scoring_timestamp=datetime.utcnow()
            )
            
            return scored_event
            
        except Exception as e:
            logger.error(f"Error scoring event {event.id}: {e}")
            # Return event with fallback scoring
            return ScoredEvent(
                **event.dict(),
                ml_score=0.5,
                ml_prediction="benign",
                ml_confidence=0.0,
                shap_features={},
                features_used=[],
                model_version="fallback"
            )
    
    # Replace the _prepare_feature_vector method with:
    def _prepare_feature_vector(self, features: Dict[str, float]) -> List[float]:
        """Prepare feature vector in correct order"""
        if self.feature_names:
            vector = []
            for feature_name in self.feature_names:
                vector.append(features.get(feature_name, 0.0))
            return vector
        else:
            # Use default order - get all numeric values
            default_order = [
                'volume_rps', 'volume_bps', 'packet_size_avg', 'duration',
                'path_entropy', 'user_agent_diversity', 'header_anomaly_score',
                'geo_distance', 'asn_reputation'
            ]
            
            vector = []
            for feature_name in default_order:
                if feature_name in features:
                    vector.append(features[feature_name])
                else:
                    vector.append(0.0)
            
            # If we still don't have enough features, pad with zeros
            while len(vector) < 70:  # Based on your log showing 70 features
                vector.append(0.0)
                
            return vector[:70]  # Truncate to expected size
    
    async def _get_shap_explanations(self, feature_vector: List[float], top_k: int = 5) -> Dict[str, float]:
        """Get SHAP explanations for the prediction"""
        if not self.explainer or not self.shap_enabled:
            return {}
        
        try:
            # Get SHAP values
            shap_values = self.explainer.shap_values(np.array([feature_vector]))
            
            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                # Binary classification - take positive class
                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            
            if len(shap_values.shape) > 1:
                shap_values = shap_values[0]  # Take first sample
            
            # Create feature importance dictionary
            feature_importance = {}
            feature_names = self.feature_names or [f"feature_{i}" for i in range(len(feature_vector))]
            
            for i, importance in enumerate(shap_values[:len(feature_names)]):
                feature_importance[feature_names[i]] = float(importance)
            
            # Return top-k most important features
            sorted_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)
            return dict(sorted_features[:top_k])
            
        except Exception as e:
            logger.warning(f"SHAP explanation failed: {e}")
            return {}
    
    def _fallback_scoring(self, features: Dict[str, float]) -> float:
        """Fallback scoring when ML model is not available"""
        score = 0.0
        
        # Volume-based scoring
        rps = features.get('volume_rps', 0)
        if rps > 1000:
            score += min(0.3, rps / 10000)
        
        # Packet size anomalies
        packet_size = features.get('packet_size_avg', 0)
        if packet_size < 64 or packet_size > 1400:
            score += 0.1
        
        # Geographical anomalies
        geo_distance = features.get('geo_distance', 0)
        if geo_distance > 10000:  # Very long distance
            score += 0.1
        
        # Header anomalies
        header_score = features.get('header_anomaly_score', 0)
        score += header_score * 0.2
        
        # Path entropy (for HTTP attacks)
        path_entropy = features.get('path_entropy', 0)
        if path_entropy > 3:
            score += 0.1
        
        # ASN reputation
        asn_rep = features.get('asn_reputation', 0.5)
        if asn_rep < 0.3:
            score += 0.2
        
        # Burst patterns
        burst_factor = features.get('burst_factor', 1.0)
        if burst_factor > 5:
            score += 0.1
        
        return min(1.0, score)
    
    async def score_batch(self, events: List[AttackEvent]) -> List[ScoredEvent]:
        """Score a batch of events efficiently"""
        scored_events = []
        
        # Process in smaller batches to avoid memory issues
        batch_size = 50
        for i in range(0, len(events), batch_size):
            batch = events[i:i + batch_size]
            batch_scored = []
            
            for event in batch:
                scored_event = await self.score_event(event)
                batch_scored.append(scored_event)
            
            scored_events.extend(batch_scored)
            
            # Small delay to prevent overwhelming the system
            if len(events) > batch_size:
                await asyncio.sleep(0.01)
        
        return scored_events
    
    async def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information"""
        if not self.model:
            return {
                "status": "not_loaded",
                "message": "No model loaded. Please train a model first."
            }
        
        avg_inference_time = (
            self.total_inference_time / self.predictions_made 
            if self.predictions_made > 0 else 0.0
        )
        
        info = {
            "status": "loaded",
            "model_type": type(self.model).__name__,
            "feature_count": len(self.feature_names),
            "feature_names": self.feature_names,
            "predictions_made": self.predictions_made,
            "avg_inference_time_ms": avg_inference_time * 1000,
            "shap_enabled": self.shap_enabled,
            "last_prediction": self.last_prediction_time.isoformat() if self.last_prediction_time else None,
        }
        
        # Add model-specific information if available
        if self.model_info:
            info.update({
                "training_info": self.model_info,
                "test_performance": {
                    "auc_pr": self.model_info.get("test_auc_pr"),
                    "auc_roc": self.model_info.get("test_auc_roc"),
                    "precision": self.model_info.get("test_precision"),
                    "recall": self.model_info.get("test_recall"),
                    "f1_score": self.model_info.get("test_f1")
                }
            })
        
        # Add feature statistics
        if self.feature_stats:
            info["feature_statistics"] = self.feature_stats
        
        return info
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get model performance metrics"""
        return {
            "predictions_made": self.predictions_made,
            "total_inference_time": self.total_inference_time,
            "avg_inference_time_ms": (
                self.total_inference_time / self.predictions_made * 1000 
                if self.predictions_made > 0 else 0.0
            ),
            "last_prediction_time": self.last_prediction_time.isoformat() if self.last_prediction_time else None,
        }
    
    def reset_performance_metrics(self):
        """Reset performance tracking metrics"""
        self.predictions_made = 0
        self.total_inference_time = 0.0
        self.last_prediction_time = None
    
    async def validate_model_health(self) -> Dict[str, Any]:
        """Validate model health with test predictions"""
        if not self.model:
            return {"healthy": False, "reason": "No model loaded"}
        
        try:
            # Create test event
            from datetime import datetime
            import uuid
            
            test_event = AttackEvent(
                id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                src_ip="192.168.1.100",
                dst_ip="10.0.0.1",
                volume_rps=1000.0,
                volume_bps=1000000.0,
                packet_size_avg=128.0,
                duration=300.0,
                attack_type="test"
            )
            
            # Try to score the test event
            start_time = time.time()
            scored_event = await self.score_event(test_event)
            inference_time = time.time() - start_time
            
            # Validate the result
            is_healthy = (
                isinstance(scored_event.ml_score, float) and
                0 <= scored_event.ml_score <= 1 and
                scored_event.ml_prediction in ["attack", "benign"] and
                inference_time < 1.0  # Should be fast
            )
            
            return {
                "healthy": is_healthy,
                "test_inference_time_ms": inference_time * 1000,
                "test_score": scored_event.ml_score,
                "test_prediction": scored_event.ml_prediction,
                "shap_working": len(scored_event.shap_features) > 0 if self.shap_enabled else "disabled"
            }
            
        except Exception as e:
            return {
                "healthy": False,
                "reason": f"Health check failed: {str(e)}"
            }
    
    def enable_shap(self, enabled: bool = True):
        """Enable or disable SHAP explanations"""
        self.shap_enabled = enabled
        if enabled and not self.explainer and self.model:
            # Try to reinitialize SHAP explainer
            try:
                sample_data = self._generate_sample_data()
                model_type = type(self.model).__name__.lower()
                
                if any(tree_model in model_type for tree_model in ['lightgbm', 'xgb', 'randomforest']):
                    self.explainer = shap.TreeExplainer(self.model)
                else:
                    self.explainer = shap.Explainer(self.model, sample_data)
                    
                logger.info("SHAP explainer reinitialized")
            except Exception as e:
                logger.warning(f"Failed to reinitialize SHAP: {e}")
                self.shap_enabled = False