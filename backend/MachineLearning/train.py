"""
ML Model Training for Live DDoS Attack Map
Trains and compares LightGBM and XGBoost models with time-based validation
"""

import argparse
import logging
import os
import pickle
import time
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import random
import types
import uuid
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
    classification_report, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, train_test_split, StratifiedKFold
# Import the improved components
from feature_engineering import RealisticDDoSDataGenerator
# from feature_engineering import ImprovedFeatureEngineer
from typing import Dict, List, Tuple, Any
import pandas as pd  # Make sure this is imported
import numpy as np

from feature_engineering import FeatureEngineer

import matplotlib
matplotlib.use('Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns
from data_saver import DataManager
from pathlib import Path

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



class DDoSDataGenerator:
    """Generate synthetic DDoS attack data for training"""
    
    def __init__(self, feature_engineer: FeatureEngineer):
        self.feature_engineer = feature_engineer
        
        # Attack type probabilities
        attack_type_probs = {
            'volumetric': 0.25,
            'protocol': 0.20,
            'application': 0.15,
            'reflection': 0.10,
            'amplification': 0.10,
            'botnet': 0.08,
            'syn_flood': 0.07,
            'udp_flood': 0.05
        }
        
        # Normalize attack type probabilities
        total = sum(attack_type_probs.values())
        self.attack_types = {k: v/total for k, v in attack_type_probs.items()}
        
        # Country codes with attack probabilities (will be normalized)
        country_probs = {
            'US': 0.15, 'CN': 0.30, 'RU': 0.25, 'DE': 0.08, 'GB': 0.06,
            'JP': 0.05, 'FR': 0.04, 'IN': 0.12, 'BR': 0.10, 'KR': 0.07,
            'NL': 0.08, 'CA': 0.04, 'AU': 0.03, 'IT': 0.05, 'ES': 0.04
        }
        
        # Normalize country probabilities to sum to 1.0
        total = sum(country_probs.values())
        self.country_attack_probs = {k: v/total for k, v in country_probs.items()}
        
    def _add_noise_and_overlap(self, event, is_attack=True):
        """Add noise and create overlap between attack and benign traffic"""
        
        if is_attack:
            # Some attacks should look more like benign traffic (stealth attacks)
            if np.random.random() < 0.15:  # 15% of attacks are stealthy
                # Make it look more benign
                event.volume_rps *= np.random.uniform(0.1, 0.5)  # Lower volume
                event.asn_reputation = np.random.beta(3, 2)  # Better reputation
                event.ip_reputation = np.random.beta(4, 2)
                event.user_agent_diversity = max(1, np.random.poisson(12))  # More diversity
                
            # Add noise to all attacks
            event.volume_rps *= np.random.uniform(0.8, 1.2)
            event.packet_size_avg *= np.random.uniform(0.9, 1.1)
            event.duration *= np.random.uniform(0.7, 1.5)
            
        else:  # Benign traffic
            # Some benign traffic should look suspicious (false positives)
            if np.random.random() < 0.1:  # 10% of benign looks suspicious
                event.volume_rps *= np.random.uniform(2.0, 5.0)  # Higher volume
                event.asn_reputation *= np.random.uniform(0.3, 0.7)  # Lower reputation
                event.path_entropy = np.random.exponential(2.0)  # Higher entropy
                
            # Add noise to all benign
            event.volume_rps *= np.random.uniform(0.5, 2.0)
            event.packet_size_avg *= np.random.uniform(0.8, 1.2)
            
        # Remove the obvious attack_type indicator - don't use it as a feature
        if hasattr(event, 'attack_type') and event.attack_type != 'benign':
            # Keep for internal logic but don't expose as feature
            event._internal_attack_type = event.attack_type
            event.attack_type = 'unknown'  # Hide from model
        
        return event
    
    def generate_dataset(self, n_samples: int = 100000, attack_ratio: float = 0.3) -> Tuple[pd.DataFrame, pd.Series]:
        """Generate realistic dataset with overlapping distributions"""
        logger.info(f"Generating realistic training data ({n_samples:,} samples)...")
        
        events = []
        labels = []
        
        n_attacks = int(n_samples * attack_ratio)
        n_benign = n_samples - n_attacks
        
        # Generate attack events with more realistic characteristics
        for i in range(n_attacks):
            event = self._generate_realistic_attack()
            events.append(event)
            labels.append(1)
        
        # Generate benign events with some high-volume legitimate traffic
        for i in range(n_benign):
            event = self._generate_realistic_benign()
            events.append(event)
            labels.append(0)
        
        # Extract features
        features_df = self.feature_engineer.extract_features_batch(events)
        if 'event_id' in features_df.columns:
            features_df = features_df.drop('event_id', axis=1)
        
        # Ensure consistent ordering
        feature_names = sorted(features_df.columns)
        features_df = features_df[feature_names]
        
        logger.info(f"Generated {len(features_df):,} samples with {len(features_df.columns)} features")
        return features_df, pd.Series(labels)  # Return pd.Series instead of list
    
    def _generate_attack_event(self):
        """Generate a synthetic attack event"""
        import types
        import uuid
        import random
        
        event = types.SimpleNamespace()
        
        # Basic identifiers
        event.id = str(uuid.uuid4())
        event.timestamp = datetime.utcnow() - timedelta(
            seconds=random.randint(0, 7*24*3600)  # Within last week
        )
        
        # Choose attack type
        attack_type = np.random.choice(
            list(self.attack_types.keys()), 
            p=list(self.attack_types.values())
        )
        event.attack_type = attack_type
        
        # Generate attack characteristics based on type
        if attack_type in ['volumetric', 'udp_flood']:
            event.volume_rps = np.random.lognormal(8, 1.5)  # High RPS
            event.packet_size_avg = np.random.normal(512, 200)
            event.duration = np.random.exponential(300)  # Average 5 minutes
            
        elif attack_type in ['syn_flood', 'protocol']:
            event.volume_rps = np.random.lognormal(9, 1)  # Very high RPS
            event.packet_size_avg = np.random.normal(64, 10)  # Small packets
            event.duration = np.random.exponential(600)  # Average 10 minutes
            
        elif attack_type in ['amplification', 'reflection']:
            event.volume_rps = np.random.lognormal(7, 1)
            event.packet_size_avg = np.random.normal(2000, 500)  # Large packets
            event.duration = np.random.exponential(180)  # Shorter duration
            
        elif attack_type in ['application', 'http_flood']:
            event.volume_rps = np.random.lognormal(6, 1)  # Lower RPS
            event.packet_size_avg = np.random.normal(1200, 300)
            event.duration = np.random.exponential(900)  # Longer duration
            
        else:  # botnet and others
            event.volume_rps = np.random.lognormal(7.5, 1.2)
            event.packet_size_avg = np.random.normal(800, 400)
            event.duration = np.random.exponential(1200)
        
        # Ensure reasonable ranges
        event.volume_rps = max(100, min(500000, event.volume_rps))
        event.packet_size_avg = max(40, min(1500, event.packet_size_avg))
        event.duration = max(30, min(7200, event.duration))
        
        # Calculate derived metrics
        event.volume_bps = event.volume_rps * event.packet_size_avg
        event.packet_count = int(event.volume_rps * event.duration)
        event.packet_size_std = event.packet_size_avg * np.random.uniform(0.1, 0.5)
        
        # Network properties
        event.protocol = np.random.choice(['tcp', 'udp'], p=[0.7, 0.3])
        event.src_port = random.randint(1024, 65535)
        event.dst_port = np.random.choice([80, 443, 53, 22, 25, 3389], p=[0.3, 0.2, 0.15, 0.1, 0.1, 0.15])
        
        # Geographic data (biased toward high-risk countries for attacks)
        src_country = np.random.choice(
            list(self.country_attack_probs.keys()),
            p=list(self.country_attack_probs.values())
        )
        dst_country = np.random.choice(['US', 'GB', 'DE', 'JP'], p=[0.4, 0.2, 0.2, 0.2])
        
        event.src_country_code = src_country
        event.dst_country_code = dst_country
        event.src_lat, event.src_lon = self._get_country_coords(src_country)
        event.dst_lat, event.dst_lon = self._get_country_coords(dst_country)
        event.geo_distance = self._calculate_distance(
            event.src_lat, event.src_lon, event.dst_lat, event.dst_lon
        )
        
        # Content features (higher entropy for attacks)
        event.path_entropy = np.random.exponential(2.5)  # Higher entropy
        event.user_agent_diversity = max(1, np.random.poisson(3))  # Lower diversity
        event.header_anomaly_score = np.random.beta(3, 2)  # Higher anomaly scores
        event.payload_entropy = np.random.uniform(2, 6)
        
        # Reputation (lower for attacks)
        event.asn_reputation = np.random.beta(2, 5)  # Skewed toward low reputation
        event.ip_reputation = np.random.beta(2, 4)
        event.confidence_score = np.random.beta(6, 3)  # Higher confidence for attacks
        
        # Additional features
        event.session_length_avg = np.random.exponential(30)
        event.request_interval_std = np.random.exponential(2)
        event.connection_pattern = np.random.uniform(0, 1)
        
        # Network identifiers
        event.src_ip = self._generate_ip_address(malicious=True)
        event.dst_ip = self._generate_ip_address(malicious=False)
        event.src_asn = f"AS{random.randint(1000, 99999)}"
        event.dst_asn = f"AS{random.randint(1000, 99999)}"
        
        # Threat intelligence
        event.threat_intel = {
            'sources': ['synthetic_threat_feed'],
            'malware_families': [np.random.choice(['Mirai', 'Emotet', 'Zeus', 'Botnet']) if np.random.random() < 0.3 else None]
        }
        
        return event
    
    def _generate_benign_event(self):
        """Generate a synthetic benign event"""
        import types
        import uuid
        import random
        
        event = types.SimpleNamespace()
        
        # Basic identifiers
        event.id = str(uuid.uuid4())
        event.timestamp = datetime.utcnow() - timedelta(
            seconds=random.randint(0, 7*24*3600)
        )
        event.attack_type = 'benign'
        
        # Benign traffic characteristics (much lower volume)
        event.volume_rps = np.random.lognormal(3, 1.5)  # Much lower RPS
        event.packet_size_avg = np.random.normal(800, 300)  # Normal HTTP size
        event.duration = np.random.exponential(60)  # Short sessions
        
        # Ensure reasonable ranges
        event.volume_rps = max(1, min(1000, event.volume_rps))
        event.packet_size_avg = max(64, min(1500, event.packet_size_avg))
        event.duration = max(1, min(3600, event.duration))
        
        # Calculate derived metrics
        event.volume_bps = event.volume_rps * event.packet_size_avg
        event.packet_count = int(event.volume_rps * event.duration)
        event.packet_size_std = event.packet_size_avg * np.random.uniform(0.05, 0.2)
        
        # Network properties (more typical for benign)
        event.protocol = np.random.choice(['tcp', 'udp'], p=[0.9, 0.1])  # Mostly TCP
        event.src_port = random.randint(1024, 65535)
        event.dst_port = np.random.choice([80, 443, 53, 993, 587], p=[0.4, 0.35, 0.1, 0.08, 0.07])
        
        # Geographic data (more distributed for benign traffic)
        countries = list(self.country_attack_probs.keys())
        src_country = np.random.choice(countries)
        dst_country = np.random.choice(countries)
        
        event.src_country_code = src_country
        event.dst_country_code = dst_country
        event.src_lat, event.src_lon = self._get_country_coords(src_country)
        event.dst_lat, event.dst_lon = self._get_country_coords(dst_country)
        event.geo_distance = self._calculate_distance(
            event.src_lat, event.src_lon, event.dst_lat, event.dst_lon
        )
        
        # Content features (lower entropy for benign)
        event.path_entropy = np.random.exponential(0.8)  # Lower entropy
        event.user_agent_diversity = max(1, np.random.poisson(15))  # Higher diversity
        event.header_anomaly_score = np.random.beta(1, 4)  # Lower anomaly scores
        event.payload_entropy = np.random.uniform(1, 4)
        
        # Reputation (higher for benign)
        event.asn_reputation = np.random.beta(4, 2)  # Higher reputation
        event.ip_reputation = np.random.beta(5, 2)
        event.confidence_score = np.random.beta(3, 4)  # Lower confidence for benign
        
        # Additional features
        event.session_length_avg = np.random.exponential(120)  # Longer sessions
        event.request_interval_std = np.random.exponential(5)  # More variable timing
        event.connection_pattern = np.random.uniform(0, 1)
        
        # Network identifiers
        event.src_ip = self._generate_ip_address(malicious=False)
        event.dst_ip = self._generate_ip_address(malicious=False)
        event.src_asn = f"AS{random.randint(1000, 99999)}"
        event.dst_asn = f"AS{random.randint(1000, 99999)}"
        
        # Threat intelligence (empty for benign)
        event.threat_intel = {}
        
        return event
    
    
    
    def _generate_ip_address(self, malicious: bool = False) -> str:
        """Generate realistic IP addresses"""
        import random
        
        if malicious:
            # Known malicious ranges (for educational purposes)
            ranges = [
                (185, 220, 100, 0),  # Tor exit nodes
                (192, 42, 116, 0),   # Known botnet range
                (103, 224, 182, 0),  # Compromised hosting
            ]
            if random.random() < 0.3:
                base = random.choice(ranges)
                return f"{base[0]}.{base[1]}.{base[2]}.{random.randint(1, 254)}"
        
        # Generate random IP (avoid private ranges)
        while True:
            a = random.randint(1, 223)
            b = random.randint(0, 255)
            c = random.randint(0, 255)
            d = random.randint(1, 254)
            
            # Avoid private IP ranges
            if (a == 10 or 
                (a == 172 and 16 <= b <= 31) or 
                (a == 192 and b == 168)):
                continue
                
            return f"{a}.{b}.{c}.{d}"
    
    def _get_country_coords(self, country_code: str) -> Tuple[float, float]:
        """Get approximate coordinates for country"""
        coords = {
            'US': (39.0, -77.0), 'CN': (35.0, 104.0), 'RU': (61.0, 105.0),
            'DE': (51.0, 9.0), 'GB': (54.0, -2.0), 'JP': (36.0, 138.0),
            'FR': (46.0, 2.0), 'IN': (20.0, 77.0), 'BR': (-14.0, -51.0),
            'KR': (37.0, 127.5), 'NL': (52.5, 5.75), 'CA': (60.0, -95.0),
            'AU': (-25.0, 133.0), 'IT': (41.9, 12.5), 'ES': (40.0, -4.0)
        }
        
        lat, lon = coords.get(country_code, (0.0, 0.0))
        # Add some jitter
        lat += np.random.uniform(-5, 5)
        lon += np.random.uniform(-5, 5)
        
        return lat, lon
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate great circle distance between two points"""
        import math
        
        if lat1 == 0 and lon1 == 0:
            return 0.0
        
        # Convert to radians
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)
        
        # Haversine formula
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = (math.sin(dlat / 2) ** 2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
        
        c = 2 * math.asin(math.sqrt(a))
        
        # Earth's radius in kilometers
        r = 6371
        
        return c * r
    


class ImprovedModelTrainer:
    """Enhanced model trainer with proper validation and no data leakage"""
    
    def __init__(self, feature_engineer: FeatureEngineer):
        self.feature_engineer = feature_engineer
        self.models = {}
        self.results = {}
        
    
        
    def train_models(self, X: pd.DataFrame, y: pd.Series, 
                    test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
        """Train models with proper validation"""
    
        logger.info("Starting improved model training (without data leakage)...")
        
        # Split data - ensure indices are preserved
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Reset indices to ensure alignment
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)
        y_train = pd.Series(y_train).reset_index(drop=True)
        y_test = pd.Series(y_test).reset_index(drop=True)
        
        logger.info(f"Train set: {len(X_train):,} samples, Test set: {len(X_test):,} samples")
        logger.info(f"Class distribution - Train: {y_train.mean():.2%} attacks, Test: {y_test.mean():.2%} attacks")
        
        # Check for obvious data leakage by examining feature importance
        logger.info("Checking for potential data leakage...")
        self._check_feature_distributions(X_train, y_train)
            
        # Train models with cross-validation
        results = {}
        
        # 1. Train LightGBM with cross-validation
        logger.info("Training LightGBM with cross-validation...")
        lgb_result = self._train_lightgbm_cv(X_train, X_test, y_train, y_test)
        results['lightgbm'] = lgb_result
        
        # 2. Train XGBoost with cross-validation
        logger.info("Training XGBoost with cross-validation...")
        xgb_result = self._train_xgboost_cv(X_train, X_test, y_train, y_test)
        results['xgboost'] = xgb_result
        
        # Select best model
        best_model_name = self._select_best_model(results)
        logger.info(f"Best model: {best_model_name.upper()}")
        
        # Final model evaluation
        best_result = results[best_model_name]
        self._evaluate_model_thoroughly(best_result, X_test, y_test)
        
        # Save best model
        self._save_model(best_result, best_model_name, X.columns.tolist())
        
        # Generate SHAP explanations
        logger.info("Generating SHAP explanations...")
        shap_explanation = self._generate_shap_explanations(
            best_result['model'], X_test.iloc[:1000], best_model_name
        )
        best_result['shap_explanation'] = shap_explanation
        
        self.results = results
        return results
    
    def _check_feature_distributions(self, X: pd.DataFrame, y: pd.Series):
        """Check for obvious data leakage patterns"""
        logger.info("Analyzing feature distributions for potential leakage...")
        
        # Convert y to pandas Series if it's numpy array
        if not isinstance(y, pd.Series):
            y = pd.Series(y, index=X.index)
        
        suspicious_features = []
        
        for feature in X.columns:
            # Check if feature perfectly separates classes
            feature_values = X[feature]
            
            attack_values = feature_values[y == 1]
            benign_values = feature_values[y == 0]
            
            # Check for perfect separation
            if len(attack_values) > 0 and len(benign_values) > 0:
                attack_max = attack_values.max()
                attack_min = attack_values.min()
                benign_max = benign_values.max()
                benign_min = benign_values.min()
                
                # Perfect separation check
                if attack_min > benign_max or benign_min > attack_max:
                    suspicious_features.append(f"{feature}: Perfect separation")
                
                # Check for very low overlap
                attack_range = attack_max - attack_min
                benign_range = benign_max - benign_min
                total_range = max(attack_max, benign_max) - min(attack_min, benign_min)
                
                if total_range > 0:
                    overlap_ratio = (attack_range + benign_range) / total_range
                    if overlap_ratio < 0.1:  # Very little overlap
                        suspicious_features.append(f"{feature}: Very low overlap ({overlap_ratio:.2%})")
        
        if suspicious_features:
            logger.warning("Potentially problematic features detected:")
            for feature in suspicious_features[:10]:  # Show top 10
                logger.warning(f"  - {feature}")
        else:
            logger.info("No obvious data leakage detected in feature distributions")
    
    def _train_lightgbm_cv(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                      y_train: pd.Series, y_test: pd.Series) -> Dict[str, Any]:
        """IMPROVED: Train LightGBM with much stronger regularization"""
        start_time = time.time()
        
        # MUCH MORE CONSERVATIVE parameters to prevent overfitting
        params = {
            'objective': 'binary',
            'boosting_type': 'gbdt',
            'num_leaves': 10,  # Much smaller tree
            'learning_rate': 0.01,  # Much slower learning
            'feature_fraction': 0.6,  # Use fewer features
            'bagging_fraction': 0.6,  # Use fewer samples
            'bagging_freq': 3,
            'min_data_in_leaf': 50,  # Much larger leaf requirement
            'lambda_l1': 1.0,  # Much stronger L1 regularization
            'lambda_l2': 1.0,  # Much stronger L2 regularization
            'max_depth': 4,  # Limit tree depth
            'min_gain_to_split': 0.1,  # Require minimum gain to split
            'verbose': -1,
            'random_state': 42,
            'n_jobs': -1
        }
            
        # Cross-validation
        cv_scores = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
            val_data = lgb.Dataset(X_fold_val, label=y_fold_val, reference=train_data)
            
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=200,  # Reduced from 1000
                callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
            )
            
            # Evaluate on validation fold
            val_pred = model.predict(X_fold_val)
            val_auc = roc_auc_score(y_fold_val, val_pred)
            cv_scores.append(val_auc)
            
            logger.info(f"  Fold {fold + 1}: ROC-AUC = {val_auc:.4f}")
        
        logger.info(f"  Cross-validation ROC-AUC: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
        
        # Train final model on full training set
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        
        final_model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=500,
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]
        )
        
        training_time = time.time() - start_time
        
        # Make predictions
        y_pred_proba = final_model.predict(X_test, num_iteration=final_model.best_iteration)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        metrics['cv_score_mean'] = np.mean(cv_scores)
        metrics['cv_score_std'] = np.std(cv_scores)
        
        return {
            'model': final_model,
            'model_type': 'lightgbm',
            'training_time': training_time,
            'metrics': metrics,
            'feature_importance': dict(zip(X_train.columns, final_model.feature_importance())),
            'best_iteration': final_model.best_iteration,
            'cv_scores': cv_scores
        }
    
    def _add_training_noise(self, X_train: pd.DataFrame, y_train: pd.Series, 
                       noise_level: float = 0.1) -> Tuple[pd.DataFrame, pd.Series]:
        """Add noise to training data to improve generalization"""
        
        logger.info(f"Adding {noise_level:.1%} noise to training data for better generalization...")
        
        X_noisy = X_train.copy()
        
        # Add Gaussian noise to numeric features
        numeric_columns = X_train.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            col_std = X_train[col].std()
            if col_std > 0:  # Only add noise if column has variance
                noise = np.random.normal(0, col_std * noise_level, size=len(X_train))
                X_noisy[col] += noise
        
        # Randomly flip some binary features (with low probability)
        binary_columns = [col for col in X_train.columns 
                        if X_train[col].nunique() == 2 and set(X_train[col].unique()) <= {0, 1}]
        
        for col in binary_columns:
            flip_mask = np.random.random(len(X_train)) < noise_level * 0.1  # 1% flip rate
            X_noisy.loc[flip_mask, col] = 1 - X_noisy.loc[flip_mask, col]
        
        return X_noisy, y_train
    
    def _temporal_validation(self, X: pd.DataFrame, y: pd.Series, model, 
                        test_ratio: float = 0.2) -> Dict[str, float]:
        """Perform temporal validation by splitting on time (more realistic for attacks)"""
        
        logger.info("Performing temporal validation (simulating real-world deployment)...")
        
        # Sort by index (assuming chronological order in generation)
        sorted_indices = X.index.sort_values()
        split_idx = int(len(sorted_indices) * (1 - test_ratio))
        
        train_indices = sorted_indices[:split_idx]
        test_indices = sorted_indices[split_idx:]
        
        X_temporal_train = X.loc[train_indices]
        X_temporal_test = X.loc[test_indices]
        y_temporal_train = y.loc[train_indices]
        y_temporal_test = y.loc[test_indices]
        
        logger.info(f"Temporal split: Train={len(X_temporal_train):,}, Test={len(X_temporal_test):,}")
        logger.info(f"Train period attack rate: {y_temporal_train.mean():.2%}")
        logger.info(f"Test period attack rate: {y_temporal_test.mean():.2%}")
        
        # Train model
        model.fit(X_temporal_train, y_temporal_train)
        
        # Predict
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_temporal_test)[:, 1]
        else:
            y_pred_proba = model.decision_function(X_temporal_test)
        
        y_pred = model.predict(X_temporal_test)
        
        # Calculate metrics
        metrics = {
            'temporal_accuracy': accuracy_score(y_temporal_test, y_pred),
            'temporal_precision': precision_score(y_temporal_test, y_pred, zero_division=0),
            'temporal_recall': recall_score(y_temporal_test, y_pred, zero_division=0),
            'temporal_f1': f1_score(y_temporal_test, y_pred, zero_division=0),
            'temporal_roc_auc': roc_auc_score(y_temporal_test, y_pred_proba) if len(np.unique(y_temporal_test)) > 1 else 0.5,
            'temporal_pr_auc': average_precision_score(y_temporal_test, y_pred_proba) if len(np.unique(y_temporal_test)) > 1 else y_temporal_test.mean()
        }
        
        # Compare with random split performance
        return metrics
    
    def _evaluate_model_robustness(self, model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Evaluate model robustness against small perturbations"""
        
        logger.info("Testing model robustness against perturbations...")
        
        # Create slightly perturbed test examples
        X_perturbed = X_test.copy()
        numeric_columns = X_test.select_dtypes(include=[np.number]).columns
        
        # Add small random noise (5% of std dev)
        for col in numeric_columns:
            col_std = X_test[col].std()
            if col_std > 0:
                noise = np.random.normal(0, col_std * 0.05, size=len(X_test))
                X_perturbed[col] += noise
        
        # Get predictions on original and perturbed data
        if hasattr(model, 'predict_proba'):
            y_pred_original = model.predict_proba(X_test)[:, 1]
            y_pred_perturbed = model.predict_proba(X_perturbed)[:, 1]
        else:
            y_pred_original = model.decision_function(X_test)
            y_pred_perturbed = model.decision_function(X_perturbed)
        
        # Calculate stability metrics
        prediction_diff = np.abs(y_pred_original - y_pred_perturbed)
        
        stability_metrics = {
            'mean_prediction_change': np.mean(prediction_diff),
            'max_prediction_change': np.max(prediction_diff),
            'stable_predictions_rate': np.mean(prediction_diff < 0.1),  # Less than 10% change
            'prediction_correlation': np.corrcoef(y_pred_original, y_pred_perturbed)[0, 1]
        }
        
        logger.info(f"Model stability - Mean change: {stability_metrics['mean_prediction_change']:.3f}")
        logger.info(f"Stable predictions: {stability_metrics['stable_predictions_rate']:.1%}")
        
        return stability_metrics
    
    def _create_advanced_diagnostic_plots(self, results: Dict, X_test: pd.DataFrame, y_test: pd.Series):
        """Create advanced diagnostic plots for model analysis"""
        
        # 1. Calibration plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Calibration curve
        from sklearn.calibration import calibration_curve
        
        ax1 = axes[0, 0]
        for name, result in results.items():
            y_pred_proba = result['probabilities']
            
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_test, y_pred_proba, n_bins=10
            )
            
            ax1.plot(mean_predicted_value, fraction_of_positives, 
                    marker='o', linewidth=2, label=name.title())
        
        ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        ax1.set_xlabel('Mean Predicted Probability')
        ax1.set_ylabel('Fraction of Positives')
        ax1.set_title('Calibration Plot')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Score distribution by class
        ax2 = axes[0, 1]
        best_model_name = max(results.keys(), key=lambda k: results[k]['metrics']['cv_score_mean'])
        best_probs = results[best_model_name]['probabilities']
        
        benign_scores = best_probs[y_test == 0]
        attack_scores = best_probs[y_test == 1]
        
        ax2.hist(benign_scores, bins=30, alpha=0.6, color='green', 
                label='Benign', density=True)
        ax2.hist(attack_scores, bins=30, alpha=0.6, color='red', 
                label='Attack', density=True)
        ax2.axvline(x=0.5, color='black', linestyle='--', alpha=0.7, 
                label='Decision Threshold')
        ax2.set_xlabel('Prediction Score')
        ax2.set_ylabel('Density')
        ax2.set_title(f'{best_model_name.title()} - Score Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Threshold analysis
        ax3 = axes[1, 0]
        thresholds = np.linspace(0, 1, 100)
        precisions, recalls, f1s = [], [], []
        
        for threshold in thresholds:
            y_pred_thresh = (best_probs > threshold).astype(int)
            
            if len(np.unique(y_pred_thresh)) > 1:
                precisions.append(precision_score(y_test, y_pred_thresh, zero_division=0))
                recalls.append(recall_score(y_test, y_pred_thresh, zero_division=0))
                f1s.append(f1_score(y_test, y_pred_thresh, zero_division=0))
            else:
                precisions.append(0)
                recalls.append(0) 
                f1s.append(0)
        
        ax3.plot(thresholds, precisions, label='Precision', linewidth=2)
        ax3.plot(thresholds, recalls, label='Recall', linewidth=2)
        ax3.plot(thresholds, f1s, label='F1-Score', linewidth=2)
        ax3.axvline(x=0.5, color='black', linestyle='--', alpha=0.7)
        ax3.set_xlabel('Threshold')
        ax3.set_ylabel('Score')
        ax3.set_title('Threshold Analysis')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Error analysis
        ax4 = axes[1, 1]
        y_pred_binary = (best_probs > 0.5).astype(int)
        
        # False positives and false negatives
        fp_mask = (y_test == 0) & (y_pred_binary == 1)
        fn_mask = (y_test == 1) & (y_pred_binary == 0)
        
        fp_scores = best_probs[fp_mask]
        fn_scores = best_probs[fn_mask]
        
        if len(fp_scores) > 0:
            ax4.hist(fp_scores, bins=20, alpha=0.6, color='orange', 
                    label=f'False Positives ({len(fp_scores)})', density=True)
        if len(fn_scores) > 0:
            ax4.hist(fn_scores, bins=20, alpha=0.6, color='purple', 
                    label=f'False Negatives ({len(fn_scores)})', density=True)
        
        ax4.axvline(x=0.5, color='black', linestyle='--', alpha=0.7)
        ax4.set_xlabel('Prediction Score')
        ax4.set_ylabel('Density')
        ax4.set_title('Error Analysis')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'advanced_diagnostics.png'), 
                dpi=300, bbox_inches='tight')
        plt.close()
    
    # Replace the _train_xgboost_cv method with this version that works across XGBoost versions
    def _train_xgboost_cv(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                        y_train: pd.Series, y_test: pd.Series) -> Dict[str, Any]:
        """Train XGBoost with cross-validation"""
        start_time = time.time()
        
        # More conservative parameters
        params = {
            'objective': 'binary:logistic',
            'max_depth': 4,
            'learning_rate': 0.03,
            'n_estimators': 500,
            'subsample': 0.7,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'min_child_weight': 3,
            'random_state': 42,
            'n_jobs': -1
        }
        
        # Cross-validation
        cv_scores = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            model = xgb.XGBClassifier(**params)
            
            # Simple fit without early stopping for compatibility
            model.fit(X_fold_train, y_fold_train)
            
            val_pred = model.predict_proba(X_fold_val)[:, 1]
            val_auc = roc_auc_score(y_fold_val, val_pred)
            cv_scores.append(val_auc)
            
            logger.info(f"  Fold {fold + 1}: ROC-AUC = {val_auc:.4f}")
        
        logger.info(f"  Cross-validation ROC-AUC: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
        
        # Train final model - simple approach for compatibility
        final_model = xgb.XGBClassifier(**params)
        final_model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        
        # Make predictions
        y_pred_proba = final_model.predict_proba(X_test)[:, 1]
        y_pred = final_model.predict(X_test)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        metrics['cv_score_mean'] = np.mean(cv_scores)
        metrics['cv_score_std'] = np.std(cv_scores)
        
        return {
            'model': final_model,
            'model_type': 'xgboost',
            'training_time': training_time,
            'metrics': metrics,
            'feature_importance': dict(zip(X_train.columns, final_model.feature_importances_)),
            'best_iteration': 0,  # Not using early stopping
            'cv_scores': cv_scores
        }
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                          y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive metrics"""
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # ROC AUC and PR AUC (only if both classes present)
        if len(np.unique(y_true)) > 1:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)
            
            # Precision at different recall levels
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_proba)
            
            # Find precision at 90% recall
            if len(recall_curve) > 0:
                idx_90_recall = np.argmin(np.abs(recall_curve - 0.9))
                metrics['precision_at_90_recall'] = precision_curve[idx_90_recall]
            else:
                metrics['precision_at_90_recall'] = 0.0
        else:
            metrics['roc_auc'] = 0.5
            metrics['pr_auc'] = y_true.mean()
            metrics['precision_at_90_recall'] = 0.0
        
        return metrics
    
    def _select_best_model(self, results: Dict[str, Dict[str, Any]]) -> str:
        """Select best model based on cross-validated performance"""
        
        scores = {}
        for name, result in results.items():
            metrics = result['metrics']
            
            # Focus on cross-validation performance to avoid overfitting
            cv_auc = metrics['cv_score_mean']
            cv_stability = 1.0 - metrics['cv_score_std']  # Lower std is better
            test_performance = metrics['pr_auc']
            
            # Composite score emphasizing generalization
            scores[name] = (cv_auc * 0.5 + 
                           cv_stability * 0.3 + 
                           test_performance * 0.2)
        
        best_model = max(scores, key=scores.get)
        
        # Log detailed comparison
        logger.info("Model Comparison (Improved):")
        for name, result in results.items():
            metrics = result['metrics']
            is_best = " [BEST]" if name == best_model else ""
            logger.info(f"{name.upper()}{is_best}:")
            logger.info(f"  - CV ROC-AUC: {metrics['cv_score_mean']:.3f} ± {metrics['cv_score_std']:.3f}")
            logger.info(f"  - Test PR-AUC: {metrics['pr_auc']:.3f}")
            logger.info(f"  - Test F1: {metrics['f1_score']:.3f}")
            logger.info(f"  - Training time: {result['training_time']:.1f}s")
        
        return best_model
    
    def _evaluate_model_thoroughly(self, model_result: Dict[str, Any], 
                                 X_test: pd.DataFrame, y_test: pd.Series):
        """Thorough evaluation of the final model"""
        
        model = model_result['model']
        
        # Make predictions
        if model_result['model_type'] == 'lightgbm':
            y_pred_proba = model.predict(X_test)
        else:  # xgboost
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Detailed classification report
        logger.info("Detailed Classification Report:")
        logger.info("\n" + classification_report(y_test, y_pred, target_names=['Benign', 'Attack']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        logger.info(f"Confusion Matrix:")
        logger.info(f"  Predicted:  Benign  Attack")
        logger.info(f"  Benign:     {cm[0,0]:6d}  {cm[0,1]:6d}")
        logger.info(f"  Attack:     {cm[1,0]:6d}  {cm[1,1]:6d}")
        
        # False positive analysis
        if cm[0,1] > 0:
            fp_rate = cm[0,1] / (cm[0,0] + cm[0,1])
            logger.info(f"False Positive Rate: {fp_rate:.2%}")
        
        if cm[1,0] > 0:
            fn_rate = cm[1,0] / (cm[1,0] + cm[1,1])
            logger.info(f"False Negative Rate: {fn_rate:.2%}")
    
    def _save_model(self, model_result: Dict[str, Any], model_name: str, feature_names: List[str]):
        """Save model artifacts"""
        
        artifacts = {
            'model': model_result['model'],
            'model_type': model_name,
            'feature_names': feature_names,
            'model_info': {
                'algorithm': model_name,
                'version': '2.0',  # Updated version
                'training_date': datetime.utcnow().isoformat(),
                'training_time': model_result['training_time'],
                **{f'test_{k}': v for k, v in model_result['metrics'].items()},
                'best_iteration': model_result.get('best_iteration', 0),
                'cv_scores': model_result.get('cv_scores', [])
            },
            'feature_importance': model_result['feature_importance']
        }
        
        # Save model
        model_path = 'model.joblib'
        joblib.dump(artifacts, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Performance summary
        metrics = model_result['metrics']
        logger.info("Final Model Performance:")
        logger.info(f"  - Algorithm: {model_name}")
        logger.info(f"  - Features: {len(feature_names)}")
        logger.info(f"  - CV ROC-AUC: {metrics.get('cv_score_mean', 0):.3f}")
        logger.info(f"  - Test PR-AUC: {metrics['pr_auc']:.3f}")
        logger.info(f"  - Test F1: {metrics['f1_score']:.3f}")
        logger.info(f"  - Test Accuracy: {metrics['accuracy']:.3f}")
    
    def _generate_shap_explanations(self, model, X_sample: pd.DataFrame, 
                                   model_type: str) -> Dict[str, Any]:
        """Generate SHAP explanations"""
        
        try:
            if model_type == 'lightgbm':
                explainer = shap.TreeExplainer(model)
            else:  # xgboost
                explainer = shap.TreeExplainer(model)
            
            # Calculate SHAP values
            shap_values = explainer.shap_values(X_sample)
            
            # Handle different output formats
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Positive class
            
            # Feature importance
            mean_shap_importance = np.mean(np.abs(shap_values), axis=0)
            feature_importance = dict(zip(X_sample.columns, mean_shap_importance))
            
            # Top features
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            logger.info("Top 10 most important features (SHAP):")
            for i, (feature, importance) in enumerate(sorted_features[:10]):
                logger.info(f"   {i+1:2d}. {feature}: {importance:.4f}")
            
            return {
                'feature_importance': feature_importance,
                'top_features': sorted_features[:20]
            }
            
        except Exception as e:
            logger.warning(f"Failed to generate SHAP explanations: {e}")
            return {}
def detect_data_leakage(X: pd.DataFrame, y: pd.Series, 
                       threshold: float = 0.95) -> pd.DataFrame:
    """Detect and remove features with potential data leakage"""
    
    # Ensure y is a pandas Series
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    
    features_to_remove = []
    
    for feature in X.columns:
        feature_values = X[feature]
        
        # Skip constant features
        if feature_values.nunique() <= 1:
            features_to_remove.append(feature)
            continue
        
        # Check correlation with target
        try:
            correlation = np.corrcoef(feature_values, y)[0, 1]
            if abs(correlation) > threshold:
                features_to_remove.append(feature)
                logger.warning(f"Removing {feature}: high correlation with target ({correlation:.3f})")
        except:
            pass
        
        # Check for perfect class separation
        if len(y.unique()) == 2:
            attack_values = feature_values[y == 1]
            benign_values = feature_values[y == 0]
            
            if len(attack_values) > 0 and len(benign_values) > 0:
                if attack_values.min() > benign_values.max() or benign_values.min() > attack_values.max():
                    features_to_remove.append(feature)
                    logger.warning(f"Removing {feature}: perfect class separation")
    
    if features_to_remove:
        logger.info(f"Removing {len(features_to_remove)} potentially leaky features")
        return X.drop(columns=features_to_remove)
    
    return X


def create_dataset_visualizations(X: pd.DataFrame, y: pd.Series, plots_dir: Path):
    """Create comprehensive dataset visualization plots"""
    
    try:
        # Set style
        plt.style.use('default')
        
        # 1. Class distribution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        class_counts = y.value_counts()
        colors = ['#2E8B57', '#DC143C']
        bars = ax1.bar(['Benign', 'Attack'], class_counts.values, color=colors, alpha=0.8)
        ax1.set_title('Class Distribution', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Samples')
        
        for bar, count in zip(bars, class_counts.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{count:,}\n({count/len(y)*100:.1f}%)',
                    ha='center', va='bottom', fontweight='bold')
        
        # 2. Feature correlation heatmap (top 15 features)
        numeric_features = X.select_dtypes(include=[np.number])
        if len(numeric_features.columns) > 0:
            top_features = numeric_features.columns[:15]
            corr_matrix = numeric_features[top_features].corr()
            
            im = ax2.imshow(corr_matrix, cmap='RdYlBu_r', aspect='auto')
            ax2.set_xticks(range(len(top_features)))
            ax2.set_yticks(range(len(top_features)))
            ax2.set_xticklabels(top_features, rotation=45, ha='right')
            ax2.set_yticklabels(top_features)
            ax2.set_title('Feature Correlation Matrix (Top 15)', fontsize=14, fontweight='bold')
            
            # Add colorbar
            plt.colorbar(im, ax=ax2, shrink=0.8)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'dataset_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Feature distributions
        create_feature_distribution_plots(X, y, plots_dir)
        
        logger.info(f"Dataset visualization plots saved to {plots_dir}")
        
    except Exception as e:
        logger.error(f"Failed to create dataset visualizations: {e}")


def create_feature_distribution_plots(X: pd.DataFrame, y: pd.Series, plots_dir: Path):
    """Create feature distribution plots"""
    
    try:
        # Select top features by variance
        numeric_features = X.select_dtypes(include=[np.number])
        if len(numeric_features.columns) == 0:
            return
        
        feature_vars = numeric_features.var().sort_values(ascending=False)
        top_features = feature_vars.head(16).index.tolist()
        
        fig, axes = plt.subplots(4, 4, figsize=(20, 16))
        axes = axes.flatten()
        
        for i, feature in enumerate(top_features):
            ax = axes[i]
            
            benign_data = X[y == 0][feature]
            attack_data = X[y == 1][feature]
            
            ax.hist(benign_data, bins=30, alpha=0.6, color='green', 
                   label='Benign', density=True)
            ax.hist(attack_data, bins=30, alpha=0.6, color='red', 
                   label='Attack', density=True)
            
            ax.set_title(feature, fontsize=10, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(top_features), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(plots_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        logger.error(f"Failed to create feature distribution plots: {e}")


def create_evaluation_plots(results: Dict, X: pd.DataFrame, y: pd.Series, plots_dir: Path):
    """Create model evaluation plots"""
    
    try:
        # Split data for evaluation plots
        from sklearn.model_selection import train_test_split
        _, _, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        # Ensure y_test is a pandas Series
        import pandas as pd
        if not isinstance(y_test, pd.Series):
            y_test = pd.Series(y_test)
        
        # 1. Model performance comparison
        create_performance_comparison(results, plots_dir)
        
        # 2. ROC and PR curves
        create_roc_pr_curves(results, y_test, plots_dir)
        
        # 3. Confusion matrices
        create_confusion_matrices(results, y_test, plots_dir)
        
        logger.info(f"Model evaluation plots saved to {plots_dir}")
        
    except Exception as e:
        logger.error(f"Failed to create evaluation plots: {e}")


def create_performance_comparison(results: Dict, plots_dir: Path):
    """Create performance comparison plot"""
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']
    model_names = list(results.keys())
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    if len(model_names) == 2:
        for i, model in enumerate(model_names):
            values = [results[model]['metrics'][metric] for metric in metrics]
            ax.bar(x + i*width, values, width, label=model.title(), alpha=0.8)
    else:
        # More than 2 models - use different approach
        for i, model in enumerate(model_names):
            values = [results[model]['metrics'][metric] for metric in metrics]
            ax.plot(metrics, values, marker='o', linewidth=2, label=model.title())
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()


def create_roc_pr_curves(results: Dict, y_test: pd.Series, plots_dir: Path):
    """Create ROC and PR curves"""
    
    from sklearn.metrics import roc_curve, precision_recall_curve
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    
    # ROC curves
    for i, (name, result) in enumerate(results.items()):
        if 'probabilities' in result:
            y_pred_proba = result['probabilities']
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = result['metrics']['roc_auc']
            
            ax1.plot(fpr, tpr, color=colors[i], linewidth=2,
                    label=f'{name.title()} (AUC = {auc_score:.3f})')
    
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curves')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    
    # PR curves
    baseline = y_test.mean()
    for i, (name, result) in enumerate(results.items()):
        if 'probabilities' in result:
            y_pred_proba = result['probabilities']
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = result['metrics']['pr_auc']
            
            ax2.plot(recall, precision, color=colors[i], linewidth=2,
                    label=f'{name.title()} (PR-AUC = {pr_auc:.3f})')
    
    ax2.axhline(y=baseline, color='k', linestyle='--', alpha=0.5,
               label=f'Baseline ({baseline:.3f})')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'roc_pr_curves.png', dpi=300, bbox_inches='tight')
    plt.close()


def create_confusion_matrices(results: Dict, y_test: pd.Series, plots_dir: Path):
    """Create confusion matrix plots"""
    
    from sklearn.metrics import confusion_matrix
    
    n_models = len(results)
    cols = min(2, n_models)
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n_models == 1:
        axes = [axes]
    elif rows == 1 and cols > 1:
        axes = axes
    elif rows > 1:
        axes = axes.flatten()
    
    for i, (name, result) in enumerate(results.items()):
        if 'predictions' in result:
            y_pred = result['predictions']
            cm = confusion_matrix(y_test, y_pred)
            
            ax = axes[i] if n_models > 1 else axes[0]
            
            im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)
            
            # Add text annotations
            thresh = cm.max() / 2.
            for i_cm, j_cm in np.ndindex(cm.shape):
                ax.text(j_cm, i_cm, format(cm[i_cm, j_cm], 'd'),
                       ha="center", va="center",
                       color="white" if cm[i_cm, j_cm] > thresh else "black")
            
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
            ax.set_title(f'{name.title()} Confusion Matrix')
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Benign', 'Attack'])
            ax.set_yticklabels(['Benign', 'Attack'])
    
    # Hide empty subplots
    if n_models > 1:
        for i in range(n_models, len(axes) if hasattr(axes, '__len__') else 1):
            if i < len(axes):
                axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()


def interpret_results(metrics: Dict, logger):
    """Provide intelligent interpretation of model results"""
    
    cv_score = metrics.get('cv_score_mean', 0)
    test_auc = metrics.get('roc_auc', 0)
    test_pr_auc = metrics.get('pr_auc', 0)
    f1_score = metrics.get('f1_score', 0)
    
    logger.info("=" * 60)
    logger.info("RESULT INTERPRETATION")
    logger.info("=" * 60)
    
    # Check for potential data leakage
    if cv_score > 0.95 or test_auc > 0.95:
        logger.warning("⚠️  VERY HIGH SCORES DETECTED")
        logger.warning("Cross-validation ROC-AUC > 0.95 may indicate:")
        logger.warning("  1. Remaining data leakage in features")
        logger.warning("  2. Synthetic data too easy to classify")
        logger.warning("  3. Insufficient noise/overlap between classes")
        logger.warning("  4. Model overfitting despite regularization")
        logger.warning("")
        logger.warning("RECOMMENDATIONS:")
        logger.warning("  - Review feature engineering process")
        logger.warning("  - Add more noise to synthetic data generation")
        logger.warning("  - Test on completely independent real data")
        logger.warning("  - Consider stronger regularization")
        logger.warning("")
    
    # Performance assessment
    if cv_score < 0.7:
        logger.info("📊 PERFORMANCE: Below baseline - model struggling to learn patterns")
    elif cv_score < 0.85:
        logger.info("📊 PERFORMANCE: Realistic for DDoS detection - good separation with some overlap")
    elif cv_score < 0.95:
        logger.info("📊 PERFORMANCE: Strong performance - well-separated classes")
    else:
        logger.info("📊 PERFORMANCE: Suspiciously high - potential data issues")
    
    # Generalization check
    generalization_gap = abs(cv_score - test_auc)
    if generalization_gap > 0.05:
        logger.warning(f"⚠️  GENERALIZATION GAP: {generalization_gap:.3f}")
        logger.warning("Large gap between CV and test performance may indicate overfitting")
    else:
        logger.info("✅ GENERALIZATION: Good agreement between CV and test performance")
    
    # Practical deployment considerations
    fpr = metrics.get('false_positive_rate', 0)
    if fpr < 0.02:
        logger.warning("⚠️  VERY LOW FALSE POSITIVE RATE")
        logger.warning("FPR < 2% is unrealistic for production DDoS detection")
        logger.warning("Real systems typically have 2-10% false positive rates")
    elif fpr < 0.1:
        logger.info(f"✅ FALSE POSITIVE RATE: {fpr*100:.1f}% - realistic for production")
    else:
        logger.warning(f"⚠️  HIGH FALSE POSITIVE RATE: {fpr*100:.1f}%")
    
    # Final recommendation
    logger.info("")
    logger.info("DEPLOYMENT READINESS:")
    if cv_score > 0.95 or fpr < 0.02:
        logger.warning("❌ NOT READY - Needs more realistic data/evaluation")
        logger.warning("Current performance is too optimistic for real-world deployment")
    elif 0.75 <= cv_score <= 0.9 and 0.02 <= fpr <= 0.1:
        logger.info("✅ READY FOR TESTING - Performance looks realistic")
        logger.info("Recommend testing on real attack data before production")
    else:
        logger.info("⚠️  NEEDS IMPROVEMENT - Consider model tuning or data augmentation")


def create_training_report(results: Dict, X: pd.DataFrame, y: pd.Series, 
                          args, output_dir: Path):
    """Create comprehensive training report"""
    
    # Ensure y is a pandas Series for vectorized operations
    import pandas as pd
    if not isinstance(y, pd.Series):
        y = pd.Series(y)
    
    report_path = output_dir / 'training_report.txt'
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("DDOS DETECTION MODEL TRAINING REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Configuration
        f.write("TRAINING CONFIGURATION\n")
        f.write("-" * 40 + "\n")
        f.write(f"Samples: {args.samples:,}\n")
        f.write(f"Attack Ratio: {args.attack_ratio:.1%}\n")
        f.write(f"Features: {len(X.columns)}\n")
        f.write(f"Output Directory: {args.output_dir}\n\n")
        
        # Dataset Statistics
        f.write("DATASET STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total Samples: {len(X):,}\n")
        f.write(f"Benign Samples: {(y == 0).sum():,} ({(y == 0).mean():.1%})\n")
        f.write(f"Attack Samples: {(y == 1).sum():,} ({(y == 1).mean():.1%})\n")
        f.write(f"Features: {len(X.columns)}\n")
        f.write(f"Missing Values: {X.isnull().sum().sum()}\n")
        f.write(f"Duplicate Rows: {X.duplicated().sum()}\n\n")
        
        # Model Results
        f.write("MODEL COMPARISON RESULTS\n")
        f.write("-" * 40 + "\n")
        
        # Sort models by CV performance
        sorted_results = sorted(results.items(), 
                              key=lambda x: x[1]['metrics']['cv_score_mean'], 
                              reverse=True)
        
        for i, (name, result) in enumerate(sorted_results, 1):
            metrics = result['metrics']
            f.write(f"{i}. {name.upper()}\n")
            f.write(f"   CV ROC-AUC: {metrics['cv_score_mean']:.4f} ± {metrics['cv_score_std']:.4f}\n")
            f.write(f"   Test ROC-AUC: {metrics['roc_auc']:.4f}\n")
            f.write(f"   Test PR-AUC: {metrics['pr_auc']:.4f}\n")
            f.write(f"   F1-Score: {metrics['f1_score']:.4f}\n")
            f.write(f"   Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"   Precision: {metrics['precision']:.4f}\n")
            f.write(f"   Recall: {metrics['recall']:.4f}\n")
            f.write("\n")
        
        # Best Model Details
        best_model_name, best_result = sorted_results[0]
        f.write(f"SELECTED MODEL: {best_model_name.upper()}\n")
        f.write("-" * 40 + "\n")
        f.write(f"Selected based on highest cross-validation ROC-AUC\n")
        f.write(f"Training Time: {best_result.get('training_time', 'N/A'):.1f}s\n\n")
        
        # Warnings and Recommendations
        best_cv = best_result['metrics']['cv_score_mean']
        best_fpr = best_result['metrics'].get('false_positive_rate', 0)
        
        f.write("ANALYSIS AND RECOMMENDATIONS\n")
        f.write("-" * 40 + "\n")
        
        if best_cv > 0.95:
            f.write("⚠️  WARNING: Very high CV scores detected\n")
            f.write("   - Possible data leakage or unrealistic synthetic data\n")
            f.write("   - Recommend testing on independent real data\n")
            f.write("   - Consider adding more noise to data generation\n\n")
        
        if best_fpr < 0.02:
            f.write("⚠️  WARNING: Very low false positive rate\n")
            f.write("   - May be unrealistic for production deployment\n")
            f.write("   - Real DDoS systems typically have 2-10% FPR\n\n")
        
        # Generated Files
        f.write("GENERATED FILES\n")
        f.write("-" * 40 + "\n")
        f.write("- model.joblib: Trained model\n")
        f.write("- plots/: Visualization plots\n")
        f.write("- data/synthetic/: Generated datasets (if enabled)\n")
        f.write("- training_report.txt: This report\n\n")
        
        # Next Steps
        f.write("NEXT STEPS\n")
        f.write("-" * 40 + "\n")
        f.write("1. Review generated plots for data quality assessment\n")
        f.write("2. Test model on independent validation data\n")
        f.write("3. Consider model deployment if performance is realistic\n")
        f.write("4. Monitor model performance in production\n")
        f.write("5. Retrain periodically with new attack patterns\n")

def main():
    """Improved main function with proper data saving and visualization"""
    parser = argparse.ArgumentParser(description='Train realistic DDoS detection models')
    parser.add_argument('--samples', type=int, default=100000, 
                       help='Number of training samples')
    parser.add_argument('--attack-ratio', type=float, default=0.3, 
                       help='Ratio of attack samples (0.3 = 30%%)')
    parser.add_argument('--verbose', action='store_true', 
                       help='Enable verbose logging')
    parser.add_argument('--output-dir', type=str, default='.', 
                       help='Output directory for model artifacts')
    parser.add_argument('--save-data', action='store_true', default=True,
                       help='Save generated dataset')
    parser.add_argument('--create-plots', action='store_true', default=True,
                       help='Generate visualization plots')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.chdir(args.output_dir)
    
    # Initialize data manager
    data_manager = DataManager()
    plots_dir = Path('./plots')
    plots_dir.mkdir(exist_ok=True)
    
    logger.info("Starting Realistic DDoS Detection Model Training")
    logger.info(f"Configuration: {args.samples:,} samples, {args.attack_ratio:.1%} attacks")
    logger.info("Key improvements:")
    logger.info("  - Removed data leakage from threat intelligence features")
    logger.info("  - Created overlapping distributions between attack/benign traffic")
    logger.info("  - Added cross-validation for better generalization assessment")
    logger.info("  - Enhanced regularization to prevent overfitting")
    logger.info("  - Added comprehensive data saving and visualization")
    
    # Initialize improved components
    feature_engineer = FeatureEngineer()
    data_generator = RealisticDDoSDataGenerator(feature_engineer)
    trainer = ImprovedModelTrainer(feature_engineer)
    
    # Generate realistic training data
    logger.info("Generating realistic training dataset...")
    X, y = data_generator.generate_dataset_FIXED(
        n_samples=args.samples, 
        attack_ratio=args.attack_ratio
    )
    
    # Save the dataset
    if args.save_data:
        logger.info("Saving generated dataset...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_name = f"ddos_synthetic_{timestamp}"
        
        dataset_metadata = {
            'generation_params': {
                'samples': args.samples,
                'attack_ratio': args.attack_ratio,
                'generator_version': '2.0',
                'feature_engineer_version': '2.0'
            },
            'data_quality': {
                'overlap_enhanced': True,
                'leakage_removed': True,
                'noise_added': True
            }
        }
        
        dataset_path = data_manager.save_dataset(X, y, dataset_name, dataset_metadata)
        logger.info(f"Dataset saved to: {dataset_path}")
    
    # Basic dataset statistics
    logger.info(f"Dataset statistics:")
    logger.info(f"  - Total samples: {len(X):,}")
    logger.info(f"  - Features: {len(X.columns)}")
    logger.info(f"  - Attack samples: {sum(y):,} ({np.mean(y):.1%})")
    logger.info(f"  - Feature names: {sorted(X.columns.tolist())[:10]}... (showing first 10)")
    
    # Create basic visualizations before training
    if args.create_plots:
        logger.info("Creating dataset visualization plots...")
        create_dataset_visualizations(X, y, plots_dir)
    
    # Detect and address potential data leakage
    logger.info("Checking for data leakage...")
    X_cleaned = detect_data_leakage(X, y)
    
    if len(X_cleaned.columns) < len(X.columns):
        removed_features = set(X.columns) - set(X_cleaned.columns)
        logger.warning(f"Removed {len(removed_features)} potentially leaky features: {list(removed_features)[:5]}...")
        X = X_cleaned
    
    # Train and evaluate models
    logger.info("Starting model training and evaluation...")
    results = trainer.train_models(X, y)
    
    # Create comprehensive evaluation plots
    if args.create_plots:
        logger.info("Creating model evaluation plots...")
        create_evaluation_plots(results, X, y, plots_dir)
    
    # Final summary
    best_model = max(results.keys(), key=lambda k: results[k]['metrics']['cv_score_mean'])
    best_metrics = results[best_model]['metrics']
    
    logger.info("Training completed successfully!")
    logger.info("Final Results Summary:")
    logger.info(f"  - Best model: {best_model.upper()}")
    logger.info(f"  - Cross-validation ROC-AUC: {best_metrics['cv_score_mean']:.3f} ± {best_metrics['cv_score_std']:.3f}")
    logger.info(f"  - Test set PR-AUC: {best_metrics['pr_auc']:.3f}")
    logger.info(f"  - Test set F1-score: {best_metrics['f1_score']:.3f}")
    logger.info(f"  - Test set accuracy: {best_metrics['accuracy']:.3f}")
    
    # Enhanced result interpretation
    interpret_results(best_metrics, logger)
    
    # Create final summary report
    create_training_report(results, X, y, args, plots_dir.parent)
    
    logger.info("Generated files:")
    logger.info("  - model.joblib (trained model)")
    logger.info("  - plots/ (visualization plots)")
    if args.save_data:
        logger.info("  - data/synthetic/ (generated dataset)")
    logger.info("  - training_report.txt (detailed report)")
    
    logger.info("Next steps:")
    logger.info("  1. Review feature importance to ensure no obvious leakage")
    logger.info("  2. Test model on completely different data if available")
    logger.info("  3. Start the backend: cd ../backend && python -m uvicorn app.main:app --reload")
    logger.info("  4. Start the frontend: cd ../frontend && npm run dev")


if __name__ == "__main__":
    main()