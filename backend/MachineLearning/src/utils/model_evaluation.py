"""
Advanced Model Evaluation for DDoS Detection System
Comprehensive evaluation metrics, statistical tests, and performance analysis
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union, Callable
import logging
from datetime import datetime, timedelta
import time
import warnings
from dataclasses import dataclass, asdict
from collections import defaultdict
import json
warnings.filterwarnings('ignore')
import torch
# Core ML libraries
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
    matthews_corrcoef, balanced_accuracy_score, cohen_kappa_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight

# Statistical libraries
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
import scipy.stats as stats

# Specialized evaluation
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Time series evaluation
from sklearn.model_selection import TimeSeriesSplit

logger = logging.getLogger(__name__)

@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    # Basic classification metrics
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    
    # Advanced metrics
    balanced_accuracy: float
    matthews_corrcoef: float
    cohen_kappa: float
    
    # Confusion matrix elements
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    
    # Performance metrics
    prediction_time_ms: float
    throughput_rps: float
    
    # Model-specific metrics
    calibration_error: float
    confidence_interval: Tuple[float, float]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

@dataclass
class CrossValidationResults:
    """Cross-validation results container"""
    cv_scores: List[float]
    mean_score: float
    std_score: float
    confidence_interval: Tuple[float, float]
    fold_details: List[Dict[str, Any]]

@dataclass
class StatisticalTests:
    """Statistical significance test results"""
    mcnemar_pvalue: Optional[float]
    paired_ttest_pvalue: Optional[float] 
    wilcoxon_pvalue: Optional[float]
    effect_size: Optional[float]
    significance_level: float = 0.05

class ModelEvaluator:
    """Comprehensive model evaluation system"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.baseline_models = {}
        self.evaluation_history = []
        
        # Evaluation thresholds
        self.thresholds = {
            'excellent': {'accuracy': 0.95, 'f1': 0.90, 'precision': 0.90, 'recall': 0.90},
            'good': {'accuracy': 0.90, 'f1': 0.85, 'precision': 0.85, 'recall': 0.85},
            'fair': {'accuracy': 0.80, 'f1': 0.75, 'precision': 0.75, 'recall': 0.75}
        }
        
        # Performance requirements for DDoS detection
        self.performance_requirements = {
            'max_latency_ms': 100,
            'min_throughput_rps': 1000,
            'min_accuracy': 0.90,
            'min_recall': 0.95,  # High recall critical for security
            'max_false_positive_rate': 0.05
        }
        
        logger.info("Model evaluator initialized")
        
    def _safe_division(self, numerator: float, denominator: float, default: float = 0.0) -> float:
        """Safe division that handles zero denominators"""
        if abs(denominator) < 1e-10:
            return default
        return numerator / denominator

    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = "Model", 
                      X_train: Optional[pd.DataFrame] = None,
                      y_train: Optional[pd.Series] = None) -> EvaluationMetrics:
        """
        Comprehensive model evaluation
        
        Args:
            model: Trained model with predict and predict_proba methods
            X_test: Test features
            y_test: Test labels
            model_name: Name for the model
            X_train: Training features (for additional analysis)
            y_train: Training labels (for additional analysis)
            
        Returns:
            EvaluationMetrics object with comprehensive results
        """
        logger.info(f"Evaluating model: {model_name}")
        start_time = time.time()
        
        # Get predictions
        y_pred = self._get_predictions(model, X_test)
        y_proba = self._get_probabilities(model, X_test)
        
        # Calculate performance timing
        prediction_times = self._measure_prediction_latency(model, X_test.iloc[:100])
        throughput = self._measure_throughput(model, X_test.iloc[:1000])
        
        # Basic classification metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # ROC AUC and PR AUC
        if y_proba is not None and len(np.unique(y_test)) > 1:
            roc_auc = roc_auc_score(y_test, y_proba)
            pr_auc = average_precision_score(y_test, y_proba)
        else:
            roc_auc = 0.0
            pr_auc = 0.0
            logger.warning("Cannot calculate AUC metrics - no probabilities or single class")
        
        # Advanced metrics
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)
        kappa = cohen_kappa_score(y_test, y_pred)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        # Calibration error
        calibration_error = self._calculate_calibration_error(y_test, y_proba) if y_proba is not None else 0.0
        
        # Confidence interval for accuracy (using Wilson score interval)
        ci_lower, ci_upper = self._calculate_confidence_interval(accuracy, len(y_test))
        
        # Create metrics object
        metrics = EvaluationMetrics(
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            roc_auc=roc_auc,
            pr_auc=pr_auc,
            balanced_accuracy=balanced_acc,
            matthews_corrcoef=mcc,
            cohen_kappa=kappa,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            prediction_time_ms=np.mean(prediction_times),
            throughput_rps=throughput,
            calibration_error=calibration_error,
            confidence_interval=(ci_lower, ci_upper)
        )
        
        # Log results
        evaluation_time = time.time() - start_time
        logger.info(f"Model evaluation completed in {evaluation_time:.2f}s")
        
        self._log_evaluation_results(model_name, metrics)
        
        # Store in history
        self.evaluation_history.append({
            'model_name': model_name,
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics.to_dict(),
            'evaluation_time_s': evaluation_time
        })
        
        return metrics
    
    def compare_models(self, models_results: Dict[str, EvaluationMetrics]) -> Dict[str, Any]:
        """
        Compare multiple models and provide recommendations
        
        Args:
            models_results: Dictionary mapping model names to EvaluationMetrics
            
        Returns:
            Comparison analysis and recommendations
        """
        logger.info(f"Comparing {len(models_results)} models")
        
        if len(models_results) < 2:
            logger.warning("Need at least 2 models for comparison")
            return {}
        
        comparison = {
            'models_compared': list(models_results.keys()),
            'best_overall': None,
            'best_by_metric': {},
            'recommendations': [],
            'performance_ranking': [],
            'statistical_significance': {}
        }
        
        # Find best model for each metric
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']
        
        for metric in metrics_to_compare:
            best_model = max(models_results.keys(), 
                           key=lambda x: getattr(models_results[x], metric))
            comparison['best_by_metric'][metric] = {
                'model': best_model,
                'value': getattr(models_results[best_model], metric)
            }
        
        # Overall ranking based on weighted score
        weights = {
            'accuracy': 0.15,
            'precision': 0.15, 
            'recall': 0.25,  # Higher weight for recall in security context
            'f1_score': 0.20,
            'roc_auc': 0.15,
            'prediction_time_ms': -0.10  # Negative weight (lower is better)
        }
        
        model_scores = {}
        for model_name, metrics in models_results.items():
            score = 0
            for metric, weight in weights.items():
                value = getattr(metrics, metric)
                if metric == 'prediction_time_ms':
                    # Normalize latency (lower is better)
                    max_latency = max(getattr(m, metric) for m in models_results.values())
                    normalized_value = 1 - (self._safe_division(value, max_latency, 0.0)) if max_latency > 0 else 1
                else:
                    normalized_value = value
                score += weight * normalized_value
            model_scores[model_name] = score
        
        # Rank models
        ranked_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)
        comparison['performance_ranking'] = ranked_models
        comparison['best_overall'] = ranked_models[0][0]
        
        # Generate recommendations
        best_model_metrics = models_results[comparison['best_overall']]
        comparison['recommendations'] = self._generate_recommendations(
            comparison['best_overall'], best_model_metrics, models_results
        )
        
        logger.info(f"Model comparison complete. Best overall: {comparison['best_overall']}")
        return comparison
    
    def cross_validate_model(self, model: Any, X: pd.DataFrame, y: pd.Series,
                           cv_folds: int = 5, scoring: str = 'f1') -> CrossValidationResults:
        """
        Perform cross-validation evaluation
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            cv_folds: Number of CV folds
            scoring: Scoring metric
            
        Returns:
            CrossValidationResults object
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation")
        
        # Use stratified K-fold for imbalanced data
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        # Calculate statistics
        mean_score = np.mean(cv_scores)
        std_score = np.std(cv_scores)
        
        # Calculate confidence interval
        confidence_level = 0.95
        alpha = 1 - confidence_level
        t_value = stats.t.ppf(1 - alpha/2, cv_folds - 1)
        margin_error = t_value * (self._safe_division(std_score, np.sqrt(cv_folds), 0.0))
        ci_lower = mean_score - margin_error
        ci_upper = mean_score + margin_error
        
        # Detailed fold results
        fold_details = []
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train and evaluate
            model_fold = model.__class__(**model.get_params()) if hasattr(model, 'get_params') else model
            model_fold.fit(X_fold_train, y_fold_train)
            
            y_pred = model_fold.predict(X_fold_val)
            fold_score = f1_score(y_fold_val, y_pred) if scoring == 'f1' else accuracy_score(y_fold_val, y_pred)
            
            fold_details.append({
                'fold': fold_idx + 1,
                'score': fold_score,
                'train_size': len(train_idx),
                'val_size': len(val_idx),
                'val_attack_ratio': y_fold_val.mean()
            })
        
        results = CrossValidationResults(
            cv_scores=cv_scores.tolist(),
            mean_score=mean_score,
            std_score=std_score,
            confidence_interval=(ci_lower, ci_upper),
            fold_details=fold_details
        )
        
        logger.info(f"Cross-validation complete: {mean_score:.4f} ± {std_score:.4f}")
        return results
    
    def evaluate_model_fairness(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                              sensitive_features: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Evaluate model fairness across different groups
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            sensitive_features: List of sensitive feature columns
            
        Returns:
            Fairness evaluation results
        """
        logger.info("Evaluating model fairness")
        
        fairness_results = {
            'overall_metrics': {},
            'group_metrics': {},
            'fairness_metrics': {},
            'recommendations': []
        }
        
        # Get overall predictions
        y_pred = self._get_predictions(model, X_test)
        
        # Overall metrics
        fairness_results['overall_metrics'] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        }
        
        # If no sensitive features provided, try to identify them
        if sensitive_features is None:
            # Look for potential demographic features
            potential_sensitive = []
            for col in X_test.columns:
                if any(keyword in col.lower() for keyword in ['gender', 'race', 'age', 'country', 'region']):
                    potential_sensitive.append(col)
            sensitive_features = potential_sensitive[:3]  # Limit to top 3
        
        if not sensitive_features:
            logger.info("No sensitive features found for fairness analysis")
            return fairness_results
        
        # Evaluate fairness for each sensitive feature
        for feature in sensitive_features:
            if feature in X_test.columns:
                feature_groups = X_test[feature].value_counts()
                group_metrics = {}
                
                for group_value in feature_groups.index[:5]:  # Top 5 groups
                    mask = X_test[feature] == group_value
                    if mask.sum() < 10:  # Skip small groups
                        continue
                    
                    y_test_group = y_test[mask]
                    y_pred_group = y_pred[mask]
                    
                    group_metrics[str(group_value)] = {
                        'size': mask.sum(),
                        'accuracy': accuracy_score(y_test_group, y_pred_group),
                        'precision': precision_score(y_test_group, y_pred_group, zero_division=0),
                        'recall': recall_score(y_test_group, y_pred_group, zero_division=0),
                        'f1_score': f1_score(y_test_group, y_pred_group, zero_division=0),
                        'positive_rate': y_pred_group.mean()
                    }
                
                fairness_results['group_metrics'][feature] = group_metrics
                
                # Calculate fairness metrics
                if len(group_metrics) >= 2:
                    accuracies = [metrics['accuracy'] for metrics in group_metrics.values()]
                    positive_rates = [metrics['positive_rate'] for metrics in group_metrics.values()]
                    
                    fairness_results['fairness_metrics'][feature] = {
                        'accuracy_difference': max(accuracies) - min(accuracies),
                        'demographic_parity_difference': max(positive_rates) - min(positive_rates),
                        'accuracy_ratio': self._safe_division(min(accuracies), max(accuracies), 0.0)  if max(accuracies) > 0 else 0,
                        'equalized_odds_difference': self._calculate_equalized_odds_diff(
                            y_test, y_pred, X_test[feature], list(group_metrics.keys())
                        )
                    }
        
        # Generate fairness recommendations
        fairness_results['recommendations'] = self._generate_fairness_recommendations(
            fairness_results['fairness_metrics']
        )
        
        logger.info("Fairness evaluation complete")
        return fairness_results
    
    def evaluate_model_robustness(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                                noise_levels: List[float] = [0.01, 0.05, 0.1]) -> Dict[str, Any]:
        """
        Evaluate model robustness to input perturbations
        
        Args:
            model: Trained model
            X_test: Clean test data
            y_test: Test labels
            noise_levels: List of noise levels to test
            
        Returns:
            Robustness evaluation results
        """
        logger.info("Evaluating model robustness")
        
        # Get baseline performance
        baseline_pred = self._get_predictions(model, X_test)
        baseline_accuracy = accuracy_score(y_test, baseline_pred)
        
        robustness_results = {
            'baseline_accuracy': baseline_accuracy,
            'noise_robustness': {},
            'adversarial_robustness': {},
            'feature_importance_stability': {}
        }
        
        # Test robustness to Gaussian noise
        numeric_features = X_test.select_dtypes(include=[np.number]).columns
        
        for noise_level in noise_levels:
            logger.info(f"Testing robustness at noise level: {noise_level}")
            
            # Add Gaussian noise
            X_noisy = X_test.copy()
            for col in numeric_features:
                noise = np.random.normal(0, noise_level * X_test[col].std(), len(X_test))
                X_noisy[col] = X_test[col] + noise
            
            # Evaluate with noisy data
            noisy_pred = self._get_predictions(model, X_noisy)
            noisy_accuracy = accuracy_score(y_test, noisy_pred)
            
            # Calculate stability metrics
            prediction_stability = np.mean(baseline_pred == noisy_pred)
            
            robustness_results['noise_robustness'][noise_level] = {
                'accuracy': noisy_accuracy,
                'accuracy_drop': baseline_accuracy - noisy_accuracy,
                'prediction_stability': prediction_stability
            }
        
        # Test feature importance stability
        if hasattr(model, 'feature_importances_'):
            original_importance = model.feature_importances_
            importance_variations = []
            
            for _ in range(5):  # Multiple bootstrap samples
                # Bootstrap sample
                bootstrap_idx = np.random.choice(len(X_test), len(X_test), replace=True)
                X_bootstrap = X_test.iloc[bootstrap_idx]
                y_bootstrap = y_test.iloc[bootstrap_idx]
                
                # Retrain model on bootstrap sample
                bootstrap_model = model.__class__(**model.get_params())
                bootstrap_model.fit(X_bootstrap, y_bootstrap)
                
                # Calculate importance correlation
                if hasattr(bootstrap_model, 'feature_importances_'):
                    importance_corr = np.corrcoef(original_importance, 
                                                bootstrap_model.feature_importances_)[0, 1]
                    importance_variations.append(importance_corr)
            
            if importance_variations:
                robustness_results['feature_importance_stability'] = {
                    'mean_correlation': np.mean(importance_variations),
                    'std_correlation': np.std(importance_variations),
                    'min_correlation': np.min(importance_variations)
                }
        
        logger.info("Robustness evaluation complete")
        return robustness_results
    
    def evaluate_temporal_stability(self, model: Any, X: pd.DataFrame, y: pd.Series,
                                  timestamp_col: str = 'timestamp') -> Dict[str, Any]:
        """
        Evaluate model performance over time
        
        Args:
            model: Trained model
            X: Features with timestamp
            y: Labels
            timestamp_col: Name of timestamp column
            
        Returns:
            Temporal stability analysis
        """
        logger.info("Evaluating temporal stability")
        
        if timestamp_col not in X.columns:
            logger.warning(f"Timestamp column '{timestamp_col}' not found")
            return {}
        
        # Convert to datetime if needed
        timestamps = pd.to_datetime(X[timestamp_col])
        
        # Sort by time
        time_order = timestamps.argsort()
        X_sorted = X.iloc[time_order]
        y_sorted = y.iloc[time_order]
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        temporal_scores = []
        
        for train_idx, test_idx in tscv.split(X_sorted):
            X_train_temp = X_sorted.iloc[train_idx].drop(columns=[timestamp_col])
            X_test_temp = X_sorted.iloc[test_idx].drop(columns=[timestamp_col])
            y_train_temp = y_sorted.iloc[train_idx]
            y_test_temp = y_sorted.iloc[test_idx]
            
            # Train and evaluate
            temp_model = model.__class__(**model.get_params())
            temp_model.fit(X_train_temp, y_train_temp)
            
            y_pred_temp = temp_model.predict(X_test_temp)
            score = f1_score(y_test_temp, y_pred_temp)
            temporal_scores.append(score)
        
        # Performance over time windows
        time_windows = pd.cut(timestamps, bins=10)  # 10 time windows
        window_performance = {}
        
        X_no_time = X.drop(columns=[timestamp_col])
        
        for window in time_windows.cat.categories:
            mask = time_windows == window
            if mask.sum() < 10:  # Skip small windows
                continue
            
            X_window = X_no_time[mask]
            y_window = y[mask]
            
            if len(X_window) > 0:
                y_pred_window = model.predict(X_window)
                window_performance[str(window)] = {
                    'sample_count': len(X_window),
                    'accuracy': accuracy_score(y_window, y_pred_window),
                    'f1_score': f1_score(y_window, y_pred_window),
                    'attack_rate': y_window.mean()
                }
        
        temporal_results = {
            'time_series_cv_scores': temporal_scores,
            'mean_temporal_score': np.mean(temporal_scores),
            'temporal_stability_score': 1 - np.std(temporal_scores),  # Higher = more stable
            'window_performance': window_performance,
            'performance_trend': self._calculate_performance_trend(window_performance)
        }
        
        logger.info("Temporal stability evaluation complete")
        return temporal_results
    
    def benchmark_against_baselines(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                                  model_name: str = "Model") -> Dict[str, Any]:
        """
        Benchmark model against baseline classifiers
        
        Args:
            model: Model to benchmark
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Benchmark comparison results
        """
        logger.info(f"Benchmarking {model_name} against baselines")
        
        # Create baseline models
        baselines = {
            'Random': DummyClassifier(strategy='uniform', random_state=self.random_state),
            'Most Frequent': DummyClassifier(strategy='most_frequent', random_state=self.random_state),
            'Stratified': DummyClassifier(strategy='stratified', random_state=self.random_state)
        }
        
        # Add simple rule-based baseline for DDoS detection
        if 'packet_rate' in X_test.columns or any('rate' in col for col in X_test.columns):
            # Simple threshold-based detector
            rate_col = next((col for col in X_test.columns if 'rate' in col), X_test.columns[0])
            threshold = X_test[rate_col].quantile(0.9)  # Top 10% as attacks
            baselines['Threshold'] = ThresholdClassifier(feature=rate_col, threshold=threshold)
        
        # Evaluate all models
        results = {}
        
        # Evaluate main model
        main_pred = self._get_predictions(model, X_test)
        results[model_name] = {
            'accuracy': accuracy_score(y_test, main_pred),
            'precision': precision_score(y_test, main_pred, zero_division=0),
            'recall': recall_score(y_test, main_pred, zero_division=0),
            'f1_score': f1_score(y_test, main_pred, zero_division=0)
        }
        
        # Evaluate baselines
        for baseline_name, baseline_model in baselines.items():
            try:
                if baseline_name == 'Threshold':
                    baseline_pred = baseline_model.predict(X_test)
                else:
                    # Fit baseline on training distribution (approximate with test data)
                    baseline_model.fit(X_test, y_test)  # Dummy classifiers don't really learn
                    baseline_pred = baseline_model.predict(X_test)
                
                results[baseline_name] = {
                    'accuracy': accuracy_score(y_test, baseline_pred),
                    'precision': precision_score(y_test, baseline_pred, zero_division=0),
                    'recall': recall_score(y_test, baseline_pred, zero_division=0),
                    'f1_score': f1_score(y_test, baseline_pred, zero_division=0)
                }
            except Exception as e:
                logger.warning(f"Failed to evaluate baseline {baseline_name}: {e}")
                continue
        
        # Calculate improvements over baselines
        best_baseline = max(results.keys() - {model_name}, 
                           key=lambda x: results[x]['f1_score'])
        
        improvement_analysis = {
            'best_baseline': best_baseline,
            'improvements': {},
            'relative_improvement': {}
        }
        
        for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
            baseline_score = results[best_baseline][metric]
            model_score = results[model_name][metric]
            
            improvement_analysis['improvements'][metric] = model_score - baseline_score
            improvement_analysis['relative_improvement'][metric] = (
                self._safe_division((model_score - baseline_score),  baseline_score * 100, 0.0)
                if baseline_score > 0 else 0
            )
        
        benchmark_results = {
            'model_results': results,
            'improvement_analysis': improvement_analysis,
            'ranking': sorted(results.items(), key=lambda x: x[1]['f1_score'], reverse=True)
        }
        
        logger.info(f"Benchmark complete. {model_name} F1: {results[model_name]['f1_score']:.4f}, "
                   f"Best baseline F1: {results[best_baseline]['f1_score']:.4f}")
        
        return benchmark_results
    
    # Helper methods
    def _get_predictions(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        """Get predictions from model"""
        try:
            return model.predict(X)
        except Exception as e:
            logger.error(f"Failed to get predictions: {e}")
            return np.zeros(len(X))
    
    def _get_probabilities(self, model: Any, X: pd.DataFrame) -> Optional[np.ndarray]:
        """Get prediction probabilities from model"""
        try:
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)
                return proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
            elif hasattr(model, 'decision_function'):
                scores = model.decision_function(X)
                # Convert to probabilities using sigmoid
                return self._safe_division(1, (1 + np.exp(-scores)), 0.0)
            else:
                return None
        except Exception as e:
            logger.warning(f"Failed to get probabilities: {e}")
            return None
    
    def _measure_prediction_latency(self, model: Any, X_sample: pd.DataFrame, 
                                   n_runs: int = 100) -> List[float]:
        """Measure prediction latency"""
        times = []
        
        for _ in range(n_runs):
            # Single prediction timing
            idx = np.random.randint(0, len(X_sample))
            sample = X_sample.iloc[[idx]]
            
            start_time = time.perf_counter()
            _ = model.predict(sample)
            end_time = time.perf_counter()
            
            times.append((end_time - start_time) * 1000)  # Convert to ms
        
        return times
    
    def _measure_throughput(self, model: Any, X_batch: pd.DataFrame) -> float:
        """Measure prediction throughput"""
        if len(X_batch) == 0:
            return 0.0
            
        try:
            start_time = time.perf_counter()
            _ = model.predict(X_batch)
            end_time = time.perf_counter()
            
            total_time = end_time - start_time
            return self._safe_division(len(X_batch), total_time, 0.0)
        except Exception as e:
            self.logger.warning(f"Throughput measurement failed: {e}")
            return 0.0
    
    def _calculate_calibration_error(self, y_true: np.ndarray, y_proba: np.ndarray, 
                                   n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error"""
        try:
            bin_boundaries = np.linspace(0, 1, n_bins + 1)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]
            
            ece = 0.0
            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
                prop_in_bin = in_bin.mean()
                
                if prop_in_bin > 0:
                    accuracy_in_bin = y_true[in_bin].mean()
                    avg_confidence_in_bin = y_proba[in_bin].mean()
                    ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
            return ece
        except Exception as e:
            logger.warning(f"Failed to calculate calibration error: {e}")
            return 0.0
    
    def _calculate_confidence_interval(self, accuracy: float, n: int, 
                                     confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate Wilson score confidence interval for accuracy"""
        z = stats.norm.ppf((1 + confidence) / 2)
        
        denominator = 1 + self._safe_division(z**2, n, 0.0)
        center = self._safe_division((accuracy + self._safe_division(z**2, (2 * n), 0.0)), denominator, 0.0)
        margin = self._safe_division(z * np.sqrt(self._safe_division((accuracy * (1 - accuracy) + self._safe_division(z**2, (4 * n), 0.0)), n, 0.0)),  denominator, 0.0)
        
        return max(0, center - margin), min(1, center + margin)
    
    def _log_evaluation_results(self, model_name: str, metrics: EvaluationMetrics):
        """Log evaluation results"""
        logger.info("=" * 50)
        logger.info(f"EVALUATION RESULTS: {model_name}")
        logger.info("=" * 50)
        logger.info(f"Accuracy: {metrics.accuracy:.4f}")
        logger.info(f"Precision: {metrics.precision:.4f}")
        logger.info(f"Recall: {metrics.recall:.4f}")
        logger.info(f"F1-Score: {metrics.f1_score:.4f}")
        logger.info(f"ROC AUC: {metrics.roc_auc:.4f}")
        logger.info(f"PR AUC: {metrics.pr_auc:.4f}")
        logger.info(f"MCC: {metrics.matthews_corrcoef:.4f}")
        logger.info(f"Latency: {metrics.prediction_time_ms:.2f}ms")
        logger.info(f"Throughput: {metrics.throughput_rps:.0f} req/s")
        logger.info("=" * 50)
        
        # Performance assessment
        if metrics.accuracy >= self.thresholds['excellent']['accuracy']:
            logger.info("PERFORMANCE ASSESSMENT: EXCELLENT")
        elif metrics.accuracy >= self.thresholds['good']['accuracy']:
            logger.info("PERFORMANCE ASSESSMENT: GOOD") 
        elif metrics.accuracy >= self.thresholds['fair']['accuracy']:
            logger.info("PERFORMANCE ASSESSMENT: FAIR")
        else:
            logger.warning("PERFORMANCE ASSESSMENT: POOR")
    
    def _generate_recommendations(self, best_model: str, best_metrics: EvaluationMetrics,
                                all_results: Dict[str, EvaluationMetrics]) -> List[str]:
        """Generate model recommendations"""
        recommendations = []
        
        # Performance-based recommendations
        if best_metrics.recall < self.performance_requirements['min_recall']:
            recommendations.append(
                f"⚠️  Recall ({best_metrics.recall:.3f}) below security requirement "
                f"({self.performance_requirements['min_recall']:.3f}). Consider adjusting threshold."
            )
        
        if best_metrics.prediction_time_ms > self.performance_requirements['max_latency_ms']:
            recommendations.append(
                f"⚠️  Latency ({best_metrics.prediction_time_ms:.1f}ms) exceeds requirement "
                f"({self.performance_requirements['max_latency_ms']}ms). Consider model optimization."
            )
        
        if best_metrics.throughput_rps < self.performance_requirements['min_throughput_rps']:
            recommendations.append(
                f"⚠️  Throughput ({best_metrics.throughput_rps:.0f} req/s) below requirement "
                f"({self.performance_requirements['min_throughput_rps']} req/s)."
            )
        
        # Model selection recommendations
        precision_recall_diff = abs(best_metrics.precision - best_metrics.recall)
        if precision_recall_diff > 0.1:
            if best_metrics.precision > best_metrics.recall:
                recommendations.append(
                    "📊 High precision, lower recall detected. Consider lowering classification threshold."
                )
            else:
                recommendations.append(
                    "📊 High recall, lower precision detected. Consider raising classification threshold."
                )
        
        # Calibration recommendations
        if best_metrics.calibration_error > 0.1:
            recommendations.append(
                "🔧 High calibration error detected. Consider probability calibration techniques."
            )
        
        return recommendations
    
    def _generate_fairness_recommendations(self, fairness_metrics: Dict[str, Any]) -> List[str]:
        """Generate fairness recommendations"""
        recommendations = []
        
        for feature, metrics in fairness_metrics.items():
            if metrics['accuracy_difference'] > 0.1:
                recommendations.append(
                    f"⚖️ Large accuracy difference ({metrics['accuracy_difference']:.3f}) "
                    f"across {feature} groups. Consider bias mitigation."
                )
            
            if metrics['demographic_parity_difference'] > 0.1:
                recommendations.append(
                    f"⚖️ Demographic parity violation ({metrics['demographic_parity_difference']:.3f}) "
                    f"for {feature}. Review feature importance and data representation."
                )
        
        return recommendations
    
    def _calculate_equalized_odds_diff(self, y_true: pd.Series, y_pred: np.ndarray,
                                     sensitive_feature: pd.Series, groups: List[str]) -> float:
        """Calculate equalized odds difference"""
        try:
            tpr_by_group = {}
            fpr_by_group = {}
            
            for group in groups[:2]:  # Compare first two groups
                mask = sensitive_feature == group
                if mask.sum() < 10:
                    continue
                
                y_true_group = y_true[mask]
                y_pred_group = y_pred[mask]
                
                tn, fp, fn, tp = confusion_matrix(y_true_group, y_pred_group).ravel()
                
                tpr = self._safe_division(tp, (tp + fn), 0.0) if (tp + fn) > 0 else 0
                fpr = self._safe_division(fp, (fp + tn), 0.0) if (fp + tn) > 0 else 0
                
                tpr_by_group[group] = tpr
                fpr_by_group[group] = fpr
            
            if len(tpr_by_group) >= 2:
                tpr_diff = max(tpr_by_group.values()) - min(tpr_by_group.values())
                fpr_diff = max(fpr_by_group.values()) - min(fpr_by_group.values())
                return max(tpr_diff, fpr_diff)
            
            return 0.0
        except Exception as e:
            logger.warning(f"Failed to calculate equalized odds: {e}")
            return 0.0
    
    def _calculate_performance_trend(self, window_performance: Dict[str, Any]) -> str:
        """Calculate performance trend over time windows"""
        if len(window_performance) < 3:
            return "insufficient_data"
        
        # Extract F1 scores in chronological order
        f1_scores = [metrics['f1_score'] for metrics in window_performance.values()]
        
        # Simple trend analysis
        if len(f1_scores) >= 3:
            # Linear regression to detect trend
            x = np.arange(len(f1_scores))
            slope, _, _, p_value, _ = stats.linregress(x, f1_scores)
            
            if p_value < 0.05:  # Significant trend
                if slope > 0.01:
                    return "improving"
                elif slope < -0.01:
                    return "degrading"
                else:
                    return "stable"
            else:
                return "stable"
        
        return "unknown"

class ThresholdClassifier:
    """Simple threshold-based classifier for baseline comparison"""
    
    def __init__(self, feature: str, threshold: float):
        self.feature = feature
        self.threshold = threshold
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict based on threshold"""
        if self.feature in X.columns:
            return (X[self.feature] > self.threshold).astype(int).values
        else:
            # Fallback: predict all as majority class
            return np.zeros(len(X), dtype=int)

class DriftDetector:
    """Detect data and concept drift"""
    
    def __init__(self, reference_data: pd.DataFrame, significance_level: float = 0.05):
        self.reference_data = reference_data
        self.significance_level = significance_level
        self.reference_stats = self._calculate_reference_statistics()
        
    def _calculate_reference_statistics(self) -> Dict[str, Any]:
        """Calculate reference statistics"""
        numeric_cols = self.reference_data.select_dtypes(include=[np.number]).columns
        
        stats = {}
        for col in numeric_cols:
            stats[col] = {
                'mean': self.reference_data[col].mean(),
                'std': self.reference_data[col].std(),
                'median': self.reference_data[col].median(),
                'q25': self.reference_data[col].quantile(0.25),
                'q75': self.reference_data[col].quantile(0.75)
            }
        
        return stats
    def _safe_division(self, numerator: float, denominator: float, default: float = 0.0) -> float:
        """Safe division that handles zero denominators"""
        if abs(denominator) < 1e-10:
            return default
        return numerator / denominator
    
    def detect_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """Detect drift between reference and current data"""
        drift_results = {
            'drift_detected': False,
            'drift_features': [],
            'drift_tests': {},
            'drift_magnitude': {}
        }
        
        numeric_cols = current_data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in self.reference_stats:
                # Kolmogorov-Smirnov test
                ref_data = self.reference_data[col].dropna()
                cur_data = current_data[col].dropna()
                
                if len(ref_data) > 0 and len(cur_data) > 0:
                    ks_stat, ks_pvalue = stats.ks_2samp(ref_data, cur_data)
                    
                    # Mann-Whitney U test for distribution differences
                    u_stat, u_pvalue = mannwhitneyu(ref_data, cur_data, alternative='two-sided')
                    
                    # Calculate effect size (Cohen's d)
                    pooled_std = np.sqrt(((len(ref_data) - 1) * ref_data.var() + 
                                        (len(cur_data) - 1) * cur_data.var()) / 
                                       (len(ref_data) + len(cur_data) - 2))
                    cohens_d = self._safe_division(abs(ref_data.mean() - cur_data.mean()), pooled_std, 0.0) if pooled_std > 0 else 0
                    
                    drift_results['drift_tests'][col] = {
                        'ks_statistic': ks_stat,
                        'ks_pvalue': ks_pvalue,
                        'u_pvalue': u_pvalue,
                        'cohens_d': cohens_d
                    }
                    
                    # Determine if drift is significant
                    if ks_pvalue < self.significance_level or u_pvalue < self.significance_level:
                        drift_results['drift_features'].append(col)
                        drift_results['drift_magnitude'][col] = cohens_d
        
        drift_results['drift_detected'] = len(drift_results['drift_features']) > 0
        
        return drift_results

class ModelMonitor:
    """Monitor model performance over time"""
    
    def __init__(self, model_name: str, alert_thresholds: Optional[Dict[str, float]] = None):
        self.model_name = model_name
        self.performance_history = []
        self.alerts = []
        
        self.alert_thresholds = alert_thresholds or {
            'accuracy_drop': 0.05,  # Alert if accuracy drops by 5%
            'f1_drop': 0.05,
            'latency_increase': 0.5,  # Alert if latency increases by 50%
            'drift_significance': 0.01
        }
    
    def log_performance(self, metrics: EvaluationMetrics, timestamp: Optional[datetime] = None):
        """Log performance metrics"""
        if timestamp is None:
            timestamp = datetime.now()
        
        performance_record = {
            'timestamp': timestamp,
            'metrics': metrics.to_dict()
        }
        
        self.performance_history.append(performance_record)
        
        # Check for alerts
        self._check_alerts(metrics)
        
    def _safe_division(self, numerator: float, denominator: float, default: float = 0.0) -> float:
        """Safe division that handles zero denominators"""
        if abs(denominator) < 1e-10:
            return default
        return numerator / denominator
    
    def _check_alerts(self, current_metrics: EvaluationMetrics):
        """Check for performance alerts"""
        if len(self.performance_history) < 2:
            return  # Need at least 2 records for comparison
        
        previous_metrics = EvaluationMetrics(**self.performance_history[-2]['metrics'])
        
        alerts = []
        
        # Accuracy drop alert
        accuracy_drop = previous_metrics.accuracy - current_metrics.accuracy
        if accuracy_drop > self.alert_thresholds['accuracy_drop']:
            alerts.append({
                'type': 'accuracy_drop',
                'message': f"Accuracy dropped by {accuracy_drop:.3f}",
                'severity': 'high' if accuracy_drop > 0.1 else 'medium',
                'timestamp': datetime.now()
            })
        
        # F1 drop alert
        f1_drop = previous_metrics.f1_score - current_metrics.f1_score
        if f1_drop > self.alert_thresholds['f1_drop']:
            alerts.append({
                'type': 'f1_drop', 
                'message': f"F1 score dropped by {f1_drop:.3f}",
                'severity': 'high' if f1_drop > 0.1 else 'medium',
                'timestamp': datetime.now()
            })
        
        # Latency increase alert
        latency_increase = self._safe_division((current_metrics.prediction_time_ms - previous_metrics.prediction_time_ms), previous_metrics.prediction_time_ms, 0.0)
        if latency_increase > self.alert_thresholds['latency_increase']:
            alerts.append({
                'type': 'latency_increase',
                'message': f"Latency increased by {latency_increase:.1%}",
                'severity': 'medium',
                'timestamp': datetime.now()
            })
        
        self.alerts.extend(alerts)
        
        # Log alerts
        for alert in alerts:
            logger.warning(f"PERFORMANCE ALERT [{alert['severity'].upper()}]: {alert['message']}")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary over time"""
        if not self.performance_history:
            return {}
        
        # Extract metrics over time
        timestamps = [record['timestamp'] for record in self.performance_history]
        accuracies = [record['metrics']['accuracy'] for record in self.performance_history]
        f1_scores = [record['metrics']['f1_score'] for record in self.performance_history]
        latencies = [record['metrics']['prediction_time_ms'] for record in self.performance_history]
        
        return {
            'model_name': self.model_name,
            'monitoring_period': {
                'start': min(timestamps).isoformat(),
                'end': max(timestamps).isoformat(),
                'duration_days': (max(timestamps) - min(timestamps)).days
            },
            'performance_trends': {
                'accuracy': {
                    'current': accuracies[-1],
                    'mean': np.mean(accuracies),
                    'std': np.std(accuracies),
                    'trend': 'improving' if accuracies[-1] > accuracies[0] else 'degrading'
                },
                'f1_score': {
                    'current': f1_scores[-1],
                    'mean': np.mean(f1_scores),
                    'std': np.std(f1_scores),
                    'trend': 'improving' if f1_scores[-1] > f1_scores[0] else 'degrading'
                },
                'latency': {
                    'current': latencies[-1],
                    'mean': np.mean(latencies),
                    'std': np.std(latencies),
                    'trend': 'improving' if latencies[-1] < latencies[0] else 'degrading'
                }
            },
            'alerts_summary': {
                'total_alerts': len(self.alerts),
                'high_severity': len([a for a in self.alerts if a['severity'] == 'high']),
                'medium_severity': len([a for a in self.alerts if a['severity'] == 'medium']),
                'recent_alerts': [a for a in self.alerts if 
                                (datetime.now() - a['timestamp']).days <= 7]
            }
        }

def create_evaluation_report(evaluator: ModelEvaluator, 
                           model: Any,
                           X_test: pd.DataFrame, 
                           y_test: pd.Series,
                           model_name: str = "DDoS_Detector",
                           output_file: Optional[str] = None) -> Dict[str, Any]:
    """
    Create comprehensive evaluation report
    
    Args:
        evaluator: ModelEvaluator instance
        model: Trained model to evaluate
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
        output_file: Optional file path to save report
        
    Returns:
        Complete evaluation report
    """
    logger.info(f"Creating comprehensive evaluation report for {model_name}")
    
    report = {
        'model_name': model_name,
        'evaluation_timestamp': datetime.now().isoformat(),
        'dataset_info': {
            'n_samples': len(X_test),
            'n_features': len(X_test.columns),
            'attack_ratio': y_test.mean(),
            'feature_names': X_test.columns.tolist()
        }
    }
    
    # 1. Basic evaluation
    logger.info("Performing basic evaluation...")
    basic_metrics = evaluator.evaluate_model(model, X_test, y_test, model_name)
    report['basic_metrics'] = basic_metrics.to_dict()
    
    # 2. Cross-validation
    logger.info("Performing cross-validation...")
    if len(X_test) > 1000:  # Only for larger datasets
        # Use a subset for CV to save time
        cv_indices = np.random.choice(len(X_test), min(5000, len(X_test)), replace=False)
        X_cv = X_test.iloc[cv_indices]
        y_cv = y_test.iloc[cv_indices]
        cv_results = evaluator.cross_validate_model(model, X_cv, y_cv)
        report['cross_validation'] = asdict(cv_results)
    
    # 3. Baseline comparison
    logger.info("Comparing against baselines...")
    baseline_comparison = evaluator.benchmark_against_baselines(model, X_test, y_test, model_name)
    report['baseline_comparison'] = baseline_comparison
    
    # 4. Robustness evaluation
    logger.info("Evaluating robustness...")
    if len(X_test) > 500:  # Only for sufficient data
        robustness_sample = X_test.iloc[:1000]  # Use subset for efficiency
        robustness_labels = y_test.iloc[:1000]
        robustness_results = evaluator.evaluate_model_robustness(
            model, robustness_sample, robustness_labels
        )
        report['robustness'] = robustness_results
    
    # 5. Fairness evaluation
    logger.info("Evaluating fairness...")
    fairness_results = evaluator.evaluate_model_fairness(model, X_test, y_test)
    report['fairness'] = fairness_results
    
    # 6. Generate recommendations
    report['recommendations'] = _generate_comprehensive_recommendations(report)
    
    # 7. Performance assessment
    report['performance_assessment'] = _assess_model_performance(basic_metrics)
    
    # Save report if requested
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Evaluation report saved to: {output_file}")
    
    logger.info("Comprehensive evaluation report completed")
    return report

def _generate_comprehensive_recommendations(report: Dict[str, Any]) -> List[str]:
    """Generate comprehensive recommendations based on full report"""
    recommendations = []
    
    basic_metrics = report.get('basic_metrics', {})
    
    # Performance recommendations
    if basic_metrics.get('recall', 0) < 0.95:
        recommendations.append(
            "Consider lowering the classification threshold to improve recall for better attack detection"
        )
    
    if basic_metrics.get('precision', 0) < 0.85:
        recommendations.append(
            "High false positive rate detected. Consider feature engineering or threshold adjustment"
        )
    
    if basic_metrics.get('prediction_time_ms', 0) > 100:
        recommendations.append(
            "Latency exceeds real-time requirements. Consider model optimization or simpler architecture"
        )
    
    # Robustness recommendations
    if 'robustness' in report:
        noise_robustness = report['robustness'].get('noise_robustness', {})
        for noise_level, metrics in noise_robustness.items():
            if metrics.get('accuracy_drop', 0) > 0.1:
                recommendations.append(
                    f"Model shows instability to noise (level {noise_level}). Consider data augmentation or regularization"
                )
    
    # Baseline comparison recommendations
    if 'baseline_comparison' in report:
        improvement = report['baseline_comparison'].get('improvement_analysis', {})
        f1_improvement = improvement.get('improvements', {}).get('f1_score', 0)
        
        if f1_improvement < 0.1:
            recommendations.append(
                "Limited improvement over baselines. Consider more sophisticated features or algorithms"
            )
    
    return recommendations

def _assess_model_performance(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Assess overall model performance"""
    
    # Define performance categories
    thresholds = {
        'production_ready': {
            'accuracy': 0.95, 'precision': 0.90, 'recall': 0.95, 'f1_score': 0.92,
            'max_latency_ms': 50
        },
        'good': {
            'accuracy': 0.90, 'precision': 0.85, 'recall': 0.90, 'f1_score': 0.87,
            'max_latency_ms': 100
        },
        'acceptable': {
            'accuracy': 0.85, 'precision': 0.80, 'recall': 0.85, 'f1_score': 0.82,
            'max_latency_ms': 200
        }
    }
    
    # Check against thresholds
    for category, threshold in thresholds.items():
        meets_criteria = all([
            metrics.get('accuracy', 0) >= threshold['accuracy'],
            metrics.get('precision', 0) >= threshold['precision'],
            metrics.get('recall', 0) >= threshold['recall'],
            metrics.get('f1_score', 0) >= threshold['f1_score'],
            metrics.get('prediction_time_ms', float('inf')) <= threshold['max_latency_ms']
        ])
        
        if meets_criteria:
            return {
                'category': category,
                'ready_for_deployment': category in ['production_ready', 'good'],
                'key_strengths': _identify_strengths(metrics),
                'areas_for_improvement': _identify_weaknesses(metrics)
            }
    
    return {
        'category': 'needs_improvement',
        'ready_for_deployment': False,
        'key_strengths': _identify_strengths(metrics),
        'areas_for_improvement': _identify_weaknesses(metrics)
    }

def _identify_strengths(metrics: Dict[str, Any]) -> List[str]:
    """Identify model strengths"""
    strengths = []
    
    if metrics.get('accuracy', 0) > 0.92:
        strengths.append("High overall accuracy")
    if metrics.get('recall', 0) > 0.93:
        strengths.append("Excellent attack detection rate")
    if metrics.get('precision', 0) > 0.90:
        strengths.append("Low false positive rate")
    if metrics.get('prediction_time_ms', float('inf')) < 50:
        strengths.append("Real-time performance capability")
    if metrics.get('roc_auc', 0) > 0.95:
        strengths.append("Excellent discriminative ability")
    
    return strengths

def _identify_weaknesses(metrics: Dict[str, Any]) -> List[str]:
    """Identify areas for improvement"""
    weaknesses = []
    
    if metrics.get('accuracy', 1) < 0.90:
        weaknesses.append("Overall accuracy below target")
    if metrics.get('recall', 1) < 0.90:
        weaknesses.append("Missing too many attacks (low recall)")
    if metrics.get('precision', 1) < 0.85:
        weaknesses.append("Too many false positives (low precision)")
    if metrics.get('prediction_time_ms', 0) > 100:
        weaknesses.append("Latency exceeds real-time requirements")
    if metrics.get('calibration_error', 0) > 0.1:
        weaknesses.append("Poor probability calibration")
    
    return weaknesses

# Example usage
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Create sample data
    X, y = make_classification(n_samples=10000, n_features=20, n_classes=2, 
                              n_informative=15, n_redundant=5, random_state=42,
                              weights=[0.8, 0.2])  # Imbalanced like DDoS data
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y_series, test_size=0.2, random_state=42, stratify=y_series
    )
    
    # Train a model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Create evaluator
    evaluator = ModelEvaluator(random_state=42)
    
    # Comprehensive evaluation
    report = create_evaluation_report(
        evaluator, model, X_test, y_test, 
        model_name="RandomForest_DDoS",
        output_file="evaluation_report.json"
    )
    
    print("Evaluation completed successfully!")
    print(f"Model assessment: {report['performance_assessment']['category']}")
    print(f"Ready for deployment: {report['performance_assessment']['ready_for_deployment']}")