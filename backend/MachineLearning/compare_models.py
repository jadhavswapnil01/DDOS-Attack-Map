"""
Model Comparison and Visualization for DDoS Detection
Compares multiple ML models and generates comprehensive visualizations
"""

import argparse
import logging
import os
import pickle
import time
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Any

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, confusion_matrix, classification_report
)
from sklearn.model_selection import (
    TimeSeriesSplit, train_test_split, StratifiedKFold, 
    learning_curve, validation_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Import your modules
from feature_engineering import FeatureEngineer, RealisticDDoSDataGenerator

# Configure plotting
plt.style.use('seaborn-v0_8')
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ComprehensiveModelComparison:
    """Compare multiple ML models with extensive visualizations"""
    
    def __init__(self, output_dir: str = './'):
        self.output_dir = output_dir
        self.models = {}
        self.results = {}
        self.feature_names = []
        
        # Create output directories
        self.plots_dir = os.path.join(output_dir, 'plots')
        self.data_dir = os.path.join(output_dir, 'data', 'synthetic')
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Configure matplotlib for high-quality plots
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        
    def compare_models(self, X: pd.DataFrame, y: pd.Series, 
                      test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
        """Compare multiple ML models with comprehensive evaluation"""
        
        logger.info("Starting comprehensive model comparison...")
        
        # Save the dataset
        self._save_dataset(X, y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        self.feature_names = X.columns.tolist()
        
        logger.info(f"Dataset split: Train={len(X_train):,}, Test={len(X_test):,}")
        logger.info(f"Class balance - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
        
        # Generate dataset overview visualizations
        self._visualize_dataset_overview(X, y)
        self._visualize_feature_distributions(X, y)
        
        # Define models to compare
        models_to_train = {
            'lightgbm': self._get_lightgbm_model(),
            'xgboost': self._get_xgboost_model(),
            'random_forest': self._get_random_forest_model(),
            'logistic_regression': self._get_logistic_regression_model(),
            'svm': self._get_svm_model()
        }
        
        # Train and evaluate models
        results = {}
        training_times = {}
        
        for name, model in models_to_train.items():
            logger.info(f"Training and evaluating {name.upper()}...")
            start_time = time.time()
            
            try:
                # Train with cross-validation
                result = self._train_and_evaluate_model(
                    name, model, X_train, X_test, y_train, y_test
                )
                results[name] = result
                training_times[name] = time.time() - start_time
                
            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")
                continue
        
        # Generate comparison visualizations
        self._generate_comparison_plots(results, X_test, y_test)
        
        # Generate learning curves
        self._generate_learning_curves(models_to_train, X_train, y_train)
        
        # Feature importance analysis
        self._analyze_feature_importance(results, X_test)
        
        # Model stability analysis
        self._analyze_model_stability(models_to_train, X, y)
        
        # Generate comprehensive report
        self._generate_comparison_report(results, training_times)
        
        return results
    
    def _save_dataset(self, X: pd.DataFrame, y: pd.Series):
        """Save the generated dataset for future use"""
        logger.info("Saving synthetic dataset...")
        
        # Save features and labels separately
        X.to_csv(os.path.join(self.data_dir, 'features.csv'), index=False)
        y.to_csv(os.path.join(self.data_dir, 'labels.csv'), index=False, header=['label'])
        
        # Save combined dataset
        dataset = X.copy()
        dataset['label'] = y
        dataset.to_csv(os.path.join(self.data_dir, 'complete_dataset.csv'), index=False)
        
        # Save dataset metadata
        metadata = {
            'total_samples': len(X),
            'n_features': len(X.columns),
            'attack_ratio': y.mean(),
            'feature_names': X.columns.tolist(),
            'generated_at': datetime.now().isoformat(),
            'data_types': X.dtypes.to_dict()
        }
        
        with open(os.path.join(self.data_dir, 'metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Dataset saved to {self.data_dir}")
    
    def _visualize_dataset_overview(self, X: pd.DataFrame, y: pd.Series):
        """Generate dataset overview visualizations"""
        logger.info("Generating dataset overview plots...")
        
        # Class distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Class distribution
        ax1 = axes[0, 0]
        class_counts = y.value_counts()
        colors = ['#2E8B57', '#DC143C']  # Sea green for benign, crimson for attack
        bars = ax1.bar(['Benign', 'Attack'], class_counts.values, color=colors, alpha=0.8)
        ax1.set_title('Class Distribution', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Number of Samples')
        
        # Add percentage labels on bars
        for bar, count in zip(bars, class_counts.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{count:,}\n({count/len(y)*100:.1f}%)',
                    ha='center', va='bottom', fontweight='bold')
        
        # 2. Feature correlation heatmap (top 20 features)
        ax2 = axes[0, 1]
        top_features = X.columns[:20]  # First 20 features
        corr_matrix = X[top_features].corr()
        sns.heatmap(corr_matrix, annot=False, cmap='RdYlBu_r', center=0, 
                   square=True, ax=ax2, cbar_kws={'shrink': 0.8})
        ax2.set_title('Feature Correlation (Top 20)', fontsize=14, fontweight='bold')
        
        # 3. Feature statistics
        ax3 = axes[1, 0]
        feature_stats = X.describe()
        feature_ranges = feature_stats.loc['max'] - feature_stats.loc['min']
        top_ranges = feature_ranges.nlargest(15)
        
        bars = ax3.barh(range(len(top_ranges)), top_ranges.values, color='steelblue', alpha=0.7)
        ax3.set_yticks(range(len(top_ranges)))
        ax3.set_yticklabels(top_ranges.index, fontsize=8)
        ax3.set_xlabel('Feature Range (max - min)')
        ax3.set_title('Top 15 Features by Value Range', fontsize=14, fontweight='bold')
        
        # 4. Missing values analysis
        ax4 = axes[1, 1]
        missing_data = X.isnull().sum()
        if missing_data.sum() > 0:
            missing_data = missing_data[missing_data > 0].sort_values(ascending=True)
            ax4.barh(range(len(missing_data)), missing_data.values, color='orange', alpha=0.7)
            ax4.set_yticks(range(len(missing_data)))
            ax4.set_yticklabels(missing_data.index, fontsize=8)
            ax4.set_xlabel('Number of Missing Values')
            ax4.set_title('Missing Values by Feature', fontsize=14, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'No Missing Values\nDetected', 
                    transform=ax4.transAxes, ha='center', va='center',
                    fontsize=16, fontweight='bold', color='green')
            ax4.set_title('Missing Values Analysis', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'dataset_overview.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _visualize_feature_distributions(self, X: pd.DataFrame, y: pd.Series):
        """Visualize feature distributions by class"""
        logger.info("Generating feature distribution plots...")
        
        # Select top features by variance for visualization
        feature_variances = X.var().sort_values(ascending=False)
        top_features = feature_variances.head(16).index.tolist()
        
        fig, axes = plt.subplots(4, 4, figsize=(20, 16))
        axes = axes.flatten()
        
        for i, feature in enumerate(top_features):
            ax = axes[i]
            
            # Split data by class
            benign_data = X[y == 0][feature]
            attack_data = X[y == 1][feature]
            
            # Plot histograms
            ax.hist(benign_data, bins=30, alpha=0.6, color='green', 
                   label='Benign', density=True)
            ax.hist(attack_data, bins=30, alpha=0.6, color='red', 
                   label='Attack', density=True)
            
            ax.set_title(f'{feature}', fontsize=10, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'feature_distributions.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _get_lightgbm_model(self):
        """Get LightGBM model with optimized parameters"""
        return lgb.LGBMClassifier(
            objective='binary',
            boosting_type='gbdt',
            num_leaves=15,
            learning_rate=0.05,
            feature_fraction=0.8,
            bagging_fraction=0.7,
            bagging_freq=5,
            min_data_in_leaf=20,
            lambda_l1=0.1,
            lambda_l2=0.1,
            verbose=-1,
            random_state=42,
            n_jobs=-1,
            n_estimators=300
        )
    
    def _get_xgboost_model(self):
        """Get XGBoost model with optimized parameters"""
        return xgb.XGBClassifier(
            objective='binary:logistic',
            max_depth=4,
            learning_rate=0.05,
            n_estimators=300,
            subsample=0.7,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_weight=3,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        )
    
    def _get_random_forest_model(self):
        """Get Random Forest model"""
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
    
    def _get_logistic_regression_model(self):
        """Get Logistic Regression with preprocessing"""
        from sklearn.pipeline import Pipeline
        
        return Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(
                C=1.0,
                penalty='l2',
                solver='liblinear',
                random_state=42,
                max_iter=1000
            ))
        ])
    
    def _get_svm_model(self):
        """Get SVM model with preprocessing"""
        from sklearn.pipeline import Pipeline
        
        return Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42
            ))
        ])
    
    def _train_and_evaluate_model(self, name: str, model, X_train, X_test, y_train, y_test):
        """Train and evaluate a single model"""
        
        # Cross-validation
        cv_scores = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
            
            # Train model
            model_copy = self._clone_model(model)
            model_copy.fit(X_fold_train, y_fold_train)
            
            # Predict
            if hasattr(model_copy, 'predict_proba'):
                val_pred_proba = model_copy.predict_proba(X_fold_val)[:, 1]
            else:
                val_pred_proba = model_copy.decision_function(X_fold_val)
            
            # Calculate ROC AUC
            val_auc = roc_auc_score(y_fold_val, val_pred_proba)
            cv_scores.append(val_auc)
        
        # Train final model
        model.fit(X_train, y_train)
        
        # Make predictions
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_proba = model.decision_function(X_test)
        
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = self._calculate_comprehensive_metrics(y_test, y_pred, y_pred_proba)
        metrics['cv_score_mean'] = np.mean(cv_scores)
        metrics['cv_score_std'] = np.std(cv_scores)
        metrics['cv_scores'] = cv_scores
        
        return {
            'model': model,
            'model_type': name,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def _clone_model(self, model):
        """Clone a model for cross-validation"""
        from sklearn.base import clone
        return clone(model)
    
    def _calculate_comprehensive_metrics(self, y_true, y_pred, y_pred_proba):
        """Calculate comprehensive evaluation metrics"""
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba) if len(np.unique(y_true)) > 1 else 0.5,
            'pr_auc': average_precision_score(y_true, y_pred_proba) if len(np.unique(y_true)) > 1 else y_true.mean()
        }
        
        # Precision at different thresholds
        if len(np.unique(y_true)) > 1:
            precision_curve, recall_curve, thresholds = precision_recall_curve(y_true, y_pred_proba)
            
            # Find precision at 90% and 95% recall
            if len(recall_curve) > 0:
                idx_90 = np.argmin(np.abs(recall_curve - 0.9))
                idx_95 = np.argmin(np.abs(recall_curve - 0.95))
                metrics['precision_at_90_recall'] = precision_curve[idx_90]
                metrics['precision_at_95_recall'] = precision_curve[idx_95]
            else:
                metrics['precision_at_90_recall'] = 0.0
                metrics['precision_at_95_recall'] = 0.0
        
        # Confusion matrix metrics
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        return metrics
    
    def _generate_comparison_plots(self, results: Dict, X_test: pd.DataFrame, y_test: pd.Series):
        """Generate comprehensive comparison plots"""
        logger.info("Generating model comparison plots...")
        
        # 1. Performance metrics comparison
        self._plot_metrics_comparison(results)
        
        # 2. ROC curves
        self._plot_roc_curves(results, y_test)
        
        # 3. Precision-Recall curves
        self._plot_pr_curves(results, y_test)
        
        # 4. Confusion matrices
        self._plot_confusion_matrices(results, y_test)
        
        # 5. Cross-validation scores
        self._plot_cv_scores(results)
        
        # 6. Prediction distributions
        self._plot_prediction_distributions(results, y_test)
    
    def _plot_metrics_comparison(self, results: Dict):
        """Plot comprehensive metrics comparison"""
        
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']
        model_names = list(results.keys())
        
        # Prepare data
        metrics_data = {}
        for metric in metrics_to_plot:
            metrics_data[metric] = [results[model]['metrics'][metric] for model in model_names]
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
        
        for i, metric in enumerate(metrics_to_plot):
            ax = axes[i]
            bars = ax.bar(model_names, metrics_data[metric], color=colors, alpha=0.8)
            ax.set_title(f'{metric.replace("_", " ").title()}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1.0)
            
            # Add value labels on bars
            for bar, value in zip(bars, metrics_data[metric]):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # Rotate x-axis labels if needed
            if len(max(model_names, key=len)) > 8:
                ax.set_xticklabels(model_names, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'metrics_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_roc_curves(self, results: Dict, y_test: pd.Series):
        """Plot ROC curves for all models"""
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        
        for i, (name, result) in enumerate(results.items()):
            y_pred_proba = result['probabilities']
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = result['metrics']['roc_auc']
            
            plt.plot(fpr, tpr, color=colors[i], linewidth=2,
                    label=f'{name.title()} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.plots_dir, 'roc_curves.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_pr_curves(self, results: Dict, y_test: pd.Series):
        """Plot Precision-Recall curves for all models"""
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
        baseline = y_test.mean()
        
        for i, (name, result) in enumerate(results.items()):
            y_pred_proba = result['probabilities']
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = result['metrics']['pr_auc']
            
            plt.plot(recall, precision, color=colors[i], linewidth=2,
                    label=f'{name.title()} (PR-AUC = {pr_auc:.3f})')
        
        plt.axhline(y=baseline, color='k', linestyle='--', alpha=0.5,
                   label=f'Baseline ({baseline:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower left', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.plots_dir, 'pr_curves.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrices(self, results: Dict, y_test: pd.Series):
        """Plot confusion matrices for all models"""
        
        n_models = len(results)
        cols = 3
        rows = (n_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        for i, (name, result) in enumerate(results.items()):
            y_pred = result['predictions']
            cm = confusion_matrix(y_test, y_pred)
            
            ax = axes[i] if rows > 1 or cols > 1 else axes
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Benign', 'Attack'],
                       yticklabels=['Benign', 'Attack'])
            ax.set_title(f'{name.title()} Confusion Matrix', fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        
        # Hide empty subplots
        for i in range(n_models, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'confusion_matrices.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_cv_scores(self, results: Dict):
        """Plot cross-validation scores"""
        
        plt.figure(figsize=(12, 8))
        
        model_names = list(results.keys())
        cv_means = [results[model]['metrics']['cv_score_mean'] for model in model_names]
        cv_stds = [results[model]['metrics']['cv_score_std'] for model in model_names]
        
        bars = plt.bar(model_names, cv_means, yerr=cv_stds, capsize=5,
                      color=plt.cm.Set2(np.linspace(0, 1, len(model_names))), alpha=0.8)
        
        plt.title('Cross-Validation ROC-AUC Scores', fontsize=14, fontweight='bold')
        plt.ylabel('ROC-AUC Score', fontsize=12)
        plt.ylim(0, 1.0)
        
        # Add value labels
        for bar, mean, std in zip(bars, cv_means, cv_stds):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                    f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.plots_dir, 'cv_scores.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_prediction_distributions(self, results: Dict, y_test: pd.Series):
        """Plot prediction probability distributions"""
        
        n_models = len(results)
        cols = 2
        rows = (n_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes if isinstance(axes, list) else [axes]
        else:
            axes = axes.flatten()
        
        for i, (name, result) in enumerate(results.items()):
            y_pred_proba = result['probabilities']
            
            ax = axes[i] if len(axes) > 1 else axes
            
            # Split probabilities by true class
            benign_probs = y_pred_proba[y_test == 0]
            attack_probs = y_pred_proba[y_test == 1]
            
            ax.hist(benign_probs, bins=30, alpha=0.6, color='green', 
                   label='Benign', density=True)
            ax.hist(attack_probs, bins=30, alpha=0.6, color='red', 
                   label='Attack', density=True)
            
            ax.axvline(x=0.5, color='black', linestyle='--', alpha=0.7, 
                      label='Decision Threshold')
            
            ax.set_title(f'{name.title()} - Prediction Probabilities', 
                        fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted Probability')
            ax.set_ylabel('Density')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_models, len(axes)):
            if hasattr(axes[i], 'set_visible'):
                axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'prediction_distributions.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_learning_curves(self, models: Dict, X_train: pd.DataFrame, y_train: pd.Series):
        """Generate learning curves for top models"""
        logger.info("Generating learning curves...")
        
        # Select top 3 fastest models for learning curves
        top_models = {
            'lightgbm': models['lightgbm'],
            'xgboost': models['xgboost'], 
            'random_forest': models['random_forest']
        }
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, (name, model) in enumerate(top_models.items()):
            ax = axes[i]
            
            # Generate learning curve
            train_sizes = np.linspace(0.1, 1.0, 10)
            train_sizes_abs, train_scores, val_scores = learning_curve(
                model, X_train, y_train, 
                train_sizes=train_sizes, 
                cv=3, 
                scoring='roc_auc',
                n_jobs=-1,
                random_state=42
            )
            
            # Calculate means and stds
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            # Plot
            ax.plot(train_sizes_abs, train_mean, 'o-', color='blue', 
                   label='Training Score')
            ax.fill_between(train_sizes_abs, train_mean - train_std, 
                           train_mean + train_std, alpha=0.1, color='blue')
            
            ax.plot(train_sizes_abs, val_mean, 'o-', color='red', 
                   label='Validation Score')
            ax.fill_between(train_sizes_abs, val_mean - val_std, 
                           val_mean + val_std, alpha=0.1, color='red')
            
            ax.set_title(f'{name.title()} Learning Curve', fontsize=12, fontweight='bold')
            ax.set_xlabel('Training Set Size')
            ax.set_ylabel('ROC-AUC Score')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0.5, 1.0)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'learning_curves.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _analyze_feature_importance(self, results: Dict, X_test: pd.DataFrame):
        """Analyze and visualize feature importance"""
        logger.info("Analyzing feature importance...")
        
        # Get feature importance from tree-based models
        tree_models = {}
        for name, result in results.items():
            model = result['model']
            
            if hasattr(model, 'feature_importances_'):
                tree_models[name] = model.feature_importances_
            elif hasattr(model, 'coef_'):
                # For linear models, use absolute coefficients
                if hasattr(model, 'named_steps'):  # Pipeline
                    coef = model.named_steps['classifier'].coef_[0]
                else:
                    coef = model.coef_[0]
                tree_models[name] = np.abs(coef)
        
        if not tree_models:
            logger.warning("No models with feature importance found")
            return
        
        # Create feature importance comparison
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        # Plot 1: Top features across all models
        ax1 = axes[0]
        feature_importance_df = pd.DataFrame(tree_models, index=self.feature_names)
        mean_importance = feature_importance_df.mean(axis=1).sort_values(ascending=True)
        top_features = mean_importance.tail(15)
        
        bars = ax1.barh(range(len(top_features)), top_features.values, 
                       color='steelblue', alpha=0.8)
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features.index, fontsize=9)
        ax1.set_xlabel('Mean Feature Importance')
        ax1.set_title('Top 15 Features (Average Across Models)', fontsize=12, fontweight='bold')
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, top_features.values)):
            ax1.text(value + value*0.01, bar.get_y() + bar.get_height()/2,
                    f'{value:.3f}', ha='left', va='center', fontsize=8)
        
        # Plot 2: Feature importance heatmap
        ax2 = axes[1]
        if len(tree_models) > 1:
            top_20_features = mean_importance.tail(20).index
            heatmap_data = feature_importance_df.loc[top_20_features]
            
            sns.heatmap(heatmap_data.T, annot=True, fmt='.3f', cmap='YlOrRd', 
                       ax=ax2, cbar_kws={'shrink': 0.8})
            ax2.set_title('Feature Importance Heatmap (Top 20)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Features')
            ax2.set_ylabel('Models')
        else:
            ax2.text(0.5, 0.5, 'Need multiple models\nfor heatmap comparison', 
                    transform=ax2.transAxes, ha='center', va='center', fontsize=14)
        
        # Plot 3: Feature importance correlation
        ax3 = axes[2]
        if len(tree_models) > 1:
            corr_matrix = feature_importance_df.T.corr()
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', 
                       center=0, ax=ax3, square=True)
            ax3.set_title('Model Agreement on Feature Importance', fontsize=12, fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'Need multiple models\nfor correlation analysis', 
                    transform=ax3.transAxes, ha='center', va='center', fontsize=14)
        
        # Plot 4: Feature importance distribution
        ax4 = axes[3]
        if len(tree_models) > 1:
            for name, importances in tree_models.items():
                ax4.hist(importances, bins=20, alpha=0.6, label=name, density=True)
            ax4.set_xlabel('Feature Importance')
            ax4.set_ylabel('Density')
            ax4.set_title('Feature Importance Distributions', fontsize=12, fontweight='bold')
            ax4.legend()
        else:
            # Single model distribution
            model_name = list(tree_models.keys())[0]
            importances = list(tree_models.values())[0]
            ax4.hist(importances, bins=20, alpha=0.7, color='steelblue')
            ax4.set_xlabel('Feature Importance')
            ax4.set_ylabel('Frequency')
            ax4.set_title(f'{model_name.title()} Feature Importance Distribution', 
                         fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'feature_importance.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate SHAP analysis for best model
        self._generate_shap_analysis(results, X_test)
    
    def _generate_shap_analysis(self, results: Dict, X_test: pd.DataFrame):
        """Generate SHAP analysis for the best performing model"""
        logger.info("Generating SHAP analysis...")
        
        # Find best model by CV score
        best_model_name = max(results.keys(), 
                             key=lambda k: results[k]['metrics']['cv_score_mean'])
        best_model = results[best_model_name]['model']
        
        try:
            # Create SHAP explainer
            if best_model_name in ['lightgbm', 'xgboost', 'random_forest']:
                if hasattr(best_model, 'named_steps'):  # Pipeline
                    model_for_shap = best_model.named_steps['classifier']
                else:
                    model_for_shap = best_model
                explainer = shap.TreeExplainer(model_for_shap)
                
                # Use sample for SHAP (too expensive for all data)
                X_sample = X_test.sample(min(1000, len(X_test)), random_state=42)
                shap_values = explainer.shap_values(X_sample)
                
                # Handle different output formats
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # Positive class
                
            else:
                logger.info(f"SHAP analysis not supported for {best_model_name}")
                return
            
            # Create SHAP plots
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # Summary plot
            plt.subplot(2, 2, 1)
            shap.summary_plot(shap_values, X_sample, plot_type='bar', 
                             max_display=15, show=False)
            plt.title('SHAP Feature Importance', fontsize=12, fontweight='bold')
            
            # Beeswarm plot
            plt.subplot(2, 2, 2)
            shap.summary_plot(shap_values, X_sample, max_display=15, show=False)
            plt.title('SHAP Summary Plot', fontsize=12, fontweight='bold')
            
            # Feature interaction
            plt.subplot(2, 2, 3)
            if len(X_sample.columns) > 1:
                top_features = np.argsort(np.abs(shap_values).mean(0))[-2:]
                shap.dependence_plot(top_features[0], shap_values, X_sample, 
                                   interaction_index=top_features[1], show=False)
                plt.title('Top Feature Interaction', fontsize=12, fontweight='bold')
            
            # Waterfall plot for a single prediction
            plt.subplot(2, 2, 4)
            if hasattr(shap, 'waterfall_plot'):
                idx = 0
                shap.waterfall_plot(explainer.expected_value[1], shap_values[idx], 
                                   X_sample.iloc[idx], show=False)
            else:
                plt.text(0.5, 0.5, 'Waterfall plot\nnot available\nin this SHAP version', 
                        ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Single Prediction Explanation', fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, 'shap_analysis.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.warning(f"Failed to generate SHAP analysis: {e}")
    
    def _analyze_model_stability(self, models: Dict, X: pd.DataFrame, y: pd.Series):
        """Analyze model stability with different random seeds"""
        logger.info("Analyzing model stability...")
        
        stability_results = {}
        seeds = [42, 123, 456, 789, 999]
        
        # Test only top 2 models for stability (expensive operation)
        models_to_test = ['lightgbm', 'xgboost']
        
        for model_name in models_to_test:
            if model_name not in models:
                continue
                
            model_scores = []
            
            for seed in seeds:
                # Split data with different seed
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=seed, stratify=y
                )
                
                # Clone and train model
                model = self._clone_model(models[model_name])
                
                # Set random state if possible
                if hasattr(model, 'random_state'):
                    model.random_state = seed
                elif hasattr(model, 'set_params'):
                    try:
                        model.set_params(random_state=seed)
                    except:
                        pass
                
                model.fit(X_train, y_train)
                
                # Predict and score
                if hasattr(model, 'predict_proba'):
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                else:
                    y_pred_proba = model.decision_function(X_test)
                
                auc_score = roc_auc_score(y_test, y_pred_proba)
                model_scores.append(auc_score)
            
            stability_results[model_name] = {
                'scores': model_scores,
                'mean': np.mean(model_scores),
                'std': np.std(model_scores),
                'min': np.min(model_scores),
                'max': np.max(model_scores)
            }
        
        # Plot stability analysis
        if stability_results:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Box plot
            model_names = list(stability_results.keys())
            scores_data = [stability_results[name]['scores'] for name in model_names]
            
            bp = ax1.boxplot(scores_data, labels=model_names, patch_artist=True)
            colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.8)
            
            ax1.set_title('Model Stability Analysis', fontsize=12, fontweight='bold')
            ax1.set_ylabel('ROC-AUC Score')
            ax1.grid(True, alpha=0.3)
            
            # Stability metrics
            means = [stability_results[name]['mean'] for name in model_names]
            stds = [stability_results[name]['std'] for name in model_names]
            
            x_pos = np.arange(len(model_names))
            bars = ax2.bar(x_pos, means, yerr=stds, capsize=5, 
                          color=colors, alpha=0.8)
            
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(model_names)
            ax2.set_title('Mean Performance ± Std Dev', fontsize=12, fontweight='bold')
            ax2.set_ylabel('ROC-AUC Score')
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + std + 0.005,
                        f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', 
                        fontsize=10, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, 'model_stability.png'), 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _generate_comparison_report(self, results: Dict, training_times: Dict):
        """Generate a comprehensive comparison report"""
        logger.info("Generating comparison report...")
        
        report_path = os.path.join(self.output_dir, 'model_comparison_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("DDOS DETECTION MODEL COMPARISON REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Models Compared: {len(results)}\n\n")
            
            # Model Rankings
            f.write("MODEL RANKINGS\n")
            f.write("-" * 40 + "\n")
            
            # Rank by CV score
            cv_ranking = sorted(results.items(), 
                              key=lambda x: x[1]['metrics']['cv_score_mean'], 
                              reverse=True)
            
            f.write("By Cross-Validation ROC-AUC:\n")
            for i, (name, result) in enumerate(cv_ranking, 1):
                cv_score = result['metrics']['cv_score_mean']
                cv_std = result['metrics']['cv_score_std']
                f.write(f"  {i}. {name.upper()}: {cv_score:.4f} ± {cv_std:.4f}\n")
            
            # Detailed Results
            f.write("\n" + "=" * 50 + "\n")
            f.write("DETAILED RESULTS\n")
            f.write("=" * 50 + "\n\n")
            
            for name, result in results.items():
                metrics = result['metrics']
                f.write(f"{name.upper()}\n")
                f.write("-" * len(name) + "\n")
                f.write(f"Training Time: {training_times.get(name, 0):.2f} seconds\n")
                f.write(f"Cross-Validation ROC-AUC: {metrics['cv_score_mean']:.4f} ± {metrics['cv_score_std']:.4f}\n")
                f.write(f"Test Set Metrics:\n")
                f.write(f"  - Accuracy: {metrics['accuracy']:.4f}\n")
                f.write(f"  - Precision: {metrics['precision']:.4f}\n")
                f.write(f"  - Recall: {metrics['recall']:.4f}\n")
                f.write(f"  - F1-Score: {metrics['f1_score']:.4f}\n")
                f.write(f"  - ROC-AUC: {metrics['roc_auc']:.4f}\n")
                f.write(f"  - PR-AUC: {metrics['pr_auc']:.4f}\n")
                
                if 'precision_at_90_recall' in metrics:
                    f.write(f"  - Precision @ 90% Recall: {metrics['precision_at_90_recall']:.4f}\n")
                if 'false_positive_rate' in metrics:
                    f.write(f"  - False Positive Rate: {metrics['false_positive_rate']:.4f}\n")
                
                f.write("\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS\n")
            f.write("-" * 40 + "\n")
            
            best_model = cv_ranking[0][0]
            best_metrics = cv_ranking[0][1]['metrics']
            
            f.write(f"Best Overall Model: {best_model.upper()}\n")
            f.write(f"Reasoning: Highest cross-validation ROC-AUC ({best_metrics['cv_score_mean']:.4f})\n")
            
            if best_metrics['cv_score_mean'] > 0.95:
                f.write("\nWARNING: Very high CV scores may indicate data leakage.\n")
                f.write("Recommendations:\n")
                f.write("  - Review feature engineering for potential leakage\n")
                f.write("  - Test on completely independent dataset\n")
                f.write("  - Consider more regularization\n")
            
            f.write(f"\nGenerated Visualizations:\n")
            plots = ['dataset_overview.png', 'feature_distributions.png', 'metrics_comparison.png', 
                    'roc_curves.png', 'pr_curves.png', 'confusion_matrices.png', 
                    'cv_scores.png', 'learning_curves.png', 'feature_importance.png']
            for plot in plots:
                if os.path.exists(os.path.join(self.plots_dir, plot)):
                    f.write(f"  - {plot}\n")
        
        logger.info(f"Comparison report saved to {report_path}")


def main():
    """Main function to run comprehensive model comparison"""
    
    parser = argparse.ArgumentParser(description='Compare DDoS detection models with visualizations')
    parser.add_argument('--samples', type=int, default=50000, 
                       help='Number of training samples')
    parser.add_argument('--attack-ratio', type=float, default=0.3, 
                       help='Ratio of attack samples')
    parser.add_argument('--output-dir', type=str, default='.', 
                       help='Output directory for results')
    parser.add_argument('--verbose', action='store_true', 
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("Starting Comprehensive DDoS Model Comparison")
    logger.info(f"Configuration: {args.samples:,} samples, {args.attack_ratio:.1%} attacks")
    logger.info(f"Output directory: {args.output_dir}")
    
    # Initialize components
    feature_engineer = FeatureEngineer()
    data_generator = RealisticDDoSDataGenerator(feature_engineer)
    comparator = ComprehensiveModelComparison(args.output_dir)
    
    # Generate data
    logger.info("Generating realistic training dataset...")
    X, y = data_generator.generate_dataset(
        n_samples=args.samples, 
        attack_ratio=args.attack_ratio
    )
    
    logger.info(f"Dataset: {len(X):,} samples, {len(X.columns)} features")
    
    # Compare models
    results = comparator.compare_models(X, y)
    
    # Summary
    best_model = max(results.keys(), key=lambda k: results[k]['metrics']['cv_score_mean'])
    logger.info(f"Comparison complete! Best model: {best_model.upper()}")
    logger.info(f"Check {args.output_dir}/plots/ for visualizations")
    logger.info(f"Check {args.output_dir}/model_comparison_report.txt for detailed report")


if __name__ == "__main__":
    main()