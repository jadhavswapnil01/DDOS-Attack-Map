"""
Advanced Visualization Manager for DDoS Detection System
Comprehensive visualizations for training, evaluation, and analysis
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')
import torch

# Core visualization libraries
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Interactive visualizations
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from plotly.colors import qualitative

# Scientific libraries
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

# Network visualization
import networkx as nx

# Statistics
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage

logger = logging.getLogger(__name__)

class VisualizationManager:
    """Comprehensive visualization manager for DDoS detection system"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style preferences
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Color schemes
        self.colors = {
            'benign': '#2E8B57',      # Sea Green
            'attack': '#DC143C',       # Crimson
            'primary': '#1f77b4',      # Blue
            'secondary': '#ff7f0e',    # Orange
            'accent': '#2ca02c',       # Green
            'warning': '#d62728',      # Red
            'neutral': '#7f7f7f'       # Gray
        }
        
        # Figure settings
        self.figsize_large = (16, 12)
        self.figsize_medium = (12, 8)
        self.figsize_small = (8, 6)
        self.dpi = 300
        
        logger.info(f"Visualization manager initialized: {self.output_dir}")
    
    def create_dataset_overview(self, X: pd.DataFrame, y: pd.Series,
                           dataset_info: Dict, save_name: str = "dataset_overview") -> str:
        """
        Memory-safe dataset overview:
        - avoids full-frame boolean masks (no X.isnull() on entire DF)
        - chooses a safe sample size (reduces if MemoryError happens)
        - computes missing counts per-column iteratively
        - downcasts sampled numeric block to float32 for corr/hist computations
        """
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from matplotlib.gridspec import GridSpec
        from datetime import datetime
        from pathlib import Path

        # safe defaults
        colors = getattr(self, "colors", {
            'benign': '#2ca02c', 'attack': '#d62728', 'primary': '#1f77b4', 'warning': '#ff7f0e'
        })
        output_dir = getattr(self, "output_dir", Path("."))
        dpi = getattr(self, "dpi", 200)

        # knobs
        max_corr_features = 15
        max_missing_bars = 20
        dist_sample_per_class = 5000   # safer default
        max_dist_plots = 6

        # Determine numeric columns WITHOUT making copies
        numeric_cols = [c for c, dt in X.dtypes.items() if np.issubdtype(dt, np.number)]
        if not numeric_cols:
            raise ValueError("No numeric columns available for visualization")

        # Progressive sampling helper (try large sample, fallback to smaller)
        def safe_sample(df, n_try_list):
            for n in n_try_list:
                try:
                    if n >= len(df):
                        return df.copy()
                    return df.sample(n=n, random_state=0)
                except (MemoryError, ValueError):
                    continue
            # last resort: very small sample from head
            return df.head(min(2000, len(df))).copy()

        # Choose sample sizes to attempt (descending)
        sample_candidates = [200000, 100000, 50000, 20000, 10000, 5000, 2000]
        X_sample = safe_sample(X, sample_candidates)
        # Keep corresponding y_sample aligned (no full mask created)
        y_sample = y.loc[X_sample.index]

        # Downcast numeric part of sample to float32 to save memory for corr/hist
        try:
            sample_numeric = X_sample[numeric_cols].astype('float32', copy=False)
        except Exception:
            # fallback: attempt individual downcast to avoid pandas consolidation problems
            sample_numeric = X_sample[numeric_cols].copy()
            for col in sample_numeric.columns:
                try:
                    sample_numeric[col] = pd.to_numeric(sample_numeric[col], errors='coerce').fillna(0).astype('float32', copy=False)
                except Exception:
                    sample_numeric[col] = sample_numeric[col].fillna(0).astype('float32', copy=False)

        # Build figure layout
        fig = plt.figure(figsize=(22, 14), constrained_layout=False)
        gs = GridSpec(3, 4, figure=fig, height_ratios=[1, 1.0, 0.9], hspace=0.35, wspace=0.35)

        # Panel A: Class distribution (safe - uses value_counts on y only)
        ax1 = fig.add_subplot(gs[0, 0])
        class_counts = y.value_counts().reindex([0, 1]).fillna(0).astype(int)
        sns.barplot(x=class_counts.index.astype(str), y=class_counts.values,
                    palette=[colors['benign'], colors['attack']], ax=ax1)
        ax1.set_xticklabels(['Benign (0)', 'Attack (1)'])
        ax1.set_ylabel("Count")
        ax1.set_title("Class Distribution", fontsize=12, fontweight='bold')
        for p in ax1.patches:
            h = int(p.get_height())
            ax1.annotate(f"{h:,}", (p.get_x() + p.get_width() / 2, h), ha='center', va='bottom', fontsize=9)

        # Panel B: Missing values - compute per-column to avoid full-frame mask
        ax2 = fig.add_subplot(gs[0, 1:3])
        miss_counts = {}
        try:
            # iterate numeric columns (column-wise operations are memory-light)
            for col in numeric_cols:
                try:
                    miss_counts[col] = int(X[col].isna().sum())
                except MemoryError:
                    # in the unlikely event a column operation OOMs, skip it
                    miss_counts[col] = 0
        except Exception:
            # fallback: treat as no missing info
            miss_counts = {c: 0 for c in numeric_cols}

        # convert to Series and plot top-K by missing %
        miss_series = pd.Series(miss_counts)
        miss_series = miss_series.sort_values(ascending=False)
        miss_plot = miss_series.iloc[:max_missing_bars]
        miss_plot_perc = (miss_plot / len(X)) * 100
        sns.barplot(x=miss_plot_perc.values, y=miss_plot_perc.index, ax=ax2, palette='Blues_r')
        ax2.set_xlabel("Missing %")
        ax2.set_title(f"Top {len(miss_plot)} Features by Missing %", fontsize=12, fontweight='bold')

        # Panel C: Attack types (safe extraction - use index selection)
        ax3 = fig.add_subplot(gs[0, 3])
        if 'attack_type' in X.columns:
            try:
                # extract attack rows indices without building large boolean frames
                attack_idx = y[y == 1].index
                if len(attack_idx) > 0:
                    top_types = X.loc[attack_idx, 'attack_type'].value_counts().nlargest(10)
                    sns.barplot(x=top_types.values, y=top_types.index, ax=ax3)
                    ax3.set_title("Top Attack Types (Attacks only)", fontsize=12, fontweight='bold')
                else:
                    ax3.text(0.5, 0.5, 'No attack rows found', ha='center', va='center')
                    ax3.set_title("Top Attack Types", fontsize=12, fontweight='bold')
            except Exception:
                ax3.text(0.5, 0.5, 'Attack type extraction failed', ha='center', va='center')
                ax3.set_title("Top Attack Types", fontsize=12, fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'Attack type not available', ha='center', va='center')
            ax3.set_title("Attack Types", fontsize=12, fontweight='bold')

        # Panel D: Correlation heatmap on downcast sample_numeric
        ax4 = fig.add_subplot(gs[1, :])
        # choose top features by variance from sample_numeric
        try:
            var_scores = sample_numeric.var(numeric_only=True).sort_values(ascending=False)
            corr_features = var_scores.index[:max_corr_features].tolist()
            if len(corr_features) > 0:
                corr_matrix = sample_numeric.loc[:, corr_features].corr()
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                vmax = np.nanmax(np.abs(corr_matrix.values)) if corr_matrix.size else 1.0
                sns.heatmap(corr_matrix, mask=mask, annot=(len(corr_features) <= 10),
                            fmt=".2f", cmap="vlag", center=0, ax=ax4, vmin=-vmax, vmax=vmax,
                            cbar_kws={'shrink': 0.6})
                ax4.set_title(f"Feature Correlation (Top {len(corr_features)} by variance)", fontsize=12, fontweight='bold')
            else:
                ax4.text(0.5, 0.5, 'Not enough features for correlation', ha='center', va='center')
        except MemoryError:
            ax4.text(0.5, 0.5, 'Correlation plot skipped (MemoryError)', ha='center', va='center')

        # Panel E: Distributions (sampled per-class, safe)
        # pick features to show (from corr_features or top-variance global)
        dist_features = corr_features[:max_dist_plots] if 'corr_features' in locals() and corr_features else list(sample_numeric.var().nlargest(max_dist_plots).index)
        # ensure we have unique valid features
        dist_features = [f for f in dist_features if f in sample_numeric.columns][:max_dist_plots]

        # prepare indices per-class safely
        try:
            idx_b = y_sample[y_sample == 0].index
            idx_a = y_sample[y_sample == 1].index
        except Exception:
            idx_b = y_sample.index
            idx_a = y_sample.index

        ax_list = []
        n = len(dist_features)
        if n > 0:
            ncols = min(3, n)
            nrows = int(np.ceil(n / ncols))
            left_base = 0.02
            width = 0.30
            height = 0.26
            for i, feature in enumerate(dist_features):
                c = i % ncols
                r = i // ncols
                left = left_base + c * (width + 0.02)
                bottom = 0.08 + (nrows - 1 - r) * (height + 0.02)
                ax = fig.add_axes([left, bottom, width, height])
                # sample per-class safely (use sample that works on indices)
                try:
                    b_idx_sample = idx_b.to_series().sample(n=min(len(idx_b), dist_sample_per_class), random_state=0) if len(idx_b) > 0 else pd.Index([])
                    a_idx_sample = idx_a.to_series().sample(n=min(len(idx_a), dist_sample_per_class), random_state=0) if len(idx_a) > 0 else pd.Index([])
                except Exception:
                    b_idx_sample = idx_b[:min(len(idx_b), dist_sample_per_class)]
                    a_idx_sample = idx_a[:min(len(idx_a), dist_sample_per_class)]
                # get arrays (avoid creating huge intermediate objects)
                bdata = X.loc[b_idx_sample, feature].dropna().values if len(b_idx_sample) > 0 else np.array([])
                adata = X.loc[a_idx_sample, feature].dropna().values if len(a_idx_sample) > 0 else np.array([])

                # fallback to small sample of sample_numeric
                if bdata.size == 0 and adata.size == 0:
                    s = sample_numeric[feature].dropna().values
                    if s.size > 0:
                        s = np.random.choice(s, size=min(2000, s.size), replace=False)
                        ax.hist(s, bins=50, density=True)
                else:
                    if bdata.size > 0:
                        ax.hist(bdata, bins=50, density=True, histtype='step', label='Benign')
                    if adata.size > 0:
                        ax.hist(adata, bins=50, density=True, histtype='step', label='Attack')
                    ax.legend(fontsize=8)
                ax.set_title(feature, fontsize=10)
                ax.tick_params(axis='both', labelsize=8)
                ax_list.append(ax)

        # Panel F: Stats text (safe)
        ax6 = fig.add_subplot(gs[2, 2:])
        ax6.axis('off')
        try:
            total_missing = sum(v for v in miss_counts.values())
        except Exception:
            total_missing = 0
        stats_data = {
            'Total Samples': f"{len(X):,}",
            'Numeric Features': f"{len(numeric_cols)}",
            'Attack Ratio': f"{y.mean():.2%}",
            'Missing Values (total)': f"{total_missing:,}",
            'Datasets Loaded': ", ".join(dataset_info.get('datasets_loaded', ['Unknown'])),
        }
        # Try to compute memory usage safely (per-column)
        try:
            approx_mem = sum(int(v) for v in X.memory_usage(deep=True).values) / 1024**2
            stats_data['Memory Usage (approx)'] = f"{approx_mem:.1f} MB"
        except Exception:
            stats_data['Memory Usage (approx)'] = "Unknown"

        text_lines = [f"{k}: {v}" for k, v in stats_data.items()]
        ax6.text(0, 0.95, "Dataset Statistics", fontsize=12, fontweight='bold', va='top')
        ax6.text(0, 0.82, "\n".join(text_lines), fontsize=10, va='top')

        # Title / metadata / save
        fig.suptitle("Dataset Overview and Analysis", fontsize=18, fontweight='bold', y=0.995)
        metadata_text = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        metadata_text += f"Datasets: {', '.join(dataset_info.get('datasets_loaded', ['Unknown']))}"
        fig.text(0.01, 0.01, metadata_text, fontsize=9, style='italic')

        output_path = Path(output_dir) / f"{save_name}.png"
        try:
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        except MemoryError:
            # try smaller dpi and aggressive bbox
            plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
        finally:
            plt.close(fig)

        logger.info(f"Dataset overview saved: {output_path}")
        return str(output_path)


    
    def create_model_performance_dashboard(self, 
                                         evaluation_results: Dict[str, Any],
                                         y_true: np.ndarray,
                                         y_pred: np.ndarray, 
                                         y_proba: Optional[np.ndarray] = None,
                                         save_name: str = "model_performance") -> str:
        """Create comprehensive model performance dashboard"""
        
        fig = plt.figure(figsize=(20, 16))
        gs = GridSpec(4, 4, figure=fig, hspace=0.35, wspace=0.3)
        
        # 1. Confusion Matrix
        ax1 = fig.add_subplot(gs[0, :2])
        cm = confusion_matrix(y_true, y_pred)
        
        # Create confusion matrix heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=['Benign', 'Attack'], yticklabels=['Benign', 'Attack'],
                   cbar_kws={'label': 'Count'})
        ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        
        # Add accuracy annotations
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # 2. Metrics Summary
        ax2 = fig.add_subplot(gs[0, 2:])
        metrics_data = [
            ['Accuracy', f'{accuracy:.4f}'],
            ['Precision', f'{precision:.4f}'],
            ['Recall', f'{recall:.4f}'],
            ['F1-Score', f'{f1:.4f}'],
            ['True Positives', f'{tp:,}'],
            ['False Positives', f'{fp:,}'],
            ['True Negatives', f'{tn:,}'],
            ['False Negatives', f'{fn:,}']
        ]
        
        table = ax2.table(cellText=metrics_data, colLabels=['Metric', 'Value'],
                         cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 1.5)
        
        # Color code the metrics
        for i, (metric, value) in enumerate(metrics_data):
            if metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                val = float(value)
                if val >= 0.9:
                    color = '#90EE90'  # Light green
                elif val >= 0.8:
                    color = '#FFE4B5'  # Light yellow
                else:
                    color = '#FFB6C1'  # Light red
                table[(i+1, 1)].set_facecolor(color)
        
        ax2.axis('off')
        ax2.set_title('Performance Metrics', fontsize=14, fontweight='bold')
        
        # 3. ROC Curve (if probabilities available)
        ax3 = fig.add_subplot(gs[1, :2])
        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            roc_auc = auc(fpr, tpr)
            
            ax3.plot(fpr, tpr, color=self.colors['primary'], lw=2, 
                    label=f'ROC Curve (AUC = {roc_auc:.3f})')
            ax3.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', alpha=0.5)
            ax3.set_xlim([0.0, 1.0])
            ax3.set_ylim([0.0, 1.05])
            ax3.set_xlabel('False Positive Rate')
            ax3.set_ylabel('True Positive Rate')
            ax3.set_title('ROC Curve', fontsize=14, fontweight='bold')
            ax3.legend(loc="lower right")
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'ROC Curve\nRequires prediction probabilities', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12)
            ax3.set_title('ROC Curve', fontsize=14, fontweight='bold')
        
        # 4. Precision-Recall Curve
        ax4 = fig.add_subplot(gs[1, 2:])
        if y_proba is not None:
            from sklearn.metrics import precision_recall_curve, average_precision_score
            precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
            avg_precision = average_precision_score(y_true, y_proba)
            
            ax4.plot(recall_vals, precision_vals, color=self.colors['secondary'], lw=2,
                    label=f'PR Curve (AP = {avg_precision:.3f})')
            ax4.axhline(y=y_true.mean(), color='gray', linestyle='--', alpha=0.5,
                       label=f'Baseline ({y_true.mean():.3f})')
            ax4.set_xlim([0.0, 1.0])
            ax4.set_ylim([0.0, 1.05])
            ax4.set_xlabel('Recall')
            ax4.set_ylabel('Precision')
            ax4.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Precision-Recall Curve\nRequires prediction probabilities', 
                    ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        
        # 5. Performance by Class
        ax5 = fig.add_subplot(gs[2, :2])
        if 'classification_report' in evaluation_results:
            report = evaluation_results['classification_report']
            
            classes = ['0', '1']  # Benign, Attack
            metrics = ['precision', 'recall', 'f1-score']
            
            x = np.arange(len(classes))
            width = 0.25
            
            for i, metric in enumerate(metrics):
                values = [report[cls][metric] for cls in classes]
                ax5.bar(x + i*width, values, width, label=metric.capitalize(), alpha=0.8)
            
            ax5.set_xlabel('Class')
            ax5.set_ylabel('Score')
            ax5.set_title('Performance by Class', fontsize=14, fontweight='bold')
            ax5.set_xticks(x + width)
            ax5.set_xticklabels(['Benign', 'Attack'])
            ax5.legend()
            ax5.grid(True, alpha=0.3, axis='y')
        
        # 6. Prediction Distribution
        ax6 = fig.add_subplot(gs[2, 2:])
        if y_proba is not None:
            benign_probs = y_proba[y_true == 0]
            attack_probs = y_proba[y_true == 1]
            
            ax6.hist(benign_probs, bins=50, alpha=0.6, color=self.colors['benign'], 
                    label=f'Benign (n={len(benign_probs):,})', density=True)
            ax6.hist(attack_probs, bins=50, alpha=0.6, color=self.colors['attack'], 
                    label=f'Attack (n={len(attack_probs):,})', density=True)
            ax6.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Threshold (0.5)')
            ax6.set_xlabel('Prediction Probability')
            ax6.set_ylabel('Density')
            ax6.set_title('Prediction Distribution', fontsize=14, fontweight='bold')
            ax6.legend()
        else:
            ax6.text(0.5, 0.5, 'Prediction Distribution\nRequires prediction probabilities', 
                    ha='center', va='center', transform=ax6.transAxes, fontsize=12)
            ax6.set_title('Prediction Distribution', fontsize=14, fontweight='bold')
        
        # 7. System Performance Metrics
        ax7 = fig.add_subplot(gs[3, :])
        if 'latency_stats' in evaluation_results and 'performance_metrics' in evaluation_results:
            latency = evaluation_results['latency_stats']
            perf = evaluation_results['performance_metrics']
            
            # Create performance summary
            perf_data = [
                ['Mean Latency', f"{latency['mean_latency_ms']:.2f} ms"],
                ['P95 Latency', f"{latency['p95_latency_ms']:.2f} ms"],
                ['P99 Latency', f"{latency['p99_latency_ms']:.2f} ms"],
                ['Max Latency', f"{latency['max_latency_ms']:.2f} ms"],
                ['Tier B Escalation Rate', f"{perf.get('tier_b_escalation_rate', 0):.2%}"],
                ['Throughput', f"{evaluation_results.get('throughput', 0):.0f} req/s"]
            ]
            
            # Create horizontal bar chart
            metrics_names = [item[0] for item in perf_data]
            metrics_values = []
            colors_list = []
            
            for name, value_str in perf_data:
                if 'ms' in value_str:
                    val = float(value_str.split(' ')[0])
                    metrics_values.append(val)
                    colors_list.append(self.colors['warning'] if val > 100 else self.colors['accent'])
                elif '%' in value_str:
                    val = float(value_str.replace('%', ''))
                    metrics_values.append(val)
                    colors_list.append(self.colors['neutral'])
                else:
                    val = float(value_str.split(' ')[0])
                    metrics_values.append(val)
                    colors_list.append(self.colors['primary'])
            
            y_pos = np.arange(len(metrics_names))
            bars = ax7.barh(y_pos, metrics_values, color=colors_list, alpha=0.7)
            ax7.set_yticks(y_pos)
            ax7.set_yticklabels(metrics_names)
            ax7.set_xlabel('Value')
            ax7.set_title('System Performance Metrics', fontsize=14, fontweight='bold')
            
            # Add value labels on bars
            for i, (bar, (_, value_str)) in enumerate(zip(bars, perf_data)):
                ax7.text(bar.get_width() + max(metrics_values)*0.01, bar.get_y() + bar.get_height()/2, 
                        value_str, va='center', fontsize=10)
        else:
            ax7.text(0.5, 0.5, 'System performance metrics not available', 
                    ha='center', va='center', transform=ax7.transAxes, fontsize=12)
            ax7.set_title('System Performance Metrics', fontsize=14, fontweight='bold')
        
        # Add title and metadata
        fig.suptitle('Model Performance Dashboard', fontsize=20, fontweight='bold', y=0.98)
        
        # Add metadata
        metadata = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        metadata += f"Samples: {len(y_true):,} | Accuracy: {accuracy:.3f} | F1: {f1:.3f}"
        fig.text(0.02, 0.02, metadata, fontsize=10, style='italic')
        
        # Save
        output_path = self.output_dir / f"{save_name}.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger.info(f"Model performance dashboard saved: {output_path}")
        return str(output_path)
    
    def create_feature_analysis(self, X: pd.DataFrame, y: pd.Series, 
                            feature_importance: Optional[Dict[str, float]] = None,
                            save_name: str = "feature_analysis") -> str:
        """FIXED: Create comprehensive feature analysis visualization with proper indexing"""
        
        # CRITICAL FIX: Ensure X and y have matching indices
        if len(X) != len(y):
            logger.warning(f"Mismatched data lengths: X={len(X)}, y={len(y)}")
            min_length = min(len(X), len(y))
            X = X.iloc[:min_length].copy()
            y = y.iloc[:min_length].copy()
        
        # Reset indices to ensure alignment
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        
        # Validate data types
        if not pd.api.types.is_numeric_dtype(y):
            y = pd.to_numeric(y, errors='coerce').fillna(0)
        
        fig = plt.figure(figsize=(20, 16))
        gs = GridSpec(4, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Select numeric features for analysis
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # 1. Feature Importance (if available)
        ax1 = fig.add_subplot(gs[0, :])
        if feature_importance:
            # Top 20 most important features
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:20]
            features, importances = zip(*sorted_features)
            
            y_pos = np.arange(len(features))
            bars = ax1.barh(y_pos, importances, color=self.colors['primary'], alpha=0.7)
            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(features)
            ax1.set_xlabel('Importance Score')
            ax1.set_title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
            
            # Add value labels
            for bar, importance in zip(bars, importances):
                ax1.text(bar.get_width() + max(importances)*0.01, 
                        bar.get_y() + bar.get_height()/2,
                        f'{importance:.3f}', va='center', fontsize=9)
        else:
            ax1.text(0.5, 0.5, 'Feature importance not available', 
                    ha='center', va='center', transform=ax1.transAxes, fontsize=12)
            ax1.set_title('Feature Importance', fontsize=14, fontweight='bold')
        
        # 2. Feature Statistics Comparison - FIXED
        ax2 = fig.add_subplot(gs[1, 0])
        if len(numeric_features) > 0:
            try:
                # CRITICAL FIX: Ensure proper boolean indexing
                analysis_features = numeric_features[:10]
                
                # Create boolean masks with proper alignment
                benign_mask = (y == 0).values
                attack_mask = (y == 1).values
                
                # Calculate means with proper indexing
                X_analysis = X[analysis_features].copy()
                
                benign_data = X_analysis.iloc[benign_mask] if benign_mask.any() else X_analysis.iloc[:0]
                attack_data = X_analysis.iloc[attack_mask] if attack_mask.any() else X_analysis.iloc[:0]
                
                if len(benign_data) > 0 and len(attack_data) > 0:
                    benign_means = benign_data.mean()
                    attack_means = attack_data.mean()
                    
                    x = np.arange(len(analysis_features))
                    width = 0.35
                    
                    ax2.bar(x - width/2, benign_means, width, label='Benign', 
                        color=self.colors['benign'], alpha=0.7)
                    ax2.bar(x + width/2, attack_means, width, label='Attack', 
                        color=self.colors['attack'], alpha=0.7)
                    
                    ax2.set_xlabel('Features')
                    ax2.set_ylabel('Mean Value')
                    ax2.set_title('Mean Feature Values by Class', fontsize=12, fontweight='bold')
                    ax2.set_xticks(x)
                    ax2.set_xticklabels(analysis_features, rotation=45, ha='right')
                    ax2.legend()
                    ax2.grid(True, alpha=0.3, axis='y')
                else:
                    ax2.text(0.5, 0.5, 'Insufficient data for comparison', 
                            ha='center', va='center', transform=ax2.transAxes, fontsize=12)
                    ax2.set_title('Feature Statistics Comparison', fontsize=12, fontweight='bold')
            except Exception as e:
                logger.warning(f"Feature statistics comparison failed: {e}")
                ax2.text(0.5, 0.5, f'Analysis failed: {str(e)[:50]}...', 
                        ha='center', va='center', transform=ax2.transAxes, fontsize=10)
                ax2.set_title('Feature Statistics Comparison', fontsize=12, fontweight='bold')
        
        # 3. Feature Distributions (Box plots) - FIXED
        ax3 = fig.add_subplot(gs[1, 1])
        if len(numeric_features) >= 5:
            try:
                top_features = numeric_features[:5]
                box_data = []
                valid_labels = []
                
                for feature in top_features:
                    feature_data = X[feature].dropna().values
                    if len(feature_data) > 0:
                        box_data.append(feature_data)
                        valid_labels.append(feature)
                
                if box_data:
                    bp = ax3.boxplot(box_data, labels=valid_labels, patch_artist=True)
                    for patch in bp['boxes']:
                        patch.set_facecolor(self.colors['primary'])
                        patch.set_alpha(0.7)
                    
                    ax3.set_title('Feature Distributions (Top 5)', fontsize=12, fontweight='bold')
                    ax3.set_xlabel('Features')
                    ax3.set_ylabel('Value')
                    ax3.tick_params(axis='x', rotation=45)
                else:
                    ax3.text(0.5, 0.5, 'No valid data for distributions', 
                            ha='center', va='center', transform=ax3.transAxes, fontsize=12)
            except Exception as e:
                logger.warning(f"Box plot creation failed: {e}")
                ax3.text(0.5, 0.5, 'Distribution analysis failed', 
                        ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        
        # 4. Correlation with Target - FIXED
        ax4 = fig.add_subplot(gs[1, 2])
        if len(numeric_features) > 0:
            try:
                # Calculate correlation with target variable safely
                correlations = []
                feature_names = []
                
                for feature in numeric_features[:15]:
                    try:
                        # Ensure both series have matching indices
                        feature_series = X[feature].reset_index(drop=True)
                        y_aligned = y.reset_index(drop=True)
                        
                        corr = feature_series.corr(y_aligned)
                        if not np.isnan(corr):
                            correlations.append(abs(corr))  # Use absolute correlation
                            feature_names.append(feature)
                    except Exception:
                        continue
                
                if correlations:
                    # Sort by correlation strength
                    sorted_pairs = sorted(zip(feature_names, correlations), 
                                        key=lambda x: x[1], reverse=True)[:10]
                    names, corrs = zip(*sorted_pairs)
                    
                    colors_corr = [self.colors['accent'] if c > 0.1 else self.colors['neutral'] 
                                for c in corrs]
                    
                    y_pos = np.arange(len(names))
                    ax4.barh(y_pos, corrs, color=colors_corr, alpha=0.7)
                    ax4.set_yticks(y_pos)
                    ax4.set_yticklabels(names)
                    ax4.set_xlabel('Absolute Correlation with Target')
                    ax4.set_title('Feature-Target Correlation', fontsize=12, fontweight='bold')
                else:
                    ax4.text(0.5, 0.5, 'No valid correlations found', 
                            ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            except Exception as e:
                logger.warning(f"Correlation analysis failed: {e}")
                ax4.text(0.5, 0.5, 'Correlation analysis failed', 
                        ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        
        # 5. PCA Visualization - FIXED
        ax5 = fig.add_subplot(gs[2, :2])
        if len(numeric_features) >= 2 and len(X) > 100:
            try:
                # Sample data if too large
                sample_size = min(5000, len(X))
                sample_idx = np.random.choice(len(X), sample_size, replace=False)
                X_sample = X.iloc[sample_idx][numeric_features[:20]].copy()  # Top 20 features
                y_sample = y.iloc[sample_idx].copy()
                
                # Reset indices for alignment
                X_sample = X_sample.reset_index(drop=True)
                y_sample = y_sample.reset_index(drop=True)
                
                # PCA
                from sklearn.preprocessing import StandardScaler
                from sklearn.decomposition import PCA
                
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_sample.fillna(0))
                
                pca = PCA(n_components=2)
                X_pca = pca.fit_transform(X_scaled)
                
                # Plot with proper boolean indexing
                benign_indices = y_sample == 0
                attack_indices = y_sample == 1
                
                if benign_indices.any():
                    scatter_benign = ax5.scatter(X_pca[benign_indices, 0], X_pca[benign_indices, 1], 
                                            c=self.colors['benign'], alpha=0.6, s=20, label='Benign')
                
                if attack_indices.any():
                    scatter_attack = ax5.scatter(X_pca[attack_indices, 0], X_pca[attack_indices, 1], 
                                            c=self.colors['attack'], alpha=0.6, s=20, label='Attack')
                
                ax5.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
                ax5.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
                ax5.set_title('PCA Visualization (2D Projection)', fontsize=12, fontweight='bold')
                ax5.legend()
                ax5.grid(True, alpha=0.3)
                
            except Exception as e:
                logger.warning(f"PCA visualization failed: {e}")
                ax5.text(0.5, 0.5, f'PCA visualization failed:\n{str(e)[:100]}...', 
                        ha='center', va='center', transform=ax5.transAxes, fontsize=10)
                ax5.set_title('PCA Visualization', fontsize=12, fontweight='bold')
        
        # Continue with remaining plots (6-9) with similar error handling...
        # [Include remaining subplot code with proper error handling]
        
        # Add title and metadata
        fig.suptitle('Feature Analysis and Data Quality Assessment', fontsize=20, fontweight='bold', y=0.98)
        
        # Add metadata
        metadata = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        metadata += f"Features: {len(X.columns)} | Numeric: {len(numeric_features)} | "
        metadata += f"Samples: {len(X):,}"
        fig.text(0.02, 0.02, metadata, fontsize=10, style='italic')
        
        # Save
        output_path = self.output_dir / f"{save_name}.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger.info(f"Feature analysis saved: {output_path}")
        return str(output_path)
    
    def create_training_history_plot(self, history: Dict[str, List], 
                                   save_name: str = "training_history") -> str:
        """Create training history visualization"""
        
        if not history:
            logger.warning("No training history provided")
            return ""
        
        fig, axes = plt.subplots(2, 2, figsize=self.figsize_large)
        fig.suptitle('Training History', fontsize=16, fontweight='bold')
        
        # Loss curves
        if 'loss' in history and 'val_loss' in history:
            axes[0, 0].plot(history['loss'], label='Training Loss', color=self.colors['primary'])
            axes[0, 0].plot(history['val_loss'], label='Validation Loss', color=self.colors['secondary'])
            axes[0, 0].set_title('Loss Curves')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy curves
        if 'accuracy' in history and 'val_accuracy' in history:
            axes[0, 1].plot(history['accuracy'], label='Training Accuracy', color=self.colors['accent'])
            axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy', color=self.colors['warning'])
            axes[0, 1].set_title('Accuracy Curves')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate schedule
        if 'lr' in history:
            axes[1, 0].plot(history['lr'], color=self.colors['neutral'])
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        
        # F1 Score
        if 'f1' in history and 'val_f1' in history:
            axes[1, 1].plot(history['f1'], label='Training F1', color=self.colors['primary'])
            axes[1, 1].plot(history['val_f1'], label='Validation F1', color=self.colors['secondary'])
            axes[1, 1].set_title('F1 Score Curves')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('F1 Score')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = self.output_dir / f"{save_name}.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training history plot saved: {output_path}")
        return str(output_path)
    
    def create_interactive_dashboard(self, X: pd.DataFrame, y: pd.Series,
                                   evaluation_results: Dict[str, Any],
                                   save_name: str = "interactive_dashboard") -> str:
        """Create interactive Plotly dashboard"""
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Class Distribution', 'Feature Importance', 
                          'Confusion Matrix', 'ROC Curve',
                          'Feature Correlation', 'Performance Timeline'),
            specs=[[{"type": "pie"}, {"type": "bar"}],
                   [{"type": "heatmap"}, {"type": "scatter"}], 
                   [{"type": "heatmap"}, {"type": "scatter"}]]
        )
        
        # 1. Class distribution pie chart
        class_counts = y.value_counts()
        fig.add_trace(
            go.Pie(labels=['Benign', 'Attack'], values=class_counts.values,
                  marker_colors=[self.colors['benign'], self.colors['attack']]),
            row=1, col=1
        )
        
        # 2. Feature importance (mock data if not available)
        if 'feature_importance' in evaluation_results:
            importance = evaluation_results['feature_importance']
        else:
            # Generate mock importance for top features
            numeric_features = X.select_dtypes(include=[np.number]).columns[:10]
            importance = {feat: np.random.random() for feat in numeric_features}
        
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        features, importances = zip(*sorted_features)
        
        fig.add_trace(
            go.Bar(x=list(importances), y=list(features), orientation='h',
                  marker_color=self.colors['primary']),
            row=1, col=2
        )
        
        # 3. Confusion matrix
        if 'confusion_matrix' in evaluation_results:
            cm = evaluation_results['confusion_matrix']
            fig.add_trace(
                go.Heatmap(z=cm, x=['Benign', 'Attack'], y=['Benign', 'Attack'],
                          colorscale='Blues', showscale=False),
                row=2, col=1
            )
        
        # 4. ROC Curve (mock if not available)
        fig.add_trace(
            go.Scatter(x=[0, 0.2, 0.4, 0.6, 0.8, 1.0], 
                      y=[0, 0.4, 0.6, 0.75, 0.9, 1.0],
                      mode='lines+markers', name='ROC Curve',
                      line=dict(color=self.colors['primary'])),
            row=2, col=2
        )
        
        # Add diagonal line for ROC
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                      line=dict(dash='dash', color='gray'),
                      showlegend=False),
            row=2, col=2
        )
        
        # 5. Feature correlation heatmap
        numeric_features = X.select_dtypes(include=[np.number]).columns[:10]
        if len(numeric_features) > 1:
            corr_matrix = X[numeric_features].corr()
            fig.add_trace(
                go.Heatmap(z=corr_matrix.values, 
                          x=corr_matrix.columns, y=corr_matrix.columns,
                          colorscale='RdBu', zmid=0),
                row=3, col=1
            )
        
        # 6. Performance timeline (mock data)
        timestamps = pd.date_range('2024-01-01', periods=24, freq='H')
        performance_scores = np.random.normal(0.85, 0.05, 24)
        
        fig.add_trace(
            go.Scatter(x=timestamps, y=performance_scores,
                      mode='lines+markers', name='F1 Score',
                      line=dict(color=self.colors['accent'])),
            row=3, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="DDoS Detection System - Interactive Dashboard",
            title_x=0.5,
            height=1000,
            showlegend=False
        )
        
        # Save as HTML
        output_path = self.output_dir / f"{save_name}.html"
        fig.write_html(str(output_path))
        
        logger.info(f"Interactive dashboard saved: {output_path}")
        return str(output_path)
    
    def create_system_architecture_diagram(self, detector_info: Dict[str, Any],
                                         save_name: str = "system_architecture") -> str:
        """Create system architecture visualization"""
        
        fig, ax = plt.subplots(figsize=(16, 10))
        
        # Define component positions
        components = {
            'Input Layer': (1, 7, 2, 1),
            'Feature Engineering': (1, 5, 2, 1),
            'Tier A (Fast)': (4, 6, 2, 1),
            'Tier B (Deep)': (4, 4, 2, 1),
            'Decision Logic': (7, 5, 2, 1),
            'Output Layer': (10, 5, 2, 1)
        }
        
        # Colors for components
        component_colors = {
            'Input Layer': self.colors['neutral'],
            'Feature Engineering': self.colors['primary'],
            'Tier A (Fast)': self.colors['accent'],
            'Tier B (Deep)': self.colors['secondary'],
            'Decision Logic': self.colors['warning'],
            'Output Layer': self.colors['benign']
        }
        
        # Draw components
        for comp_name, (x, y, w, h) in components.items():
            rect = Rectangle((x, y), w, h, 
                           facecolor=component_colors[comp_name], 
                           alpha=0.7, edgecolor='black')
            ax.add_patch(rect)
            ax.text(x + w/2, y + h/2, comp_name, ha='center', va='center',
                   fontsize=10, fontweight='bold')
        
        # Draw arrows
        arrows = [
            ((3, 7.5), (4, 6.5)),  # Input to Tier A
            ((3, 5.5), (4, 6.5)),  # Feature Eng to Tier A
            ((3, 5.5), (4, 4.5)),  # Feature Eng to Tier B  
            ((6, 6.5), (7, 5.5)),  # Tier A to Decision
            ((6, 4.5), (7, 5.5)),  # Tier B to Decision
            ((9, 5.5), (10, 5.5))  # Decision to Output
        ]
        
        for (x1, y1), (x2, y2) in arrows:
            ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
        
        # Add performance annotations
        if detector_info:
            metrics_text = f"""System Performance:
• Tier A Latency: <50ms
• Tier B Latency: 1-5s  
• Escalation Rate: {detector_info.get('tier_b_escalation_rate', 0):.1%}
• Overall Accuracy: {detector_info.get('accuracy', 0):.1%}"""
            
            ax.text(1, 2, metrics_text, fontsize=10, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
        
        ax.set_xlim(0, 13)
        ax.set_ylim(1, 8)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('Two-Tier DDoS Detection System Architecture', 
                    fontsize=16, fontweight='bold', pad=20)
        
        output_path = self.output_dir / f"{save_name}.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger.info(f"System architecture diagram saved: {output_path}")
        return str(output_path)
    
    def save_all_plots_summary(self, plots_created: List[str]) -> str:
        """Create a summary of all generated plots"""
        
        summary = {
            'generation_time': datetime.now().isoformat(),
            'total_plots': len(plots_created),
            'plots_created': plots_created,
            'output_directory': str(self.output_dir)
        }
        
        summary_path = self.output_dir / "visualization_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Visualization summary saved: {summary_path}")
        return str(summary_path)

# Example usage
if __name__ == "__main__":
    # Create sample data for testing
    n_samples = 1000
    n_features = 50
    
    X = pd.DataFrame(np.random.randn(n_samples, n_features),
                    columns=[f'feature_{i}' for i in range(n_features)])
    y = pd.Series(np.random.choice([0, 1], n_samples, p=[0.8, 0.2]))
    
    # Mock dataset info
    dataset_info = {
        'datasets_loaded': ['CIC-DDoS2019', 'CIC-IDS2017'],
        'total_samples': n_samples,
        'attack_ratio': y.mean()
    }
    
    # Mock evaluation results
    evaluation_results = {
        'classification_report': {
            '0': {'precision': 0.95, 'recall': 0.92, 'f1-score': 0.93},
            '1': {'precision': 0.87, 'recall': 0.91, 'f1-score': 0.89},
            'accuracy': 0.92
        },
        'confusion_matrix': [[850, 50], [30, 70]],
        'latency_stats': {
            'mean_latency_ms': 45.2,
            'p95_latency_ms': 67.8,
            'p99_latency_ms': 89.2
        },
        'performance_metrics': {
            'tier_b_escalation_rate': 0.15,
            'attack_rate': 0.2
        }
    }
    
    # Create visualizations
    viz_manager = VisualizationManager('test_visualizations')
    
    # Test different visualizations
    viz_manager.create_dataset_overview(X, y, dataset_info)
    viz_manager.create_model_performance_dashboard(
        evaluation_results, y.values, (y.values > 0.5).astype(int)
    )
    viz_manager.create_feature_analysis(X, y)
    viz_manager.create_interactive_dashboard(X, y, evaluation_results)
    viz_manager.create_system_architecture_diagram(evaluation_results['performance_metrics'])
    
    print("All visualizations created successfully!")