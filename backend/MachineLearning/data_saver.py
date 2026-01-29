"""
Data Management Utility for DDoS Detection System
Handles saving, loading, and managing synthetic datasets
"""

import os
import pickle
import json
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


class DataManager:
    """Comprehensive data management for DDoS detection datasets"""
    
    def __init__(self, base_dir: str = './'):
        self.base_dir = Path(base_dir)
        self.data_dir = self.base_dir / 'data' / 'synthetic'
        self.plots_dir = self.base_dir / 'plots'
        self.models_dir = self.base_dir / 'models'
        
        # Create directories
        self._ensure_directories()
        
    def _ensure_directories(self):
        """Create all necessary directories"""
        directories = [
            self.data_dir,
            self.plots_dir,
            self.models_dir,
            self.data_dir / 'raw',
            self.data_dir / 'processed',
            self.data_dir / 'metadata'
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f"Ensured directory exists: {directory}")
    
    def save_dataset(self, X: pd.DataFrame, y: pd.Series, 
                    dataset_name: str = None, metadata: Dict = None) -> str:
        """Save dataset with comprehensive metadata"""
        
        if dataset_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dataset_name = f"ddos_dataset_{timestamp}"
        
        logger.info(f"Saving dataset: {dataset_name}")
        
        # Create dataset directory
        dataset_dir = self.data_dir / dataset_name
        dataset_dir.mkdir(exist_ok=True)
        
        # Save features and labels
        features_path = dataset_dir / 'features.csv'
        labels_path = dataset_dir / 'labels.csv'
        combined_path = dataset_dir / 'complete_dataset.csv'
        
        X.to_csv(features_path, index=False)
        y_series = pd.Series(y, name='label') if not isinstance(y, pd.Series) else y
        y_series.to_csv(labels_path, index=False, header=['label'])
        
        # Save combined dataset
        combined_df = X.copy()
        combined_df['label'] = pd.Series(y).reset_index(drop=True) if not isinstance(y, pd.Series) else y.reset_index(drop=True)
        combined_df.to_csv(combined_path, index=False)
        
        # Generate and save metadata
        dataset_metadata = self._generate_metadata(X, y, dataset_name, metadata)
        metadata_path = dataset_dir / 'metadata.json'
        
        with open(metadata_path, 'w') as f:
            json.dump(dataset_metadata, f, indent=2, default=str)
        
        # Save as pickle for faster loading
        pickle_path = dataset_dir / 'dataset.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump({'features': X, 'labels': y, 'metadata': dataset_metadata}, f)
        
        # Generate dataset summary
        self._generate_dataset_summary(X, y, dataset_dir)
        
        logger.info(f"Dataset saved successfully to: {dataset_dir}")
        logger.info(f"Files created:")
        logger.info(f"  - {features_path.name}")
        logger.info(f"  - {labels_path.name}")
        logger.info(f"  - {combined_path.name}")
        logger.info(f"  - {metadata_path.name}")
        logger.info(f"  - {pickle_path.name}")
        logger.info(f"  - dataset_summary.txt")
        
        return str(dataset_dir)
    
    def _generate_metadata(self, X: pd.DataFrame, y: pd.Series, 
                          dataset_name: str, additional_metadata: Dict = None) -> Dict:
        """Generate comprehensive dataset metadata"""
        
        # Ensure y is a pandas Series
        if not isinstance(y, pd.Series):
            y = pd.Series(y)

        metadata = {
            'dataset_info': {
                'name': dataset_name,
                'created_at': datetime.now().isoformat(),
                'total_samples': len(X),
                'n_features': len(X.columns),
                'feature_names': list(X.columns),
            },
            'class_distribution': {
                'total_benign': int((y == 0).sum()),
                'total_attacks': int((y == 1).sum()),
                'attack_ratio': float(y.mean()),
                'class_balance': 'balanced' if 0.4 <= y.mean() <= 0.6 else 'imbalanced'
            },
            'feature_statistics': {
                'numeric_features': len(X.select_dtypes(include=[np.number]).columns),
                'categorical_features': len(X.select_dtypes(exclude=[np.number]).columns),
                'features_with_missing': int(X.isnull().any().sum()),
                'total_missing_values': int(X.isnull().sum().sum())
            },
            'data_quality': {
                'duplicate_rows': int(X.duplicated().sum()),
                'constant_features': int((X.nunique() == 1).sum()),
                'high_cardinality_features': int((X.nunique() > 0.9 * len(X)).sum())
            }
        }
        
        # Add feature value ranges
        numeric_features = X.select_dtypes(include=[np.number])
        if len(numeric_features.columns) > 0:
            metadata['feature_ranges'] = {
                col: {
                    'min': float(numeric_features[col].min()),
                    'max': float(numeric_features[col].max()),
                    'mean': float(numeric_features[col].mean()),
                    'std': float(numeric_features[col].std()),
                    'median': float(numeric_features[col].median())
                }
                for col in numeric_features.columns
            }
        
        # Add class-wise feature statistics
        if len(y.unique()) == 2:
            benign_features = X[y == 0]
            attack_features = X[y == 1]
            
            metadata['class_wise_stats'] = {}
            for col in numeric_features.columns:
                metadata['class_wise_stats'][col] = {
                    'benign_mean': float(benign_features[col].mean()),
                    'attack_mean': float(attack_features[col].mean()),
                    'difference': float(attack_features[col].mean() - benign_features[col].mean()),
                    'separation_ratio': float(abs(attack_features[col].mean() - benign_features[col].mean()) / 
                                            (benign_features[col].std() + attack_features[col].std() + 1e-8))
                }
        
        # Add additional metadata if provided
        if additional_metadata:
            metadata['additional_info'] = additional_metadata
        
        return metadata
    
    def _generate_dataset_summary(self, X: pd.DataFrame, y: pd.Series, dataset_dir: Path):
        """Generate human-readable dataset summary"""
        
        summary_path = dataset_dir / 'dataset_summary.txt'
        
        # Ensure y is a pandas Series
        if not isinstance(y, pd.Series):
            y = pd.Series(y)

        with open(summary_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("DDOS DETECTION DATASET SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dataset Directory: {dataset_dir.name}\n\n")
            
            # Basic statistics
            f.write("DATASET OVERVIEW\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Samples: {len(X):,}\n")
            f.write(f"Features: {len(X.columns)}\n")
            f.write(f"Benign Samples: {(y == 0).sum():,} ({((y == 0).sum() / len(y)):.1%})\n")
            f.write(f"Attack Samples: {(y == 1).sum():,} ({((y == 1).sum() / len(y)):.1%})\n\n")
            
            # Feature information
            f.write("FEATURE INFORMATION\n")
            f.write("-" * 30 + "\n")
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            f.write(f"Numeric Features: {len(numeric_cols)}\n")
            f.write(f"Missing Values: {X.isnull().sum().sum()}\n")
            f.write(f"Duplicate Rows: {X.duplicated().sum()}\n")
            f.write(f"Constant Features: {(X.nunique() == 1).sum()}\n\n")
            
            # Top features by variance
            if len(numeric_cols) > 0:
                feature_vars = X[numeric_cols].var().sort_values(ascending=False)
                f.write("TOP 10 FEATURES BY VARIANCE\n")
                f.write("-" * 30 + "\n")
                for i, (feature, variance) in enumerate(feature_vars.head(10).items(), 1):
                    f.write(f"{i:2d}. {feature}: {variance:.4f}\n")
                f.write("\n")
            
            # Class separation analysis
            if len(y.unique()) == 2:
                f.write("CLASS SEPARATION ANALYSIS\n")
                f.write("-" * 30 + "\n")
                
                separation_scores = {}
                for col in numeric_cols:
                    benign_mean = X[y == 0][col].mean()
                    attack_mean = X[y == 1][col].mean()
                    benign_std = X[y == 0][col].std()
                    attack_std = X[y == 1][col].std()
                    
                    # Calculate separation score
                    mean_diff = abs(attack_mean - benign_mean)
                    pooled_std = np.sqrt((benign_std**2 + attack_std**2) / 2)
                    separation_score = mean_diff / (pooled_std + 1e-8)
                    separation_scores[col] = separation_score
                
                # Sort by separation score
                sorted_separation = sorted(separation_scores.items(), 
                                         key=lambda x: x[1], reverse=True)
                
                f.write("Most separating features (potential leakage risk):\n")
                for i, (feature, score) in enumerate(sorted_separation[:10], 1):
                    risk_level = "HIGH" if score > 2.0 else "MEDIUM" if score > 1.0 else "LOW"
                    f.write(f"{i:2d}. {feature}: {score:.3f} [{risk_level} RISK]\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("FILES IN THIS DATASET:\n")
            f.write("- features.csv: Feature matrix (X)\n")
            f.write("- labels.csv: Target labels (y)\n") 
            f.write("- complete_dataset.csv: Combined features + labels\n")
            f.write("- dataset.pkl: Pickled dataset for fast loading\n")
            f.write("- metadata.json: Detailed dataset metadata\n")
            f.write("- dataset_summary.txt: This human-readable summary\n")
    
    def load_dataset(self, dataset_name: str) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load a previously saved dataset"""
        
        dataset_dir = self.data_dir / dataset_name
        
        if not dataset_dir.exists():
            raise ValueError(f"Dataset '{dataset_name}' not found in {self.data_dir}")
        
        # Try loading from pickle first (faster)
        pickle_path = dataset_dir / 'dataset.pkl'
        if pickle_path.exists():
            logger.info(f"Loading dataset from pickle: {pickle_path}")
            with open(pickle_path, 'rb') as f:
                data = pickle.load(f)
            return data['features'], data['labels'], data['metadata']
        
        # Fall back to CSV loading
        features_path = dataset_dir / 'features.csv'
        labels_path = dataset_dir / 'labels.csv'
        metadata_path = dataset_dir / 'metadata.json'
        
        if not all(p.exists() for p in [features_path, labels_path]):
            raise ValueError(f"Required files not found in {dataset_dir}")
        
        logger.info(f"Loading dataset from CSV files: {dataset_name}")
        X = pd.read_csv(features_path)
        y = pd.read_csv(labels_path)['label']
        
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        return X, y, metadata
    
    def list_datasets(self) -> List[Dict]:
        """List all available datasets with basic info"""
        
        datasets = []
        
        for dataset_dir in self.data_dir.iterdir():
            if dataset_dir.is_dir():
                metadata_path = dataset_dir / 'metadata.json'
                
                if metadata_path.exists():
                    try:
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                        
                        datasets.append({
                            'name': dataset_dir.name,
                            'created_at': metadata.get('dataset_info', {}).get('created_at', 'Unknown'),
                            'samples': metadata.get('dataset_info', {}).get('total_samples', 'Unknown'),
                            'features': metadata.get('dataset_info', {}).get('n_features', 'Unknown'),
                            'attack_ratio': f"{metadata.get('class_distribution', {}).get('attack_ratio', 0)*100:.1f}%"
                        })
                    except Exception as e:
                        logger.warning(f"Could not read metadata for {dataset_dir.name}: {e}")
                        datasets.append({
                            'name': dataset_dir.name,
                            'created_at': 'Unknown',
                            'samples': 'Unknown',
                            'features': 'Unknown',
                            'attack_ratio': 'Unknown'
                        })
        
        return sorted(datasets, key=lambda x: x.get('created_at', ''), reverse=True)
    
    def delete_dataset(self, dataset_name: str) -> bool:
        """Delete a dataset and all its files"""
        
        dataset_dir = self.data_dir / dataset_name
        
        if not dataset_dir.exists():
            logger.warning(f"Dataset '{dataset_name}' not found")
            return False
        
        try:
            import shutil
            shutil.rmtree(dataset_dir)
            logger.info(f"Deleted dataset: {dataset_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete dataset '{dataset_name}': {e}")
            return False
    
    def export_dataset(self, dataset_name: str, output_path: str, format: str = 'csv'):
        """Export dataset to different formats"""
        
        X, y, metadata = self.load_dataset(dataset_name)
        output_path = Path(output_path)
        
        if format.lower() == 'csv':
            # Export as CSV
            combined_df = X.copy()
            combined_df['label'] = y
            combined_df.to_csv(output_path, index=False)
            
        elif format.lower() == 'parquet':
            # Export as Parquet
            combined_df = X.copy()
            combined_df['label'] = y
            combined_df.to_parquet(output_path, index=False)
            
        elif format.lower() == 'json':
            # Export as JSON
            export_data = {
                'features': X.to_dict('records'),
                'labels': y.tolist(),
                'metadata': metadata
            }
            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
                
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Exported dataset '{dataset_name}' to {output_path} ({format})")
    
    def create_data_splits(self, dataset_name: str, 
                          train_ratio: float = 0.7, 
                          val_ratio: float = 0.15, 
                          test_ratio: float = 0.15,
                          stratify: bool = True,
                          random_state: int = 42) -> Dict[str, str]:
        """Create train/val/test splits and save them"""
        
        from sklearn.model_selection import train_test_split
        
        X, y, metadata = self.load_dataset(dataset_name)
        
        # Validate ratios
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Train, validation, and test ratios must sum to 1.0")
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_ratio, 
            stratify=y if stratify else None, 
            random_state=random_state
        )
        
        # Second split: separate train and validation
        val_size_adjusted = val_ratio / (train_ratio + val_ratio)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted,
            stratify=y_temp if stratify else None,
            random_state=random_state
        )
        
        # Create split datasets
        splits = {
            'train': (X_train, y_train),
            'val': (X_val, y_val), 
            'test': (X_test, y_test)
        }
        
        # Save each split
        split_paths = {}
        for split_name, (X_split, y_split) in splits.items():
            split_dataset_name = f"{dataset_name}_{split_name}"
            
            # Create metadata for split
            split_metadata = {
                **metadata,
                'split_info': {
                    'split_type': split_name,
                    'parent_dataset': dataset_name,
                    'split_ratio': {
                        'train': train_ratio,
                        'val': val_ratio, 
                        'test': test_ratio
                    },
                    'stratified': stratify,
                    'random_state': random_state
                }
            }
            
            split_path = self.save_dataset(X_split, y_split, 
                                         split_dataset_name, split_metadata)
            split_paths[split_name] = split_path
        
        logger.info(f"Created data splits for '{dataset_name}':")
        logger.info(f"  Train: {len(X_train):,} samples ({len(X_train)/len(X)*100:.1f}%)")
        logger.info(f"  Val:   {len(X_val):,} samples ({len(X_val)/len(X)*100:.1f}%)")
        logger.info(f"  Test:  {len(X_test):,} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        return split_paths


def main():
    """Example usage of DataManager"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Manage DDoS detection datasets')
    parser.add_argument('action', choices=['list', 'export', 'delete', 'split'],
                       help='Action to perform')
    parser.add_argument('--dataset', type=str, help='Dataset name')
    parser.add_argument('--output', type=str, help='Output path for export')
    parser.add_argument('--format', type=str, default='csv', 
                       choices=['csv', 'parquet', 'json'],
                       help='Export format')
    
    args = parser.parse_args()
    
    # Initialize data manager
    data_manager = DataManager()
    
    if args.action == 'list':
        datasets = data_manager.list_datasets()
        
        if not datasets:
            print("No datasets found.")
            return
        
        print("\nAvailable datasets:")
        print("-" * 80)
        print(f"{'Name':<30} {'Created':<20} {'Samples':<10} {'Features':<10} {'Attacks':<10}")
        print("-" * 80)
        
        for dataset in datasets:
            print(f"{dataset['name']:<30} {dataset['created_at'][:19]:<20} "
                  f"{dataset['samples']:<10} {dataset['features']:<10} {dataset['attack_ratio']:<10}")
    
    elif args.action == 'export':
        if not args.dataset or not args.output:
            print("Error: --dataset and --output required for export")
            return
            
        try:
            data_manager.export_dataset(args.dataset, args.output, args.format)
            print(f"Dataset '{args.dataset}' exported to {args.output}")
        except Exception as e:
            print(f"Export failed: {e}")
    
    elif args.action == 'delete':
        if not args.dataset:
            print("Error: --dataset required for delete")
            return
            
        confirm = input(f"Delete dataset '{args.dataset}'? [y/N]: ")
        if confirm.lower() == 'y':
            if data_manager.delete_dataset(args.dataset):
                print(f"Dataset '{args.dataset}' deleted")
            else:
                print(f"Failed to delete dataset '{args.dataset}'")
    
    elif args.action == 'split':
        if not args.dataset:
            print("Error: --dataset required for split")
            return
            
        try:
            split_paths = data_manager.create_data_splits(args.dataset)
            print(f"Created data splits for '{args.dataset}':")
            for split_name, path in split_paths.items():
                print(f"  {split_name}: {path}")
        except Exception as e:
            print(f"Split creation failed: {e}")


if __name__ == "__main__":
    main()