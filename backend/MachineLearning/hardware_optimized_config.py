"""
Hardware-Optimized Configuration Generator
Automatically optimizes settings for RTX 4050 6GB + 16GB RAM + Ryzen 7 7000 series
Prevents OOM errors and maximizes performance
"""

import json
import psutil
import multiprocessing as mp
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import os
import shutil

# GPU detection
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    if GPU_AVAILABLE:
        GPU_MEMORY_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
        GPU_NAME = torch.cuda.get_device_name(0)
    else:
        GPU_MEMORY_GB = 0
        GPU_NAME = "None"
except ImportError:
    GPU_AVAILABLE = False
    GPU_MEMORY_GB = 0
    GPU_NAME = "None"

logger = logging.getLogger(__name__)

class HardwareProfiler:
    """Profile system hardware and capabilities"""
    
    def __init__(self):
        self.profile = self._profile_system()
    
    def _profile_system(self) -> Dict[str, Any]:
        """Profile system hardware"""
        profile = {
            # CPU Information
            'cpu': {
                'cores': mp.cpu_count(),
                'threads': psutil.cpu_count(logical=True),
                'frequency': psutil.cpu_freq().max if psutil.cpu_freq() else 0,
                'brand': self._get_cpu_brand()
            },
            
            # Memory Information
            'memory': {
                'total_gb': psutil.virtual_memory().total / 1e9,
                'available_gb': psutil.virtual_memory().available / 1e9,
                'usage_percent': psutil.virtual_memory().percent
            },
            
            # GPU Information
            'gpu': {
                'available': GPU_AVAILABLE,
                'name': GPU_NAME,
                'memory_gb': GPU_MEMORY_GB,
                'cuda_cores': self._estimate_cuda_cores()
            },
            
            # Storage Information
            'storage': {
                'free_gb': shutil.disk_usage('.').free / 1e9,
                'total_gb': shutil.disk_usage('.').total / 1e9
            }
        }
        
        return profile
    
    def _get_cpu_brand(self) -> str:
        """Try to detect CPU brand"""
        try:
            if hasattr(psutil, 'cpu_info'):
                return psutil.cpu_info()['brand_raw']
            # Fallback methods
            with open('/proc/cpuinfo', 'r') as f:
                for line in f:
                    if 'model name' in line:
                        return line.split(':')[1].strip()
        except:
            pass
        return "Unknown CPU"
    
    def _estimate_cuda_cores(self) -> int:
        """Estimate CUDA cores based on GPU name"""
        if not GPU_AVAILABLE:
            return 0
        
        # RTX 4050 has approximately 2560 CUDA cores
        if "4050" in GPU_NAME:
            return 2560
        elif "4060" in GPU_NAME:
            return 3072
        elif "4070" in GPU_NAME:
            return 5888
        else:
            return 2048  # Conservative estimate
    
    def print_profile(self):
        """Print system profile"""
        print("=== System Hardware Profile ===")
        print(f"CPU: {self.profile['cpu']['brand']}")
        print(f"  Cores: {self.profile['cpu']['cores']} ({self.profile['cpu']['threads']} threads)")
        print(f"  Max Frequency: {self.profile['cpu']['frequency']:.0f} MHz")
        
        print(f"Memory: {self.profile['memory']['total_gb']:.1f}GB total")
        print(f"  Available: {self.profile['memory']['available_gb']:.1f}GB")
        print(f"  Usage: {self.profile['memory']['usage_percent']:.1f}%")
        
        print(f"GPU: {self.profile['gpu']['name']}")
        print(f"  VRAM: {self.profile['gpu']['memory_gb']:.1f}GB")
        print(f"  CUDA Cores: {self.profile['gpu']['cuda_cores']}")
        print(f"  Available: {self.profile['gpu']['available']}")
        
        print(f"Storage: {self.profile['storage']['free_gb']:.1f}GB free")

class OptimalConfigGenerator:
    """Generate optimal configuration based on hardware profile"""
    
    def __init__(self, hardware_profile: Dict[str, Any]):
        self.hw = hardware_profile
        self.base_paths = self._get_base_paths()
    
    def _get_base_paths(self) -> Dict[str, str]:
        """Define base data paths - update these for your system"""
        return {
            'CIC-DDoS2019': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CIC-DDoS2019 Dataset\CIC-DDoS2019 Dataset",
            'CIC-IDS2017': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\archive(13)",
            'UNSW-NB15': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\OneDrive_2025-08-23\CSV Files\Training and Testing Sets",
            'CSV-01-12': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-01-12\01-12",
            'CSV-03-11': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-03-11(1)\03-11",
            'geoip_db_path': r"C:\Users\swapn\Downloads\GeoLite2-City_20250822\GeoLite2-City_20250822\GeoLite2-City.mmdb",
            'geolite_blocks_ipv4': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Blocks-IPv4.csv",
            'geolite_blocks_ipv6': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Blocks-IPv6.csv",
            'geolite_locations': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-en.csv",
            'geolite_asn': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-ASN-CSV_20250823\GeoLite2-ASN-CSV_20250823\GeoLite2-ASN-Blocks-IPv4.csv",
            'ip2location': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\IP2LOCATION-LITE-DB11.IPV6.BIN\IP2LOCATION-LITE-DB11.IPV6.BIN",
            'geo_cache': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\geo_cache.db"
        }
    
    def generate_optimal_config(self, 
                               training_mode: str = "production",
                               enable_all_features: bool = True) -> Dict[str, Any]:
        """
        Generate optimal configuration based on hardware
        
        Args:
            training_mode: 'development', 'production', 'research'
            enable_all_features: Whether to enable all advanced features
        """
        
        # Calculate optimal parameters based on hardware
        memory_config = self._calculate_memory_config()
        gpu_config = self._calculate_gpu_config()
        cpu_config = self._calculate_cpu_config()
        dataset_config = self._calculate_dataset_config(training_mode)
        model_config = self._calculate_model_config(training_mode)
        
        config = {
            # Training Configuration
            "training_config": {
                "dataset_config": "extended" if training_mode != "development" else "standard",
                "max_samples_per_dataset": dataset_config['max_samples'],
                "test_size": 0.2,
                "batch_size": memory_config['batch_size'],
                "random_seed": 42,
                "chunk_size": memory_config['chunk_size'],
                "memory_limit_gb": memory_config['memory_limit'],
                "enable_memory_monitoring": True
            },
            
            # Model Configuration
            "model_config": {
                "tier_a_model": model_config['primary_model'],
                "tier_b_model": model_config['secondary_model'],
                "enable_hpo": model_config['enable_hpo'],
                "hpo_trials": model_config['hpo_trials'],
                "escalation_threshold": 0.7,
                "use_gpu": gpu_config['use_gpu'],
                "gpu_memory_limit": gpu_config['memory_limit'],
                "enable_model_compression": memory_config['enable_compression']
            },
            
            # Feature Engineering
            "feature_engineering": {
                "max_features": memory_config['max_features'],
                "temporal_windows": [5, 10, 30] if training_mode == "development" else [5, 10, 30, 60, 300],
                "enable_graph_features": enable_all_features and memory_config['enable_advanced_features'],
                "enable_geo_enrichment": enable_all_features,
                "enable_anomaly_detection": enable_all_features,
                "use_gpu_acceleration": gpu_config['use_gpu'],
                "chunk_processing": True,
                
                # GeoIP Configuration
                "geoip_db_path": self.base_paths['geoip_db_path'],
                "geolite_blocks_csvs": [
                    self.base_paths['geolite_blocks_ipv4'],
                    self.base_paths['geolite_blocks_ipv6']
                ],
                "geolite_locations_csvs": [self.base_paths['geolite_locations']],
                "geolite_asn_csv": self.base_paths['geolite_asn'],
                "ip2location_path": self.base_paths['ip2location'],
                "abstractapi_key": "dd1e5f27071a4883b8d0b8c7bf4cc816",
                "ipgeolocation_key": "34708d4674f24843ad540affdd8505de",
                "redis_url": None,  # Disabled by default to avoid dependency
                "geo_cache_shelve_path": self.base_paths['geo_cache'],
                "geo_api_order": ["abstractapi", "ipgeolocation"]
            },
            
            # Data Paths
            "data_paths": {
                name: path for name, path in self.base_paths.items() 
                if name.replace('-', '').replace('_', '').isupper()
            },
            
            # Output Configuration
            "output_config": {
                "output_dir": f"results/{training_mode}_training_{self._get_timestamp()}",
                "save_models": True,
                "save_visualizations": not (training_mode == "development"),
                "save_checkpoints": True,
                "log_level": "INFO" if training_mode != "development" else "DEBUG",
                "enable_mlflow": training_mode == "production"
            },
            
            # Performance Configuration
            "performance_config": {
                "n_jobs": cpu_config['n_jobs'],
                "max_workers": cpu_config['max_workers'],
                "enable_parallel_processing": True,
                "memory_mapping": memory_config['enable_memory_mapping'],
                "cache_preprocessed": True,
                "optimize_memory": True
            },
            
            # MLflow Configuration
            "mlflow_config": {
                "experiment_name": f"ddos_detection_{training_mode}",
                "tracking_uri": "sqlite:///mlflow.db",
                "enable_tracking": training_mode == "production",
                "log_artifacts": True,
                "auto_log": True
            },
            
            # Performance Targets
            "performance_targets": {
                "tier_a_latency_ms": 15 if gpu_config['use_gpu'] else 25,
                "tier_b_latency_ms": 800 if gpu_config['use_gpu'] else 1500,
                "min_accuracy": 0.98,
                "max_false_positive_rate": 0.02,
                "throughput_samples_per_sec": 10000 if gpu_config['use_gpu'] else 5000
            },
            
            # Hardware Information (for reference)
            "_hardware_profile": self.hw,
            "_generation_timestamp": self._get_timestamp(),
            "_optimization_notes": self._generate_optimization_notes(training_mode)
        }
        
        return config
    
    def _calculate_memory_config(self) -> Dict[str, Any]:
        """Calculate optimal memory configuration"""
        total_memory = self.hw['memory']['total_gb']
        available_memory = self.hw['memory']['available_gb']
        
        # Conservative memory usage (60% of available)
        usable_memory = available_memory * 0.6
        
        # Calculate parameters based on memory
        if total_memory >= 16:  # Your 16GB system
            return {
                'memory_limit': min(8.0, usable_memory),  # Use up to 8GB
                'batch_size': 2048,
                'chunk_size': 100000,
                'max_features': 1500,
                'enable_advanced_features': True,
                'enable_compression': False,
                'enable_memory_mapping': True
            }
        elif total_memory >= 8:
            return {
                'memory_limit': min(4.0, usable_memory),
                'batch_size': 1024,
                'chunk_size': 50000,
                'max_features': 1000,
                'enable_advanced_features': True,
                'enable_compression': True,
                'enable_memory_mapping': True
            }
        else:
            return {
                'memory_limit': min(2.0, usable_memory),
                'batch_size': 512,
                'chunk_size': 25000,
                'max_features': 500,
                'enable_advanced_features': False,
                'enable_compression': True,
                'enable_memory_mapping': False
            }
    
    def _calculate_gpu_config(self) -> Dict[str, Any]:
        """Calculate optimal GPU configuration"""
        if not self.hw['gpu']['available']:
            return {
                'use_gpu': False,
                'memory_limit': 0,
                'batch_size': 1024,
                'preferred_models': ['lightgbm', 'xgboost']
            }
        
        gpu_memory = self.hw['gpu']['memory_gb']
        
        if gpu_memory >= 6:  # RTX 4050 6GB
            return {
                'use_gpu': True,
                'memory_limit': 5.0,  # Leave 1GB for system
                'batch_size': 4096,
                'preferred_models': ['xgboost', 'pytorch', 'cuml']
            }
        elif gpu_memory >= 4:
            return {
                'use_gpu': True,
                'memory_limit': 3.0,
                'batch_size': 2048,
                'preferred_models': ['xgboost', 'lightgbm']
            }
        else:
            return {
                'use_gpu': True,
                'memory_limit': gpu_memory * 0.8,
                'batch_size': 1024,
                'preferred_models': ['lightgbm']
            }
    
    def _calculate_cpu_config(self) -> Dict[str, Any]:
        """Calculate optimal CPU configuration"""
        cores = self.hw['cpu']['cores']
        threads = self.hw['cpu']['threads']
        
        # For Ryzen 7 7000 series (typically 8 cores, 16 threads)
        return {
            'n_jobs': min(cores, 8),  # Don't use all cores to keep system responsive
            'max_workers': min(threads // 2, 8),  # Conservative worker count
            'enable_hyperthreading': threads > cores,
            'preferred_backend': 'threading' if threads > 8 else 'multiprocessing'
        }
    
    def _calculate_dataset_config(self, training_mode: str) -> Dict[str, Any]:
        """Calculate optimal dataset configuration"""
        total_memory = self.hw['memory']['total_gb']
        
        if training_mode == "development":
            return {'max_samples': 25000}  # Fast development
        elif training_mode == "research":
            if total_memory >= 16:
                return {'max_samples': 200000}  # Full datasets for research
            else:
                return {'max_samples': 100000}
        else:  # production
            if total_memory >= 16:
                return {'max_samples': 150000}  # Balanced for production
            else:
                return {'max_samples': 75000}
    
    def _calculate_model_config(self, training_mode: str) -> Dict[str, Any]:
        """Calculate optimal model configuration"""
        gpu_available = self.hw['gpu']['available']
        
        if gpu_available:
            primary_model = "xgboost"  # GPU-accelerated
            secondary_model = "pytorch"
        else:
            primary_model = "lightgbm"  # Fast CPU training
            secondary_model = "xgboost"
        
        if training_mode == "development":
            return {
                'primary_model': primary_model,
                'secondary_model': secondary_model,
                'enable_hpo': False,
                'hpo_trials': 0
            }
        elif training_mode == "research":
            return {
                'primary_model': primary_model,
                'secondary_model': secondary_model,
                'enable_hpo': True,
                'hpo_trials': 200
            }
        else:  # production
            return {
                'primary_model': primary_model,
                'secondary_model': secondary_model,
                'enable_hpo': True,
                'hpo_trials': 100
            }
    
    def _get_timestamp(self) -> str:
        """Get current timestamp string"""
        from datetime import datetime
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def _generate_optimization_notes(self, training_mode: str) -> List[str]:
        """Generate optimization notes for the configuration"""
        notes = []
        
        # Hardware-specific notes
        if self.hw['gpu']['available']:
            notes.append(f"GPU acceleration enabled for {self.hw['gpu']['name']}")
            notes.append(f"GPU memory limit set to {self._calculate_gpu_config()['memory_limit']:.1f}GB")
        else:
            notes.append("GPU not available, using CPU-optimized models")
        
        # Memory notes
        memory_config = self._calculate_memory_config()
        notes.append(f"Memory limit: {memory_config['memory_limit']:.1f}GB")
        notes.append(f"Chunk size: {memory_config['chunk_size']:,} samples")
        
        # Training mode notes
        if training_mode == "development":
            notes.append("Development mode: Fast training with reduced dataset")
        elif training_mode == "research":
            notes.append("Research mode: Full datasets with extensive HPO")
        else:
            notes.append("Production mode: Balanced performance and accuracy")
        
        # Feature notes
        if memory_config['enable_advanced_features']:
            notes.append("Advanced features enabled (graph, temporal)")
        else:
            notes.append("Advanced features disabled due to memory constraints")
        
        return notes

def generate_optimized_config(training_mode: str = "production", 
                            enable_all_features: bool = True,
                            output_file: Optional[str] = None) -> Dict[str, Any]:
    """
    Generate hardware-optimized configuration
    
    Args:
        training_mode: 'development', 'production', or 'research'
        enable_all_features: Enable all advanced features
        output_file: Optional file path to save configuration
    
    Returns:
        Optimized configuration dictionary
    """
    
    # Profile hardware
    profiler = HardwareProfiler()
    profiler.print_profile()
    
    # Generate configuration
    generator = OptimalConfigGenerator(profiler.profile)
    config = generator.generate_optimal_config(training_mode, enable_all_features)
    
    # Print optimization summary
    print(f"\n=== Optimization Summary for {training_mode.upper()} mode ===")
    for note in config['_optimization_notes']:
        print(f"• {note}")
    
    print(f"\nKey Settings:")
    print(f"• Max samples per dataset: {config['training_config']['max_samples_per_dataset']:,}")
    print(f"• Batch size: {config['training_config']['batch_size']:,}")
    print(f"• Max features: {config['feature_engineering']['max_features']:,}")
    print(f"• Primary model: {config['model_config']['tier_a_model']}")
    print(f"• GPU enabled: {config['model_config']['use_gpu']}")
    print(f"• HPO trials: {config['model_config']['hpo_trials']}")
    
    # Save configuration if requested
    if output_file:
        config_path = Path(output_file)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"\n✅ Configuration saved to: {config_path}")
    
    return config

def create_training_configs():
    """Create optimized configurations for different training modes"""
    
    configs_dir = Path("configs")
    configs_dir.mkdir(exist_ok=True)
    
    modes = [
        ("development", "Fast development with minimal resources"),
        ("production", "Balanced production training"),
        ("research", "Full-scale research with all features")
    ]
    
    print("🚀 Creating hardware-optimized configurations...")
    print("=" * 60)
    
    for mode, description in modes:
        print(f"\n{mode.upper()} MODE: {description}")
        print("-" * 40)
        
        config = generate_optimized_config(
            training_mode=mode,
            enable_all_features=mode != "development",
            output_file=f"configs/optimized_{mode}_config.json"
        )
        
        print(f"✅ {mode} configuration created")
    
    print("\n" + "=" * 60)
    print("🎉 All configurations created successfully!")
    print("\nTo use a configuration:")
    print("python train_ddos.py --config configs/optimized_production_config.json")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate hardware-optimized configurations")
    parser.add_argument("--mode", choices=["development", "production", "research"], 
                       default="production", help="Training mode")
    parser.add_argument("--output", help="Output configuration file")
    parser.add_argument("--all", action="store_true", help="Generate all configuration modes")
    
    args = parser.parse_args()
    
    if args.all:
        create_training_configs()
    else:
        generate_optimized_config(
            training_mode=args.mode,
            enable_all_features=args.mode != "development",
            output_file=args.output
        )