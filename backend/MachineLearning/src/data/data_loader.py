"""
Fixed Data Loader for DDoS Detection
Handles path resolution and dataset loading issues
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from abc import ABC, abstractmethod
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm
import asyncio
import warnings
import warnings
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm
import asyncio
import gc
import psutil

# Safe PyTorch import
try:
    import torch as _torch
    torch = _torch  # Create alias for consistent usage
    TORCH_AVAILABLE = True
    try:
        GPU_AVAILABLE = torch.cuda.is_available()
        if GPU_AVAILABLE:
            torch.cuda.empty_cache()  # Clear any existing cache
    except Exception:
        GPU_AVAILABLE = False
except Exception:
    torch = None
    TORCH_AVAILABLE = False
    GPU_AVAILABLE = False

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

def setup_gpu_environment():
    """Enhanced GPU setup with better error handling"""
    if not TORCH_AVAILABLE:
        logger.warning("PyTorch not available, using CPU only")
        return None, False
        
    if not GPU_AVAILABLE:
        logger.warning("No GPU available, using CPU only")
        return torch.device("cpu"), False
    
    try:
        device = torch.device("cuda")
        gpu_props = torch.cuda.get_device_properties(0)
        total_memory = gpu_props.total_memory / 1024**3  # GB
        
        logger.info(f"GPU detected: {gpu_props.name}")
        logger.info(f"GPU memory: {total_memory:.1f} GB")
        
        # Set memory fraction based on available memory
        if total_memory < 8:  # Less than 8GB
            memory_fraction = 0.6
        elif total_memory < 16:  # 8-16GB
            memory_fraction = 0.7
        else:  # 16GB+
            memory_fraction = 0.8
            
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
        torch.cuda.empty_cache()
        
        logger.info(f"GPU memory fraction set to: {memory_fraction}")
        return device, True
        
    except Exception as e:
        logger.error(f"GPU setup failed: {e}")
        return torch.device("cpu"), False

def add_gpu_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Add GPU configuration to existing config"""
    config = config.copy()
    
    # Only enable GPU if explicitly requested and available
    if config.get('use_gpu', False) and GPU_AVAILABLE:
        config['use_gpu'] = True
        config['device'] = 'cuda'
    else:
        config['use_gpu'] = False
        config['device'] = 'cpu'
        
    return config

warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class BaseDataLoader(ABC):
    """Base class for dataset loaders with improved path handling"""
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
        # Verify path exists
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {data_path}")
    
    @abstractmethod
    def load_dataset(self) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load and preprocess dataset"""
        pass
        
    def _find_csv_files(self) -> List[Path]:
        """Find all CSV files in the data path"""
        csv_files = []
        
        # Try direct CSV files in the path
        csv_files.extend(list(self.data_path.glob("*.csv")))
        
        # If no direct CSV files, look one level deeper
        if not csv_files:
            for subdir in self.data_path.iterdir():
                if subdir.is_dir():
                    csv_files.extend(list(subdir.glob("*.csv")))
        
        logger.info(f"Found {len(csv_files)} CSV files in {self.data_path}")
        return csv_files
    
    def _standardize_labels(self, labels: pd.Series, attack_mapping: Dict[str, str]) -> pd.Series:
        """Fixed standardize attack labels - returns binary labels (0/1) with proper attack detection"""
        
        unicode_fixes = {
        '�': '-',           # Unicode replacement character
        'â€"': '-',         # En-dash encoding issue
        'â€™': "'",         # Apostrophe encoding issue  
        'Â': '',            # Extra byte from encoding issues
        }
        # for bad_char, good_char in unicode_fixes.items():
        #     labels_clean = labels_clean.str.replace(bad_char, good_char, regex=False)
        # labels_clean = labels_clean.str.strip().str.lower()
        labels_clean = labels.fillna('unknown').astype(str).str.strip().str.lower()
        
        # Create binary classification (0 = benign, 1 = attack)
        binary_labels = pd.Series(0, index=labels.index, dtype=int)  # Default to benign
        
        # Define comprehensive benign patterns
        benign_patterns = [
            'benign', 'normal', 'background', 'legitimate', 'clean',
            'regular', 'safe', 'good', 'ok', 'baseline'
        ]
        
        # Mark benign samples as 0 (more restrictive approach)
        for pattern in benign_patterns:
            benign_mask = labels_clean.str.contains(f'^{pattern}$', case=False, na=False, regex=True)
            binary_labels.loc[benign_mask] = 0
        
        # Handle specific attack types (everything else is attack)
        attack_indicators = [
            'ddos', 'dos', 'attack', 'malicious', 'exploit', 'intrusion',
            'syn', 'udp', 'tcp', 'icmp', 'flood', 'amplification',
            'brute', 'force', 'scan', 'probe', 'infiltration',
            'backdoor', 'trojan', 'worm', 'virus', 'malware',
            'drdos', 'tftp', 'ntp', 'dns', 'ldap', 'mssql', 
            'netbios', 'snmp', 'ssdp', 'portmap', 'ftp', 'ssh',
            'web', 'sql', 'xss', 'injection', 'heartbleed',
            'reconnaissance', 'analysis', 'fuzzers', 'shellcode',
            'generic', 'slowloris', 'hulk', 'goldeneye', 'bot'
        ]
        
        # Mark attack samples as 1
        for indicator in attack_indicators:
            attack_mask = labels_clean.str.contains(indicator, case=False, na=False, regex=False)
            binary_labels.loc[attack_mask] = 1
        
        # Handle numeric labels (for UNSW-NB15 specifically)
        try:
            numeric_labels = pd.to_numeric(labels, errors='coerce')
            numeric_mask = ~numeric_labels.isna()
            if numeric_mask.any():
                # 0 = benign, 1 = attack in numeric datasets
                binary_labels.loc[numeric_mask] = numeric_labels.loc[numeric_mask].astype(int)
        except:
            pass
        
        # Final verification - if label doesn't match any benign pattern, it's likely an attack
        unknown_mask = ~labels_clean.isin(['nan', 'unknown', ''])
        benign_identified = binary_labels == 0
        potential_attacks = unknown_mask & ~benign_identified
        
        # For any remaining unclassified labels, check if they look like attacks
        for idx in potential_attacks[potential_attacks].index:
            label_val = labels_clean.iloc[idx]
            if not any(pattern in label_val for pattern in benign_patterns):
                binary_labels.iloc[idx] = 1
        
        attack_count = (binary_labels == 1).sum()
        benign_count = (binary_labels == 0).sum()
        
        try:
            safe_labels = []
            for label in labels.unique()[:10]:
                safe_label = str(label).encode('ascii', 'replace').decode('ascii')
                safe_labels.append(safe_label)
            
            logger.info(f"Label standardization: {benign_count} benign (0), {attack_count} attack (1)")
            logger.info(f"Unique original labels (cleaned): {sorted(safe_labels)}")
        except Exception as e:
            logger.info(f"Label standardization: {benign_count} benign (0), {attack_count} attack (1)")
            logger.warning(f"Could not log label details due to encoding: {e}")
        
        return binary_labels
    
    def _extract_attack_types(self, labels: pd.Series) -> pd.Series:
        """Extract and standardize attack type names for later use"""
        labels_clean = labels.fillna('unknown').astype(str).str.strip().str.lower()
        
        # Create attack type mapping
        attack_types = pd.Series('benign', index=labels.index, dtype=str)
        
        # Define attack type mappings
        type_mappings = {
            'volumetric': ['ddos', 'dos hulk', 'dos goldeneye', 'udp', 'udp-lag', 'udplag'],
            'amplification': ['drdos_dns', 'drdos_ldap', 'drdos_mssql', 'drdos_netbios', 
                            'drdos_ntp', 'drdos_snmp', 'drdos_ssdp', 'drdos_udp', 
                            'ldap', 'mssql', 'netbios', 'portmap'],
            'protocol': ['syn', 'tcp', 'icmp'],
            'application': ['dos slowloris', 'dos slowhttptest', 'tftp', 'web attack', 
                        'web ddos', 'heartbleed'],
            'reconnaissance': ['portscan', 'reconnaissance', 'analysis'],
            'bruteforce': ['brute force', 'ftp-patator', 'ssh-patator'],
            'botnet': ['bot'],
            'infiltration': ['infiltration'],
            'exploit': ['exploits'],
            'backdoor': ['backdoors'],
            'fuzzing': ['fuzzers'],
            'shellcode': ['shellcode'],
            'worm': ['worms'],
            'generic': ['generic']
        }
        
        # Apply mappings
        for attack_type, patterns in type_mappings.items():
            for pattern in patterns:
                mask = labels_clean.str.contains(pattern, case=False, na=False, regex=False)
                attack_types.loc[mask] = attack_type
        
        # Keep specific attack names that don't fit categories
        specific_attacks = ['syn', 'udp', 'tcp', 'dns', 'ntp', 'ldap', 'mssql', 'tftp']
        for attack in specific_attacks:
            mask = labels_clean.str.contains(f'^{attack}$', case=False, na=False, regex=True)
            attack_types.loc[mask] = attack
        
        return attack_types

    
    def _create_timestamp_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create or standardize timestamp column"""
        df = df.copy()
        
        # Check for existing timestamp columns
        timestamp_candidates = ['timestamp', 'stime', 'ltime', 'start_time', 'flow_start', 'time']
        
        found_timestamp = None
        for col in df.columns:
            col_lower = col.lower()
            if any(candidate in col_lower for candidate in timestamp_candidates):
                found_timestamp = col
                break
        
        if found_timestamp:
            # Standardize the column name
            df = df.rename(columns={found_timestamp: 'timestamp'})
            
            # Try to convert to datetime
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            except:
                # If conversion fails, create synthetic timestamps
                df['timestamp'] = pd.date_range('2024-01-01', periods=len(df), freq='1s')
        else:
            # Create synthetic timestamps based on row order
            df['timestamp'] = pd.date_range('2024-01-01', periods=len(df), freq='1s')
            logger.info("No timestamp column found, created synthetic timestamps")
        
        return df
    
    def _stratified_sampling_by_attack_type(self, df: pd.DataFrame, max_samples: int) -> pd.DataFrame:
        """Enhanced stratified sampling preserving attack diversity"""
        if 'label' not in df.columns or len(df) <= max_samples:
            return df
        
        # Get binary labels using our fixed method
        binary_labels = self._standardize_labels(df['label'], {})
        
        # Get attack types for diversity
        attack_types = self._extract_attack_types(df['label'])
        
        # Add to dataframe for sampling
        df_with_labels = df.copy()
        df_with_labels['binary_label'] = binary_labels
        df_with_labels['attack_type'] = attack_types
        
        # Separate benign and attack samples
        benign_df = df_with_labels[df_with_labels['binary_label'] == 0]
        attack_df = df_with_labels[df_with_labels['binary_label'] == 1]
        
        benign_count = len(benign_df)
        attack_count = len(attack_df)
        
        logger.info(f"Stratified sampling: {attack_count} attacks, {benign_count} benign available")
        
        if attack_count == 0 or benign_count == 0:
            logger.warning(f"No diversity found - attacks: {attack_count}, benign: {benign_count}")
            return df.sample(n=min(max_samples, len(df)), random_state=42)
        
        # Target distribution: 65% attacks, 35% benign
        target_attacks = min(int(max_samples * 0.65), attack_count)
        target_benign = min(max_samples - target_attacks, benign_count)
        
        sampled_dfs = []
        
        # Sample attacks with diversity preservation
        if target_attacks > 0 and not attack_df.empty:
            # Get unique attack types
            unique_attack_types = attack_df['attack_type'].unique()
            attacks_per_type = max(1, target_attacks // len(unique_attack_types))
            
            attack_samples = []
            remaining_attacks = target_attacks
            
            for attack_type in unique_attack_types:
                if remaining_attacks <= 0:
                    break
                    
                type_df = attack_df[attack_df['attack_type'] == attack_type]
                n_take = min(attacks_per_type, len(type_df), remaining_attacks)
                
                if n_take > 0:
                    if len(type_df) > n_take:
                        sample = type_df.sample(n=n_take, random_state=42)
                    else:
                        sample = type_df
                    
                    attack_samples.append(sample)
                    remaining_attacks -= len(sample)
            
            # Fill remaining slots with random attacks
            if remaining_attacks > 0:
                already_sampled = pd.concat(attack_samples) if attack_samples else pd.DataFrame()
                remaining_attack_df = attack_df.drop(already_sampled.index) if not already_sampled.empty else attack_df
                
                if not remaining_attack_df.empty and remaining_attacks > 0:
                    additional = remaining_attack_df.sample(
                        n=min(remaining_attacks, len(remaining_attack_df)), 
                        random_state=42
                    )
                    attack_samples.append(additional)
            
            if attack_samples:
                sampled_attacks = pd.concat(attack_samples, ignore_index=True)
                sampled_dfs.append(sampled_attacks.drop(['binary_label', 'attack_type'], axis=1))
        
        # Sample benign
        if target_benign > 0 and not benign_df.empty:
            if len(benign_df) > target_benign:
                sampled_benign = benign_df.sample(n=target_benign, random_state=42)
            else:
                sampled_benign = benign_df
            
            sampled_dfs.append(sampled_benign.drop(['binary_label', 'attack_type'], axis=1))
        
        result = pd.concat(sampled_dfs, ignore_index=True) if sampled_dfs else df
        
        # Verify final distribution
        final_binary = self._standardize_labels(result['label'], {})
        final_attack_types = self._extract_attack_types(result['label'])
        
        final_attack_count = (final_binary == 1).sum()
        final_benign_count = (final_binary == 0).sum()
        unique_attack_types_final = final_attack_types[final_binary == 1].unique()
        
        logger.info(f"Final sampling: {final_attack_count} attacks, {final_benign_count} benign")
        logger.info(f"Attack types preserved: {list(unique_attack_types_final)}")
        
        return result
    
    def _clean_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess features"""
        # Handle infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Fill NaN values intelligently
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        # Fill numeric with median
        for col in numeric_cols:
            if df[col].isna().any():
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0.0
                df[col] = df[col].fillna(median_val)
            
        # Fill categorical with mode or 'unknown'
        for col in categorical_cols:
            if df[col].isna().any():
                mode_vals = df[col].mode()
                fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else 'unknown'
                df[col] = df[col].fillna(fill_val)
                
        df = self._create_ddos_specific_features(df)
            
        return df
    
    def _standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names across datasets"""
        df = df.copy()
        
        # Create column mapping for common variations
        column_mapping = {
        # IP addresses
        'srcip': 'source_ip',
        'src_ip': 'source_ip', 
        'sourceip': 'source_ip',
        'dstip': 'destination_ip',
        'dst_ip': 'destination_ip',
        'destinationip': 'destination_ip',
        # Add these new mappings:
        'source address': 'source_ip',
        'destination address': 'destination_ip',
        'src address': 'source_ip',
        'dst address': 'destination_ip',
        
        # Ports
        'sport': 'source_port',
        'src_port': 'source_port',
        'sourceport': 'source_port', 
        'dport': 'destination_port',
        'dst_port': 'destination_port',
        'destinationport': 'destination_port',
        # Add these:
        'source port': 'source_port',
        'destination port': 'destination_port',
        
        # Timestamps
        'stime': 'timestamp',
        'start_time': 'timestamp',
        'flow_start': 'timestamp'
        }
        
        # Apply mapping
        current_cols = [col.lower() for col in df.columns]
        new_columns = {}
        
        for old_col, new_col in column_mapping.items():
            if old_col in current_cols:
                original_col = df.columns[current_cols.index(old_col)]
                new_columns[original_col] = new_col
        
        df = df.rename(columns=new_columns)
        return df
    
    def _create_ddos_specific_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create DDoS-specific features that improve detection"""
        df = df.copy()
        
        # Get numeric columns for calculations
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        try:
            # === TRAFFIC VOLUME CHARACTERISTICS ===
            
            # Flow intensity patterns
            if 'flow_bytes/s' in df.columns:
                bytes_per_sec = df['flow_bytes/s'].astype('float32')
                
                # Volume bursts (DDoS characteristic)
                volume_median = bytes_per_sec.median()
                df['volume_burst_factor'] = (bytes_per_sec / (volume_median + 1)).astype('float32')
                df['is_volume_burst'] = (bytes_per_sec > volume_median * 5).astype('int8')
                
                # Volume concentration (attacks often target specific rates)
                volume_mode = bytes_per_sec.mode().iloc[0] if len(bytes_per_sec.mode()) > 0 else volume_median
                df['volume_concentration'] = (np.abs(bytes_per_sec - volume_mode) < volume_mode * 0.1).astype('int8')
            
            # Packet rate characteristics
            if 'flow_packets/s' in df.columns:
                packets_per_sec = df['flow_packets/s'].astype('float32')
                
                # Packet flood indicators
                packet_median = packets_per_sec.median()
                df['packet_flood_factor'] = (packets_per_sec / (packet_median + 1)).astype('float32')
                df['is_packet_flood'] = (packets_per_sec > packet_median * 10).astype('int8')
            
            # === FLOW PATTERN ANALYSIS ===
            
            # Bidirectional flow analysis
            if 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
                fwd_packets = df['total_fwd_packets'].astype('float32')
                bwd_packets = df['total_backward_packets'].astype('float32')
                
                # Communication patterns
                total_packets = fwd_packets + bwd_packets
                df['flow_dominance'] = (fwd_packets / (total_packets + 1)).astype('float32')
                df['is_unidirectional'] = (bwd_packets == 0).astype('int8')
                df['is_highly_asymmetric'] = ((fwd_packets / (bwd_packets + 1)) > 20).astype('int8')
                
                # Response efficiency (low in DDoS)
                df['response_efficiency'] = (bwd_packets / (fwd_packets + 1)).astype('float32')
            
            # === PROTOCOL-SPECIFIC INDICATORS ===
            
            # Protocol distribution
            if 'protocol' in df.columns:
                protocol = df['protocol']
                
                # Create protocol indicators
                df['is_tcp_protocol'] = (protocol == 6).astype('int8')
                df['is_udp_protocol'] = (protocol == 17).astype('int8')
                df['is_icmp_protocol'] = (protocol == 1).astype('int8')
                
                # Protocol + volume combinations
                if 'flow_bytes/s' in df.columns:
                    bytes_per_sec = df['flow_bytes/s']
                    high_volume = bytes_per_sec > bytes_per_sec.quantile(0.9)
                    
                    df['tcp_high_volume'] = ((protocol == 6) & high_volume).astype('int8')
                    df['udp_high_volume'] = ((protocol == 17) & high_volume).astype('int8')
                    df['icmp_high_volume'] = ((protocol == 1) & high_volume).astype('int8')
            
            # === TIMING PATTERNS ===
            
            # Inter-arrival time patterns
            iat_cols = [col for col in df.columns if 'iat' in col.lower()]
            if iat_cols:
                # Use the first available IAT column
                iat_col = iat_cols[0]
                if iat_col in df.columns:
                    iat_values = df[iat_col].astype('float32')
                    
                    # Regular timing (DDoS tools create regular patterns)
                    iat_std = iat_values.std()
                    iat_mean = iat_values.mean()
                    df['timing_regularity'] = ((iat_std / (iat_mean + 1)) < 0.3).astype('int8')
                    
                    # Very short intervals (flood attacks)
                    df['rapid_fire'] = (iat_values < iat_values.quantile(0.1)).astype('int8')
            
            # === SIZE CONSISTENCY PATTERNS ===
            
            # Packet size patterns (DDoS tools often use fixed packet sizes)
            size_cols = [col for col in df.columns if 'packet_length' in col.lower() and 'mean' in col.lower()]
            if size_cols:
                size_col = size_cols[0]
                packet_sizes = df[size_col].astype('float32')
                
                # Size uniformity detection
                size_std = packet_sizes.std()
                size_mean = packet_sizes.mean()
                df['packet_size_regularity'] = ((size_std / (size_mean + 1)) < 0.2).astype('int8')
                
                # Common attack packet sizes
                df['is_small_packet'] = (packet_sizes < 100).astype('int8')
                df['is_standard_packet'] = ((packet_sizes >= 1400) & (packet_sizes <= 1500)).astype('int8')
            
            # === PORT ANALYSIS ===
            
            # Destination port patterns
            if 'destination_port' in df.columns:
                dst_port = df['destination_port']
                
                # Common attack targets
                df['targets_web'] = ((dst_port == 80) | (dst_port == 443)).astype('int8')
                df['targets_dns'] = (dst_port == 53).astype('int8')
                df['targets_common_service'] = (dst_port.isin([21, 22, 23, 25, 53, 80, 110, 143, 443, 993, 995])).astype('int8')
                
                # High ports (often used in amplification)
                df['uses_high_port'] = (dst_port > 1024).astype('int8')
            
            # Source port patterns  
            if 'source_port' in df.columns:
                src_port = df['source_port']
                
                # Ephemeral ports (normal client behavior)
                df['ephemeral_source'] = (src_port > 32768).astype('int8')
                df['low_source_port'] = (src_port < 1024).astype('int8')
            
            # === AMPLIFICATION INDICATORS ===
            
            # Request/Response size ratios (for amplification attacks)
            if ('total_length_of_fwd_packets' in df.columns and 
                'total_length_of_bwd_packets' in df.columns):
                
                fwd_bytes = df['total_length_of_fwd_packets'].astype('float32')
                bwd_bytes = df['total_length_of_bwd_packets'].astype('float32')
                
                # Amplification ratio
                amplification = bwd_bytes / (fwd_bytes + 1)
                df['amplification_ratio'] = np.clip(amplification, 0, 1000).astype('float32')
                
                # Amplification attack indicators
                df['possible_amplification'] = (amplification > 2).astype('int8')
                df['strong_amplification'] = (amplification > 10).astype('int8')
                df['extreme_amplification'] = (amplification > 50).astype('int8')
                
            logger.info(f"Created {len([col for col in df.columns if col not in numeric_cols])} new DDoS-specific features")
            
        except Exception as e:
            logger.warning(f"Failed to create DDoS features: {e}")
        
        return df
    
    def _load_csv_chunked(self, csv_file: Path, chunk_size: int = 1000, max_samples: Optional[int] = None) -> pd.DataFrame:
        """Memory-optimized CSV loading with attack/benign balance"""
        chunks = []
        total_loaded = 0
        attack_samples = 0
        benign_samples = 0
        
        try:
            file_size_mb = csv_file.stat().st_size / (1024 * 1024)
            
            # Skip extremely large files
            if file_size_mb > 9000:  # 1GB limit
                logger.warning(f"Skipping {csv_file.name} - too large ({file_size_mb:.1f} MB)")
                return pd.DataFrame()
            
            # Adaptive chunk size
            if file_size_mb > 100:
                chunk_size = 200
            elif file_size_mb > 500:
                chunk_size = 100
            
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    # Test read first
                    test_df = pd.read_csv(csv_file, encoding=encoding, nrows=5, low_memory=False)
                    
                    chunk_iter = pd.read_csv(
                        csv_file, 
                        chunksize=chunk_size, 
                        encoding=encoding,
                        low_memory=True,
                        na_filter=True
                    )
                    
                    # target_attacks = (max_samples or 5000) * 0.6  # 60% attacks
                    # target_benign = (max_samples or 5000) * 0.4   # 40% benign
                    # More balanced initial targets for chunked loading
                    target_attacks = min((max_samples or 5000) * 0.6, max_samples or 3000)  # Cap attack samples
                    target_benign = min((max_samples or 5000) * 0.4, max_samples or 2000)   # Cap benign samples
                    
                    for chunk in chunk_iter:
                        if max_samples and total_loaded >= max_samples:
                            break
                        
                        # Clean column names
                        chunk.columns = chunk.columns.str.strip().str.replace(' ', '_').str.lower()
                        
                        # Handle labels
                        label_col = None
                        for col in chunk.columns:
                            if any(keyword in col.lower() for keyword in ['label', 'class', 'attack']):
                                label_col = col
                                break
                        
                        if not label_col:
                            # Use filename as label
                            chunk['label'] = csv_file.stem
                            label_col = 'label'
                        
                        # Classify as attack or benign
                        benign_patterns = ['benign', 'normal', 'background']
                        is_benign = chunk[label_col].astype(str).str.lower().str.contains(
                            '|'.join(benign_patterns), na=False
                        )
                        
                        # Separate attack and benign samples in this chunk
                        chunk_attacks = chunk[~is_benign]
                        chunk_benign = chunk[is_benign]
                        
                        # Balance sampling within chunk
                        selected_samples = []
                        
                        # Add attacks if we need more
                        if attack_samples < target_attacks and len(chunk_attacks) > 0:
                            n_take = min(len(chunk_attacks), int(target_attacks - attack_samples))
                            selected_samples.append(chunk_attacks.sample(n=n_take, random_state=42) 
                                                if n_take < len(chunk_attacks) else chunk_attacks)
                            attack_samples += n_take
                        
                        # Add benign if we need more  
                        if benign_samples < target_benign and len(chunk_benign) > 0:
                            n_take = min(len(chunk_benign), int(target_benign - benign_samples))
                            selected_samples.append(chunk_benign.sample(n=n_take, random_state=42) 
                                                if n_take < len(chunk_benign) else chunk_benign)
                            benign_samples += n_take
                        
                        if selected_samples:
                            chunk_balanced = pd.concat(selected_samples, ignore_index=True)
                            
                            # Convert to numeric features
                            numeric_chunk = pd.DataFrame()
                            for col in chunk_balanced.columns:
                                if col == 'label':
                                    numeric_chunk[col] = chunk_balanced[col]
                                elif col not in ['unnamed:_0', 'flow_id', 'timestamp', 'source_ip', 'destination_ip']:
                                    try:
                                        numeric_col = pd.to_numeric(chunk_balanced[col], errors='coerce')
                                        if not numeric_col.isna().all():
                                            numeric_chunk[col] = numeric_col.fillna(0).astype('float32')
                                    except:
                                        continue
                            
                            if len(numeric_chunk.columns) > 1:  # Must have features beyond label
                                chunks.append(numeric_chunk)
                                total_loaded += len(numeric_chunk)
                        
                        # Early termination if targets met
                        if (attack_samples >= target_attacks and benign_samples >= target_benign):
                            break
                    
                    break  # Success with this encoding
                    
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
            
            if chunks:
                result = pd.concat(chunks, ignore_index=True)
                logger.info(f"Loaded {csv_file.name}: {len(result)} samples "
                        f"(~{attack_samples} attacks, ~{benign_samples} benign)")
                return result
            else:
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Failed to load {csv_file}: {e}")
            return pd.DataFrame()
    
class CICDDoS2019Loader(BaseDataLoader):
    """Fixed loader for CIC-DDoS2019 dataset"""
    
    def __init__(self, data_path: str):
        super().__init__(data_path)
        self.attack_mapping = {
            'DrDoS_DNS': 'amplification',
            'DrDoS_LDAP': 'amplification', 
            'DrDoS_MSSQL': 'amplification',
            'DrDoS_NetBIOS': 'amplification',
            'DrDoS_NTP': 'amplification',
            'DrDoS_SNMP': 'amplification',
            'DrDoS_SSDP': 'amplification',
            'DrDoS_UDP': 'volumetric',
            'Syn': 'protocol',
            'TFTP': 'application',
            'UDP-lag': 'volumetric',
            'UDPLag': 'volumetric',
            'BENIGN': 'benign',
            'Benign': 'benign',
            'benign': 'benign'
        }
        
    def load_dataset(self) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load CIC-DDoS2019 dataset with improved error handling"""
        logger.info(f"Loading CIC-DDoS2019 dataset from {self.data_path}...")
        
        csv_files = self._find_csv_files()
        
        if not csv_files:
            raise ValueError(f"No CSV files found in CIC-DDoS2019 directory: {self.data_path}")
        
        all_data = []
        files_processed = 0
        effective_max = 55000  # Limit total samples to manage memory
        
        for csv_file in tqdm(csv_files, desc="Loading CIC-DDoS2019 files"):
            try:
                # Try different encodings
                encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
                df = None
                
                for encoding in encodings:
                    try:
                        df = pd.read_csv(csv_file, encoding=encoding, low_memory=False)
                        break
                    except UnicodeDecodeError:
                        continue
                
                if df is None:
                    logger.warning(f"Could not read {csv_file} with any encoding")
                    continue
                
                # Clean column names
                df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
                
                # Find label column
                label_col = self._find_label_column(df)
                if label_col is None:
                    logger.warning(f"No label column found in {csv_file.name}")
                    continue
                
                df = df.rename(columns={label_col: 'label'})
                all_data.append(df)
                files_processed += 1
                
                logger.info(f"Loaded {csv_file.name}: {len(df):,} samples")
                
            except Exception as e:
                logger.warning(f"Failed to load {csv_file.name}: {e}")
                continue
        
        if not all_data:
            raise ValueError("No valid CSV files could be loaded from CIC-DDoS2019 dataset")
            
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        if len(combined_df) > effective_max:
            combined_df = self._stratified_sampling_by_attack_type(combined_df, effective_max)
        logger.info(f"Combined dataset: {len(combined_df):,} total samples from {files_processed} files")
        
        # Process features and labels
        return self._process_combined_data(combined_df, 'CIC-DDoS2019', files_processed)
        
    def _find_label_column(self, df: pd.DataFrame) -> Optional[str]:
        """Enhanced label column detection"""
        df_columns_lower = [col.lower().strip() for col in df.columns]
        
        # Priority order for label detection
        label_patterns = [
            'label',           # Direct match
            'class',          # Class column
            'attack_cat',     # Attack category
            'attack',         # Generic attack
            'category',       # Category
            'target'          # Target
        ]
        
        for pattern in label_patterns:
            for i, col_lower in enumerate(df_columns_lower):
                if pattern == col_lower or pattern in col_lower:
                    return df.columns[i]
        
        # Check if filename contains attack type (for CSV datasets)
        return None
    
    def _process_combined_data(self, combined_df: pd.DataFrame, dataset_name: str, files_processed: int) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Enhanced processing with proper binary label conversion and attack type preservation"""
        # Create timestamp and standardize columns
        combined_df = self._create_timestamp_column(combined_df)
        combined_df = self._standardize_column_names(combined_df)
        
        # Extract attack types before processing
        attack_types = self._extract_attack_types(combined_df['label'])
        
        # Separate features and labels
        feature_cols = [col for col in combined_df.columns if col != 'label']
        X = combined_df[feature_cols]
        y_raw = combined_df['label']
        
        # Get proper binary labels
        y_binary = self._standardize_labels(y_raw, self.attack_mapping)
        
        # Clean features
        X_clean = self._clean_features(X)
        
        # Add attack type information to features for later use
        X_clean['attack_type'] = attack_types
        
        # Verify we have both classes
        attack_count = (y_binary == 1).sum()
        benign_count = (y_binary == 0).sum()
        
        if attack_count == 0:
            logger.error(f"Dataset {dataset_name} has NO ATTACKS detected!")
            logger.error(f"Sample labels: {y_raw.value_counts().head()}")
            raise ValueError(f"No attack samples found in {dataset_name}")
        
        if benign_count == 0:
            logger.warning(f"Dataset {dataset_name} has no benign samples")
        
        # Get unique attack types
        unique_attacks = attack_types[y_binary == 1].unique().tolist()
        unique_benign = attack_types[y_binary == 0].unique().tolist()
        
        # Get dataset info
        info = {
            'dataset_name': dataset_name,
            'total_samples': len(X_clean),
            'num_features': len(feature_cols),
            'attack_ratio': y_binary.mean(),
            'attack_samples': int(attack_count),
            'benign_samples': int(benign_count),
            'unique_attacks': unique_attacks,
            'unique_benign': unique_benign,
            'all_original_labels': sorted(y_raw.unique().tolist()),
            'files_processed': files_processed,
            'feature_names': feature_cols
        }
        
        logger.info(f"Dataset {dataset_name} processed:")
        logger.info(f"  Total: {info['total_samples']:,} samples")
        logger.info(f"  Features: {info['num_features']} features")
        logger.info(f"  Attacks: {info['attack_samples']} ({info['attack_ratio']:.1%})")
        logger.info(f"  Benign: {info['benign_samples']}")
        logger.info(f"  Attack types: {unique_attacks}")
        
        # Log a sample row for debugging
        if len(X_clean) > 0:
            sample_idx = 0
            sample_row = X_clean.iloc[sample_idx]
            sample_label = y_binary.iloc[sample_idx]
            sample_type = attack_types.iloc[sample_idx]
            sample_orig = y_raw.iloc[sample_idx]
            
            logger.info(f"Sample row from {dataset_name}:")
            logger.info(f"  Original label: {sample_orig}")
            logger.info(f"  Binary label: {sample_label} ({'Attack' if sample_label == 1 else 'Benign'})")
            logger.info(f"  Attack type: {sample_type}")
            logger.info(f"  Key features: {dict(sample_row.iloc[:5])}")
        
        return X_clean, y_binary, info

class CICIDS2017Loader(CICDDoS2019Loader):
    """Loader for CIC-IDS2017 dataset - inherits most functionality"""
    
    def __init__(self, data_path: str):
        super().__init__(data_path)
        self.attack_mapping = {
            'DoS Hulk': 'volumetric',
            'DoS Slowhttptest': 'application',
            'DoS slowloris': 'application', 
            'DoS GoldenEye': 'application',
            'DDoS': 'volumetric',
            'PortScan': 'reconnaissance',
            'Bot': 'botnet',
            'Infiltration': 'infiltration',
            'Web Attack': 'application',
            'Brute Force': 'bruteforce',
            'BENIGN': 'benign',
            'Benign': 'benign',
            'benign': 'benign'
        }
    
    def load_dataset(self) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load CIC-IDS2017 dataset"""
        logger.info(f"Loading CIC-IDS2017 dataset from {self.data_path}...")
        
        csv_files = self._find_csv_files()
        
        if not csv_files:
            raise ValueError(f"No CSV files found in CIC-IDS2017 directory: {self.data_path}")
        
        all_data = []
        files_processed = 0
        
        for csv_file in tqdm(csv_files, desc="Loading CIC-IDS2017 files"):
            try:
                # Try different encodings
                encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
                df = None
                
                for encoding in encodings:
                    try:
                        df = pd.read_csv(csv_file, encoding=encoding, low_memory=False)
                        break
                    except UnicodeDecodeError:
                        continue
                
                if df is None:
                    logger.warning(f"Could not read {csv_file} with any encoding")
                    continue
                
                # Clean column names
                df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
                
                # Find label column
                label_col = self._find_label_column(df)
                if label_col is None:
                    logger.warning(f"No label column found in {csv_file.name}")
                    continue
                
                df = df.rename(columns={label_col: 'label'})
                all_data.append(df)
                files_processed += 1
                
                logger.info(f"Loaded {csv_file.name}: {len(df):,} samples")
                
            except Exception as e:
                logger.warning(f"Failed to load {csv_file.name}: {e}")
                continue
        
        if not all_data:
            raise ValueError("No valid CSV files could be loaded from CIC-IDS2017 dataset")
            
        # Combine all data — sample per-file to manage memory, then concat
        max_per_file = 55000
        sampled_data = []
        for df in all_data:
            if len(df) > max_per_file:
                sampled_data.append(df.sample(n=max_per_file, random_state=42))
            else:
                sampled_data.append(df)
        
        combined_df = pd.concat(sampled_data, ignore_index=True)
        
        # If overall combined is still too large, apply stratified sampling
        overall_max = max_per_file  # keep overall cap; adjust if you want larger
        if len(combined_df) > overall_max:
            combined_df = self._stratified_sampling_by_attack_type(combined_df, overall_max)
        
        logger.info(f"Combined dataset: {len(combined_df):,} total samples from {files_processed} files")
        
        # Process features and labels using your existing helper
        return self._process_combined_data(combined_df, 'CICIDS2017', files_processed)
    

class UNSWNB15Loader(BaseDataLoader):
    """Fixed loader for UNSW-NB15 dataset"""
    
    def __init__(self, data_path: str):
        super().__init__(data_path)
        self.attack_mapping = {
            'normal': 'benign',
            'Normal': 'benign',
            'DoS': 'volumetric',
            'Analysis': 'reconnaissance',
            'Backdoors': 'backdoor',
            'Exploits': 'exploit',
            'Fuzzers': 'fuzzing',
            'Generic': 'generic',
            'Reconnaissance': 'reconnaissance',
            'Shellcode': 'shellcode',
            'Worms': 'worm'
        }
    
    def load_dataset(self) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load UNSW-NB15 dataset"""
        logger.info(f"Loading UNSW-NB15 dataset from {self.data_path}...")
        
        # Look for training and testing files
        possible_files = [
            "UNSW_NB15_training-set.csv",
            "UNSW_NB15_testing-set.csv"
        ]
        
        dfs = []
        found_files = []
        effective_max = 55000  # Limit total samples to manage memory
        
        # Search in the specified path and subdirectories
        search_paths = [self.data_path]
        for subdir in self.data_path.iterdir():
            if subdir.is_dir():
                search_paths.append(subdir)
        
        for search_path in search_paths:
            for filename in possible_files:
                file_path = search_path / filename
                if file_path.exists():
                    try:
                        df = pd.read_csv(file_path, low_memory=False)
                        dfs.append(df)
                        found_files.append(str(file_path))
                        logger.info(f"Loaded {filename}: {len(df):,} samples")
                    except Exception as e:
                        logger.warning(f"Failed to load {filename}: {e}")
        
        if not dfs:
            raise ValueError("UNSW-NB15 training/testing files not found in any subdirectory")
        
        combined_df = pd.concat(dfs, ignore_index=True)
        if len(combined_df) > effective_max:
            combined_df = self._stratified_sampling_by_attack_type(combined_df, effective_max)
        logger.info(f"Combined UNSW-NB15: {len(combined_df):,} samples from {len(found_files)} files")
        
        # Process columns
        combined_df.columns = combined_df.columns.str.strip().str.lower()
        
        # Handle label columns (both 'label' and 'attack_cat')
        y = None
        if 'attack_cat' in combined_df.columns:
            y = combined_df['attack_cat']
        elif 'label' in combined_df.columns:
            # Binary label to categorical mapping
            y = combined_df['label'].map({0: 'normal', 1: 'attack'})
        else:
            raise ValueError("No suitable label column found in UNSW-NB15 data")
        
        
        y_mapped = self._standardize_labels(y, self.attack_mapping)  # assume returns strings like 'benign' or attack type
        
        # Create a robust binary label series (0 = benign, 1 = attack)
        def _to_binary_label(val):
            s = str(val).strip().lower()
            return 0 if s in ('benign', 'normal', 'background') or s == '0' else 1
        y_binary = y_mapped.apply(_to_binary_label).astype(int)
        # Features (exclude label columns and ID)
        exclude_cols = ['label', 'attack_cat', 'id']
        feature_cols = [col for col in combined_df.columns if col not in exclude_cols]
        X = combined_df[feature_cols]
        
        y_binary = self._standardize_labels(y, self.attack_mapping)
        X_clean = self._clean_features(X)
        
        info = {
            'dataset_name': 'UNSW-NB15',
            'total_samples': len(X_clean),
            'num_features': len(feature_cols),
            'attack_ratio': y_binary.mean(),
            'unique_attacks': sorted(pd.Series(y_mapped).dropna().unique().tolist()),
            'feature_names': feature_cols,
            'files_loaded': found_files
        }
        
        return X_clean, y_binary, info
    
class CSVDatasetLoader(CICDDoS2019Loader):
    """Generic loader for CSV-01-12 and CSV-03-11 style datasets"""
    
    def __init__(self, data_path: str, dataset_name: str = "CSV_Dataset"):
        super().__init__(data_path)
        self.dataset_name = dataset_name
        self.attack_mapping = {
            'DrDoS_DNS': 'amplification', 'DrDoS_LDAP': 'amplification',
            'DrDoS_MSSQL': 'amplification', 'DrDoS_NetBIOS': 'amplification',
            'DrDoS_NTP': 'amplification', 'DrDoS_SNMP': 'amplification',
            'DrDoS_SSDP': 'amplification', 'DrDoS_UDP': 'volumetric',
            'Syn': 'protocol', 'TFTP': 'application',
            'UDPLag': 'volumetric', 'UDP-lag': 'volumetric',
            'Portmap': 'reconnaissance', 'LDAP': 'amplification',
            'MSSQL': 'amplification', 'NetBIOS': 'amplification',
            'UDP': 'volumetric', 'BENIGN': 'benign',
            'Benign': 'benign', 'benign': 'benign'
        }
        
    
    def load_dataset(self, max_samples_per_dataset: Optional[int] = None) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load CSV dataset with enhanced diversity and balance"""
        logger.info(f"Loading {self.dataset_name} dataset with balanced sampling...")
        
        csv_files = self._find_csv_files()
        if not csv_files:
            raise ValueError(f"No CSV files found in {self.dataset_name} directory: {self.data_path}")
        
        all_data = []
        files_processed = 0
        skipped_files = []
        
        # Target balanced distribution
        # max_per_dataset = max_samples_per_dataset or 55000
        # target_attacks = int(max_per_dataset * 0.65)  # 65% attacks
        # target_benign = max_per_dataset - target_attacks
        
        # current_attacks = 0
        # current_benign = 0
        # Target balanced distribution with per-file allocation
        csv_files_sorted = sorted(csv_files, key=lambda f: f.stat().st_size)
        max_per_dataset = max_samples_per_dataset or 55000
        total_files = len(csv_files_sorted)

        # Distribute target samples across files more evenly
        target_attacks_per_file = max(1000, int((max_per_dataset * 0.65) // total_files))
        target_benign_per_file = max(500, int((max_per_dataset * 0.35) // total_files))

        # Global tracking
        current_attacks = 0
        current_benign = 0
        target_attacks_total = int(max_per_dataset * 0.65)
        target_benign_total = max_per_dataset - target_attacks_total
        
        # Sort files by size (process smaller files first for faster sampling)
        
        
        for csv_file in tqdm(csv_files_sorted, desc=f"Loading {self.dataset_name}"):
            try:
                # Skip if we have enough samples
                if current_attacks >= target_attacks_total and current_benign >= target_benign_total:
                    break
                
                file_size_mb = csv_file.stat().st_size / (1024 * 1024)
                
                # Skip extremely large problematic files
                if file_size_mb > 9000:  # 2.5GB limit
                    logger.warning(f"Skipping {csv_file.name} - too large ({file_size_mb:.1f} MB)")
                    skipped_files.append(csv_file.name)
                    continue
                
                # Adaptive loading based on what we need
                remaining_attacks_global = max(0, target_attacks_total - current_attacks)
                remaining_benign_global = max(0, target_benign_total - current_benign)
                remaining_files = len(csv_files_sorted) - files_processed
                
                # if max_from_file == 0:
                #     break
                if remaining_attacks_global == 0 and remaining_benign_global == 0:
                    break

                # Allocate fairly among remaining files
                if remaining_files > 0:
                    attacks_for_this_file = min(
                        target_attacks_per_file,
                        remaining_attacks_global // max(1, remaining_files),
                        remaining_attacks_global
                    )
                    benign_for_this_file = min(
                        target_benign_per_file, 
                        remaining_benign_global // max(1, remaining_files),
                        remaining_benign_global
                    )
                else:
                    attacks_for_this_file = remaining_attacks_global
                    benign_for_this_file = remaining_benign_global

                max_from_file = attacks_for_this_file + benign_for_this_file

                if max_from_file == 0:
                    continue  # Try next file instead of breaking
                
                df = None
                
                # Try feature engineering for complex files
                if file_size_mb > 50:
                    df = self._load_csv_with_balanced_sampling(csv_file, max_from_file, attacks_for_this_file, benign_for_this_file)
                
                # Fallback to chunked loading
                if df is None or df.empty:
                    df = self._load_csv_chunked(csv_file, chunk_size=500, max_samples=max_from_file)
                
                if df.empty:
                    skipped_files.append(csv_file.name)
                    continue
                
                # Process labels
                df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
                
                label_col = self._find_label_column(df)
                if label_col is None:
                    df['label'] = csv_file.stem
                else:
                    df = df.rename(columns={label_col: 'label'})
                
                # Count attacks vs benign in this file
                benign_patterns = ['benign', 'normal', 'background']
                is_benign = df['label'].astype(str).str.lower().str.contains(
                    '|'.join(benign_patterns), na=False
                )
                
                file_attacks = (~is_benign).sum()
                file_benign = is_benign.sum()
                
                current_attacks += file_attacks
                current_benign += file_benign
                
                all_data.append(df)
                files_processed += 1
                
                logger.info(f"Loaded {csv_file.name}: {len(df)} samples "
                           f"({file_attacks} attacks, {file_benign} benign)")
                contribution_rate = (file_attacks + file_benign) / max_from_file if max_from_file > 0 else 0
                logger.info(f"  File contribution: {contribution_rate:.1%} of requested ({max_from_file} requested)")
                logger.info(f"  Global progress: {current_attacks}/{target_attacks_total} attacks, {current_benign}/{target_benign_total} benign")
                # Memory management
                if files_processed % 3 == 0:
                    import gc
                    gc.collect()
                
            except Exception as e:
                logger.warning(f"Failed to load {csv_file.name}: {e}")
                skipped_files.append(csv_file.name)
                continue
        
        if (current_attacks < target_attacks_total * 0.8 or current_benign < target_benign_total * 0.8) and all_data:
            logger.info(f"Insufficient samples collected ({current_attacks} attacks, {current_benign} benign), attempting recovery...")
            
            # Try to get more from files that were successful but underutilized
            additional_attacks_needed = max(0, target_attacks_total - current_attacks)
            additional_benign_needed = max(0, target_benign_total - current_benign)
            
            for csv_file in csv_files_sorted[:3]:  # Try top 3 files again
                if additional_attacks_needed == 0 and additional_benign_needed == 0:
                    break
                    
                try:
                    recovery_df = self._load_csv_with_balanced_sampling(
                        csv_file, 
                        additional_attacks_needed + additional_benign_needed,
                        additional_attacks_needed,
                        additional_benign_needed
                    )
                    
                    if not recovery_df.empty:
                        # Process and add to existing data
                        recovery_df.columns = recovery_df.columns.str.strip().str.replace(' ', '_').str.lower()
                        label_col = self._find_label_column(recovery_df)
                        if label_col:
                            recovery_df = recovery_df.rename(columns={label_col: 'label'})
                        else:
                            recovery_df['label'] = csv_file.stem
                        
                        # Check what we got
                        benign_patterns = ['benign', 'normal', 'background']
                        is_benign = recovery_df['label'].astype(str).str.lower().str.contains(
                            '|'.join(benign_patterns), na=False
                        )
                        
                        recovery_attacks = (~is_benign).sum()
                        recovery_benign = is_benign.sum()
                        
                        if recovery_attacks > 0 or recovery_benign > 0:
                            all_data.append(recovery_df)
                            current_attacks += recovery_attacks
                            current_benign += recovery_benign
                            additional_attacks_needed = max(0, additional_attacks_needed - recovery_attacks)
                            additional_benign_needed = max(0, additional_benign_needed - recovery_benign)
                            
                            logger.info(f"Recovery from {csv_file.name}: +{recovery_attacks} attacks, +{recovery_benign} benign")
                            
                except Exception as e:
                    logger.warning(f"Recovery failed for {csv_file.name}: {e}")
                    continue

        if not all_data:
            raise ValueError(f"No valid CSV files loaded. Skipped: {skipped_files}")
        
        
        # Combine and final balance
        logger.info(f"Combining {len(all_data)} datasets...")
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # Apply final stratified sampling if needed
        if len(combined_df) > max_per_dataset:
            combined_df = self._stratified_sampling_by_attack_type(combined_df, max_per_dataset)
        
        logger.info(f"Combined dataset: {len(combined_df):,} samples from {files_processed} files")
        if skipped_files:
            logger.warning(f"Skipped {len(skipped_files)} files: {skipped_files}")
        
        return self._process_combined_data(combined_df, self.dataset_name, files_processed)
    
    
    def _load_csv_with_balanced_sampling(self, csv_file: Path, max_samples: int, 
                                    target_attacks: int, target_benign: int) -> pd.DataFrame:
        """Fixed CSV loading with proper attack/benign detection"""
        try:
            chunks = []
            attacks_collected = 0
            benign_collected = 0
            
            # Read file with appropriate encoding
            encodings = ['utf-8', 'latin-1', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    for chunk in pd.read_csv(csv_file, chunksize=1000, encoding=encoding, low_memory=True):
                        if attacks_collected >= target_attacks and benign_collected >= target_benign:
                            break
                        
                        chunk.columns = chunk.columns.str.strip().str.replace(' ', '_').str.lower()
                        
                        # Determine label column or use filename
                        label_col = self._find_label_column(chunk)
                        if label_col:
                            labels = chunk[label_col]
                        else:
                            # Use filename as label - check if it's a known attack type
                            filename_label = csv_file.stem.lower()
                            if any(attack in filename_label for attack in ['ddos', 'dos', 'attack', 'syn', 'udp', 'tftp', 'ntp', 'dns', 'ldap', 'mssql', 'netbios', 'snmp', 'ssdp', 'portmap']):
                                labels = pd.Series([csv_file.stem] * len(chunk))
                            else:
                                labels = pd.Series(['BENIGN'] * len(chunk))
                        
                        # Classify attack vs benign with improved logic
                        labels_clean = labels.fillna('unknown').astype(str).str.strip().str.lower()
                        
                        # More comprehensive benign detection
                        is_benign = pd.Series(False, index=labels.index)
                        benign_patterns = ['benign', 'normal', 'background']
                        
                        for pattern in benign_patterns:
                            is_benign |= labels_clean.str.contains(pattern, case=False, na=False, regex=False)
                        
                        # If no benign found and filename suggests benign, mark all as benign
                        if not is_benign.any() and 'benign' in csv_file.stem.lower():
                            is_benign = pd.Series(True, index=labels.index)
                        
                        is_attack = ~is_benign
                        
                        # Sample what we need from this chunk
                        chunk_samples = []
                        
                        # Sample attacks
                        if attacks_collected < target_attacks and is_attack.any():
                            chunk_attacks = chunk[is_attack]
                            n_take = min(len(chunk_attacks), target_attacks - attacks_collected)
                            if n_take > 0:
                                selected = chunk_attacks.sample(n=n_take, random_state=42) if n_take < len(chunk_attacks) else chunk_attacks
                                chunk_samples.append(selected)
                                attacks_collected += len(selected)
                        
                        # Sample benign
                        if benign_collected < target_benign and is_benign.any():
                            chunk_benign = chunk[is_benign]
                            n_take = min(len(chunk_benign), target_benign - benign_collected)
                            if n_take > 0:
                                selected = chunk_benign.sample(n=n_take, random_state=42) if n_take < len(chunk_benign) else chunk_benign
                                chunk_samples.append(selected)
                                benign_collected += len(selected)
                        
                        if chunk_samples:
                            chunk_balanced = pd.concat(chunk_samples, ignore_index=True)
                            processed_chunk = self._process_chunk_features(chunk_balanced)
                            if not processed_chunk.empty:
                                chunks.append(processed_chunk)
                    
                    break  # Success with this encoding
                    
                except (UnicodeDecodeError, pd.errors.ParserError):
                    continue
            
            if chunks:
                result = pd.concat(chunks, ignore_index=True)
                logger.info(f"Balanced loading from {csv_file.name}: {len(result)} samples "
                        f"({attacks_collected} attacks, {benign_collected} benign)")
                return result
                
        except Exception as e:
            logger.error(f"Balanced sampling failed for {csv_file}: {e}")
        
        return pd.DataFrame()
    
    def _process_chunk_features(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Convert chunk to numeric features"""
        processed = pd.DataFrame()
        
        for col in chunk.columns:
            if col == 'label':
                processed[col] = chunk[col]
            elif col not in ['unnamed:_0', 'flow_id', 'timestamp', 'source_ip', 'destination_ip', 'simillarhttp', 'inbound']:
                try:
                    numeric_col = pd.to_numeric(chunk[col], errors='coerce')
                    if not numeric_col.isna().all():
                        processed[col] = numeric_col.fillna(0).astype('float32')
                except:
                    continue
        
        return processed if len(processed.columns) > 1 else pd.DataFrame()

class MultiDatasetLoader:
    """Load and combine multiple datasets with improved error handling"""
    
    def __init__(self, config: Dict[str, str]):
        """
        config: Dict mapping dataset names to paths
        e.g., {'CIC-DDoS2019': '/path/to/cic-ddos', 'CIC-IDS2017': '/path/to/cic-ids'}
        """
        self.config = config
        self.loaders = {}
        self._initialize_loaders()
    
    def _initialize_loaders(self):
        """Initialize appropriate loaders for each dataset"""
        for dataset_name, path in self.config.items():
            try:
                # Check if path exists before creating loader
                if not Path(path).exists():
                    logger.warning(f"Path does not exist for {dataset_name}: {path}")
                    continue
                
                if 'ddos-2019' in dataset_name.lower() or 'cic-ddos' in dataset_name.lower():
                    self.loaders[dataset_name] = CICDDoS2019Loader(path)
                elif 'ids-2017' in dataset_name.lower() or 'cic-ids' in dataset_name.lower():
                    self.loaders[dataset_name] = CICIDS2017Loader(path)
                elif 'unsw' in dataset_name.lower():
                    self.loaders[dataset_name] = UNSWNB15Loader(path)
                else:
                    self.loaders[dataset_name] = CSVDatasetLoader(path, dataset_name)
                    
                logger.info(f"Initialized loader for {dataset_name}")
                
            except Exception as e:
                logger.error(f"Failed to initialize loader for {dataset_name}: {e}")
                continue
            
    
    def _align_features_across_datasets(self, all_X: List[pd.DataFrame]) -> List[pd.DataFrame]:
        """Enhanced feature alignment across different datasets"""
        # Get all unique features
        all_features = set()
        for X in all_X:
            all_features.update(X.columns)
        
        # Remove non-alignable features but keep important ones
        exclude_features = ['dataset_source', 'flow_id', 'source_ip', 'destination_ip', 'timestamp']
        keep_special = ['attack_type']  # Keep this for debugging/analysis
        
        # Categorize features
        numeric_features = []
        special_features = []
        
        for feature in all_features:
            if feature in exclude_features:
                continue
            elif feature in keep_special:
                special_features.append(feature)
            else:
                # Check if feature is numeric across datasets that have it
                is_numeric = True
                for X in all_X:
                    if feature in X.columns:
                        if not pd.api.types.is_numeric_dtype(X[feature]):
                            is_numeric = False
                            break
                if is_numeric:
                    numeric_features.append(feature)
        
        final_features = sorted(numeric_features) + special_features
        if 'dataset_source' in all_features:  # Always keep dataset source for tracking
            final_features.append('dataset_source')
        
        aligned_X = []
        for i, X in enumerate(all_X):
            X_aligned = pd.DataFrame(index=X.index)
            
            # Add all features, filling missing ones with appropriate defaults
            for feature in final_features:
                if feature in X.columns:
                    X_aligned[feature] = X[feature]
                elif feature == 'dataset_source':
                    # This shouldn't happen as we add it, but safety check
                    X_aligned[feature] = f'dataset_{i}'
                elif feature in special_features:
                    X_aligned[feature] = 'unknown'  # For attack_type etc.
                else:
                    X_aligned[feature] = 0.0  # For numeric features
            
            aligned_X.append(X_aligned)
        
        logger.info(f"Feature alignment completed:")
        logger.info(f"  Total features aligned: {len(final_features)}")
        logger.info(f"  Numeric features: {len(numeric_features)}")
        logger.info(f"  Special features: {special_features}")
        logger.info(f"  Sample features: {final_features[:10]}")
        
        return aligned_X

    async def load_all_datasets(self, max_samples_per_dataset: Optional[int] = None) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Load datasets with improved feature alignment and balance verification"""
        logger.info("Loading datasets with balanced sampling...")
        
        if not self.loaders:
            raise ValueError("No valid dataset loaders initialized")
        
        all_X = []
        all_y = []
        combined_info = {
            'datasets_loaded': [],
            'total_samples': 0,
            'attack_samples': 0,
            'benign_samples': 0,
            'dataset_stats': {},
            'failed_datasets': []
        }
        
        effective_max = max_samples_per_dataset or 55000
        
        for dataset_name, loader in self.loaders.items():
            try:
                logger.info(f"Loading {dataset_name}...")
                
                X, y, info = loader.load_dataset()
                
                # Verify labels are binary
                if not pd.api.types.is_integer_dtype(y) or not set(y.unique()).issubset({0, 1}):
                    logger.error(f"Invalid labels in {dataset_name}: {y.unique()}")
                    continue
                
                # Balance within dataset
                if len(X) > effective_max:
                    attack_mask = (y == 1)
                    benign_mask = (y == 0)
                    
                    n_attacks = min(int(effective_max * 0.65), attack_mask.sum())
                    n_benign = min(int(effective_max * 0.35), benign_mask.sum())
                    
                    selected_idx = []
                    
                    if n_attacks > 0 and attack_mask.any():
                        attack_idx = np.random.choice(
                            np.where(attack_mask)[0], n_attacks, replace=False
                        )
                        selected_idx.extend(attack_idx)
                    
                    if n_benign > 0 and benign_mask.any():
                        benign_idx = np.random.choice(
                            np.where(benign_mask)[0], n_benign, replace=False
                        )
                        selected_idx.extend(benign_idx)
                    
                    if selected_idx:
                        X = X.iloc[selected_idx].reset_index(drop=True)
                        y = y.iloc[selected_idx].reset_index(drop=True)
                
                # Verify final balance
                final_attacks = (y == 1).sum()
                final_benign = (y == 0).sum()
                
                if final_attacks == 0 or final_benign == 0:
                    logger.warning(f"Skipping {dataset_name} - no diversity: {final_attacks} attacks, {final_benign} benign")
                    combined_info['failed_datasets'].append(dataset_name)
                    continue
                
                # Add dataset source tracking
                X = X.copy()
                X['dataset_source'] = dataset_name
                
                all_X.append(X)
                all_y.append(y)
                
                # Update stats
                combined_info['datasets_loaded'].append(dataset_name)
                combined_info['dataset_stats'][dataset_name] = {
                    **info,
                    'final_attack_samples': int(final_attacks),
                    'final_benign_samples': int(final_benign)
                }
                combined_info['attack_samples'] += final_attacks
                combined_info['benign_samples'] += final_benign
                
                logger.info(f"Successfully loaded {dataset_name}: {len(X)} samples "
                        f"({final_attacks} attacks, {final_benign} benign)")
                
            except Exception as e:
                logger.error(f"Failed to load {dataset_name}: {e}")
                combined_info['failed_datasets'].append(dataset_name)
                continue
        
        if not all_X:
            raise ValueError("No datasets were successfully loaded")
        
        # Align features properly
        aligned_X = self._align_features_across_datasets(all_X)
        
        final_X = pd.concat(aligned_X, ignore_index=True)
        final_y = pd.concat(all_y, ignore_index=True)
        
        # Final verification
        final_attack_count = (final_y == 1).sum()
        final_benign_count = (final_y == 0).sum()
        
        combined_info['total_samples'] = len(final_X)
        combined_info['num_features'] = len(final_X.columns) - 1  # Exclude dataset_source
        combined_info['attack_ratio'] = final_y.mean()
        combined_info['final_attack_samples'] = int(final_attack_count)
        combined_info['final_benign_samples'] = int(final_benign_count)
        
        logger.info(f"Final dataset: {len(final_X)} samples "
                f"({final_attack_count} attacks, {final_benign_count} benign) "
                f"- {final_y.mean():.2%} attack ratio")
        
        return final_X, final_y, combined_info


# Updated dataset configurations with corrected paths
DATASET_CONFIGS = {
    "standard": {
        'CIC-DDoS2019': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CIC-DDoS2019 Dataset\CIC-DDoS2019 Dataset",
        'CIC-IDS2017': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\archive(13)",
        'UNSW-NB15': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\OneDrive_2025-08-23\CSV Files\Training and Testing Sets"
    },
    "extended": {
        'CIC-DDoS2019': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CIC-DDoS2019 Dataset\CIC-DDoS2019 Dataset",
        'CIC-IDS2017': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\archive(13)",
        'UNSW-NB15': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\OneDrive_2025-08-23\CSV Files\Training and Testing Sets",
        'CSV-01-12': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-01-12\01-12",
        'CSV-03-11': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-03-11(1)\03-11"
    }
}

def auto_detect_dataset_paths() -> Dict[str, str]:
    """Automatically detect available dataset paths"""
    base_paths = [
        Path("data"),
        Path("../data"), 
        Path("../../data"),
        Path(r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data")
    ]
    
    dataset_patterns = {
        'CIC-DDoS2019': ['CIC-DDoS2019', 'cicddos2019', 'ddos2019'],
        'CIC-IDS2017': ['archive(13)', 'CIC-IDS2017', 'ids2017'],
        'UNSW-NB15': ['OneDrive_2025-08-23', 'UNSW-NB15', 'unsw'],
        'CSV-01-12': ['CSV-01-12', '01-12'],
        'CSV-03-11': ['CSV-03-11', '03-11']
    }
    
    found_paths = {}
    
    for base_path in base_paths:
        if not base_path.exists():
            continue
            
        for dataset_name, patterns in dataset_patterns.items():
            if dataset_name in found_paths:
                continue
                
            for pattern in patterns:
                # Check direct match
                candidate = base_path / pattern
                if candidate.exists():
                    # Look for the actual data directory
                    if dataset_name == 'UNSW-NB15':
                        # Look for CSV Files subdirectory
                        csv_dir = candidate / "CSV Files" / "Training and Testing Sets"
                        if csv_dir.exists():
                            found_paths[dataset_name] = str(csv_dir)
                        elif candidate.exists():
                            found_paths[dataset_name] = str(candidate)
                    elif dataset_name.startswith('CSV'):
                        # Look for numbered subdirectory
                        for subdir in candidate.iterdir():
                            if subdir.is_dir() and subdir.name in ['01-12', '03-11']:
                                found_paths[dataset_name] = str(subdir)
                                break
                        if dataset_name not in found_paths:
                            found_paths[dataset_name] = str(candidate)
                    else:
                        found_paths[dataset_name] = str(candidate)
                    break
                
                # Check subdirectories
                for subdir in base_path.iterdir():
                    if subdir.is_dir() and pattern.lower() in subdir.name.lower():
                        if dataset_name == 'UNSW-NB15':
                            csv_dir = subdir / "CSV Files" / "Training and Testing Sets" 
                            if csv_dir.exists():
                                found_paths[dataset_name] = str(csv_dir)
                            else:
                                found_paths[dataset_name] = str(subdir)
                        else:
                            found_paths[dataset_name] = str(subdir)
                        break
    
    logger.info(f"Auto-detected dataset paths: {list(found_paths.keys())}")
    return found_paths


# Fix 3: Updated dataset configurations with auto-detection
def get_dataset_config(config_name: str = "auto") -> Dict[str, str]:
    """Get dataset configuration with automatic path detection"""
    
    if config_name == "auto":
        return auto_detect_dataset_paths()
    
    # Manual configurations as fallback
    manual_configs = {
        "standard": {
            'CIC-DDoS2019': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CIC-DDoS2019 Dataset\CIC-DDoS2019 Dataset",
            'CIC-IDS2017': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\archive(13)",
            'UNSW-NB15': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\OneDrive_2025-08-23\CSV Files\Training and Testing Sets"
        },
        "extended": {
            'CIC-DDoS2019': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CIC-DDoS2019 Dataset\CIC-DDoS2019 Dataset",
            'CIC-IDS2017': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\archive(13)",
            'UNSW-NB15': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\OneDrive_2025-08-23\CSV Files\Training and Testing Sets",
            'CSV-01-12': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-01-12\01-12",
            'CSV-03-11': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-03-11(1)\03-11"
        },
        "csv_only": {
            'CSV-01-12': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-01-12\01-12",
            'CSV-03-11': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\CSV-03-11(1)\03-11"
        }
    }
    
    manual_config = manual_configs.get(config_name, manual_configs['extended'])
    
    # Validate paths and merge with auto-detected
    auto_config = auto_detect_dataset_paths()
    final_config = {}
    
    # Prefer auto-detected paths, fallback to manual
    for dataset_name in set(list(manual_config.keys()) + list(auto_config.keys())):
        if dataset_name in auto_config:
            final_config[dataset_name] = auto_config[dataset_name]
        elif dataset_name in manual_config and Path(manual_config[dataset_name]).exists():
            final_config[dataset_name] = manual_config[dataset_name]
    
    return final_config


# Fix 4: Enhanced load_training_data with better error recovery
async def load_training_data(config_name: str = "auto", 
                           max_samples_per_dataset: Optional[int] = 20000) -> Tuple[pd.DataFrame, pd.Series, Dict]:
    """
    Enhanced data loading with automatic configuration and error recovery
    """
    logger.info(f"Loading training data with config: {config_name}")
    
    # Get configuration with auto-detection
    config = get_dataset_config(config_name)
    
    if not config:
        raise ValueError("No valid dataset paths found")
    
    logger.info(f"Available datasets: {list(config.keys())}")
    
    # Try loading with progressively simpler configurations
    loading_strategies = [
        ("full", config),
        ("csv_priority", {k: v for k, v in config.items() if 'CSV' in k or k in ['UNSW-NB15']}),
        ("csv_only", {k: v for k, v in config.items() if 'CSV' in k}),
    ]
    
    for strategy_name, strategy_config in loading_strategies:
        if not strategy_config:
            continue
            
        try:
            logger.info(f"Trying {strategy_name} strategy with datasets: {list(strategy_config.keys())}")
            
            loader = MultiDatasetLoader(strategy_config)
            if not loader.loaders:
                logger.warning(f"No valid loaders initialized for {strategy_name} strategy")
                continue
                
            X, y, info = await loader.load_all_datasets(max_samples_per_dataset)
            
            # Verify data quality
            if len(X) < 1000:
                logger.warning(f"Insufficient data from {strategy_name} strategy: {len(X)} samples")
                continue
            
            attack_ratio = y.mean()
            if attack_ratio < 0.01 or attack_ratio > 0.99:
                logger.warning(f"Extreme class imbalance in {strategy_name}: {attack_ratio:.2%}")
                continue
            
            logger.info(f"Successfully loaded data using {strategy_name} strategy: "
                       f"{len(X)} samples, {attack_ratio:.2%} attacks")
            return X, y, info
            
        except Exception as e:
            logger.warning(f"Strategy {strategy_name} failed: {e}")
            continue
    
    raise ValueError("All loading strategies failed")


# Fix 5: Update DATASET_CONFIGS to use auto-detection
DATASET_CONFIGS = {
    "auto": get_dataset_config("auto"),
    "standard": get_dataset_config("standard"), 
    "extended": get_dataset_config("extended"),
    "csv_only": get_dataset_config("csv_only")
}


# Utility functions for debugging
def check_dataset_paths(config_name: str = "extended") -> Dict[str, bool]:
    """Check which dataset paths exist"""
    config = DATASET_CONFIGS.get(config_name, DATASET_CONFIGS['standard'])
    results = {}
    
    for dataset_name, path in config.items():
        path_exists = Path(path).exists()
        results[dataset_name] = path_exists
        
        if path_exists:
            csv_count = len(list(Path(path).glob("*.csv")))
            print(f"✅ {dataset_name}: {path} ({csv_count} CSV files)")
        else:
            print(f"❌ {dataset_name}: {path} (not found)")
    
    return results


if __name__ == "__main__":
    # Test the data loader
    import asyncio
    
    print("Checking dataset paths...")
    check_results = check_dataset_paths("extended")
    
    if any(check_results.values()):
        print("\nTesting data loading...")
        
        async def test_loading():
            try:
                X, y, info = await load_training_data("extended", max_samples_per_dataset=1000)
                print(f"✅ Successfully loaded combined dataset: {X.shape}")
                print(f"   Attack ratio: {info['attack_ratio']:.2%}")
                print(f"   Datasets loaded: {info['datasets_loaded']}")
                return True
            except Exception as e:
                print(f"❌ Failed to load data: {e}")
                return False
        
        success = asyncio.run(test_loading())
        if success:
            print("\n🎉 Data loader is working correctly!")
        else:
            print("\n💥 Data loader needs debugging")
    else:
        print("\n❌ No valid dataset paths found. Please check your configuration.")