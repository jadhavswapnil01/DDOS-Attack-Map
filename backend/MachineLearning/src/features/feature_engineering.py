"""
Advanced Feature Engineering for DDoS Detection
(Updated)
- pytricia for CIDR/prefix lookups (low memory, fast)
- Optional Redis (async) for geo_cache persistence
- Fallbacks: MMDB -> pytricia CSV blocks+locations -> ip2location BIN -> external APIs
- Async-friendly geo enrichment and caching
"""

import json
import csv
import asyncio
import logging
import math
import warnings
from typing import Any, Dict, List, Optional
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict, deque
from datetime import date, timedelta
try:
    import torch
    TORCH_AVAILABLE = True
    try:
        GPU_AVAILABLE = torch.cuda.is_available()
    except Exception:
        GPU_AVAILABLE = False
except Exception:
    # torch not installed or import failed
    torch = None
    TORCH_AVAILABLE = False
    GPU_AVAILABLE = False

# Optional: create a safe device variable
if TORCH_AVAILABLE and GPU_AVAILABLE:
    try:
        DEVICE = torch.device("cuda")
    except Exception:
        DEVICE = torch.device("cpu")
else:
    # If torch not available, set DEVICE = None or keep a CPU-like sentinel
    DEVICE = None
import numpy as np
import pandas as pd

import geoip2.database
import geoip2.errors
from ipaddress import ip_address, IPv4Address, IPv6Address, ip_network
from scipy import interpolate  # Add this import for temporal optimization

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import networkx as nx
from datetime import datetime, timedelta, date
import asyncio
from dataclasses import dataclass
from collections import defaultdict, deque
import geoip2.database
import geoip2.errors
from ipaddress import ip_address, ip_network, IPv4Address, IPv6Address, IPv4Network, IPv6Network
import math
import warnings
import time
import csv
import shelve
import gc
import json
from typing import Sequence, Union
import numpy as np
import pandas as pd
import tempfile
import os

# optional / third-party
try:
    import pytricia
except Exception:
    pytricia = None

# optional redis (async) client (redis-py v4.x supports asyncio)
try:
    import redis.asyncio as aioredis
except Exception:
    aioredis = None

# optional ip2location (if you want to use IP2LOCATION BINs)
try:
    import ip2location
except Exception:
    ip2location = None

# http client
try:
    import aiohttp
    _HAVE_AIOHTTP = True
except Exception:
    _HAVE_AIOHTTP = False

# simplify logging
logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
warnings.filterwarnings("ignore")


@dataclass
class GeoResult:
    latitude: float
    longitude: float
    country: str
    is_suspicious: bool
    asn: int
    org: str

@dataclass
class FlowFeatures:
    """Container for flow-level features"""
    basic_stats: Dict[str, float]
    timing_features: Dict[str, float]
    size_features: Dict[str, float]
    protocol_features: Dict[str, float]
    behavioral_features: Dict[str, float]



def _downcast_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcast numeric columns to smallest safe dtype (float32/int32) in-place as much as possible,
    without changing non-numeric columns.
    """
    # operate on a view copy to avoid large pandas internal consolidation surprises
    numeric_cols = df.select_dtypes(include=['number']).columns
    for col in numeric_cols:
        series = df[col]
        if pd.api.types.is_float_dtype(series):
            # downcast floats to float32
            try:
                df[col] = pd.to_numeric(series, downcast='float')
            except Exception:
                df[col] = series.astype('float32', copy=False)
        elif pd.api.types.is_integer_dtype(series):
            try:
                df[col] = pd.to_numeric(series, downcast='integer')
            except Exception:
                df[col] = series.astype('int32', copy=False)
    return df

def _memory_safe_numeric_view(df: pd.DataFrame, cols: Sequence[str], dtype=np.float32):
    """
    FIXED: Memory-efficient numpy array view that preserves all data
    """
    # Filter columns that actually exist
    existing_cols = [c for c in cols if c in df.columns]
    if not existing_cols:
        return np.array([]).reshape(len(df), 0).astype(dtype)
    
    sub = df[existing_cols]
    
    # Minimize memory usage by processing column by column
    try:
        # Pre-allocate result array
        result = np.zeros((len(sub), len(existing_cols)), dtype=dtype)
        
        for i, col in enumerate(existing_cols):
            col_data = sub[col]
            
            # Handle different data types safely
            if pd.api.types.is_numeric_dtype(col_data.dtype):
                # Convert to target dtype safely
                try:
                    result[:, i] = col_data.astype(dtype, copy=False)
                except (ValueError, OverflowError):
                    # Handle overflow by clipping to safe range
                    if dtype == np.float32:
                        max_val = np.finfo(np.float32).max / 1000
                        min_val = np.finfo(np.float32).min / 1000
                    else:
                        max_val = np.finfo(dtype).max / 1000
                        min_val = np.finfo(dtype).min / 1000
                    
                    clipped_data = np.clip(col_data.fillna(0), min_val, max_val)
                    result[:, i] = clipped_data.astype(dtype)
            else:
                # Non-numeric data - convert to numeric or fill with zeros
                try:
                    numeric_data = pd.to_numeric(col_data, errors='coerce').fillna(0)
                    result[:, i] = numeric_data.astype(dtype)
                except Exception:
                    result[:, i] = 0
        
        return result
        
    except MemoryError:
        # Fallback to disk-backed memmap for very large data
        import tempfile
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.dat')
        tmp.close()
        
        shape = (len(sub), len(existing_cols))
        mm = np.memmap(tmp.name, dtype=dtype, mode='w+', shape=shape)
        
        # Process in smaller chunks to avoid memory spikes
        chunk_size = min(10000, len(sub))
        for start_idx in range(0, len(sub), chunk_size):
            end_idx = min(start_idx + chunk_size, len(sub))
            chunk = sub.iloc[start_idx:end_idx]
            
            for i, col in enumerate(existing_cols):
                col_data = chunk[col]
                try:
                    mm[start_idx:end_idx, i] = col_data.astype(dtype, copy=False)
                except Exception:
                    mm[start_idx:end_idx, i] = pd.to_numeric(col_data, errors='coerce').fillna(0).astype(dtype)
        
        mm.flush()
        return mm

    
class NetworkFlowExtractor:
    """Extract flow-level features from network data"""

    def __init__(self):
        self.protocol_map = {
            'tcp': 6, 'udp': 17, 'icmp': 1, 'igmp': 2, 'ggp': 3, 'ipencap': 4, 'st': 5,
            'cbt': 7, 'egp': 8, 'igp': 9, 'bbn-rcc-mon': 10, 'nvp-ii': 11, 'pup': 12,
            'argus': 13, 'emcon': 14, 'xnet': 15, 'chaos': 16
        }

    def extract_flow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract comprehensive flow features"""
        logger.info("Extracting flow-level features...")

        features = df  # Work on original dataframe
        feature_updates = {}

        # Basic flow statistics
        feature_updates.update(self._extract_basic_stats(df))

        # Timing patterns
        feature_updates.update(self._extract_timing_features(df))

        # Size patterns
        feature_updates.update(self._extract_size_features(df))

        # Protocol patterns
        feature_updates.update(self._extract_protocol_features(df))

        # Behavioral patterns
        feature_updates.update(self._extract_behavioral_features(df))


            # Create result dataframe efficiently
        if feature_updates:
            # Only create new dataframe with updates
            for col_name, col_data in feature_updates.items():
                features = features.assign(**{col_name: col_data})
        return features

    def _extract_basic_stats(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract basic flow statistics"""
        features = {}

        # Packet counts
        if 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
            features['total_packets'] = df['total_fwd_packets'] + df['total_backward_packets']
            features['packet_ratio'] = df['total_fwd_packets'] / (df['total_backward_packets'] + 1e-10)
            features['flow_symmetry'] = np.minimum(df['total_fwd_packets'], df['total_backward_packets']) / (
                        np.maximum(df['total_fwd_packets'], df['total_backward_packets']) + 1e-10)

        # Byte counts
        if 'total_length_of_fwd_packets' in df.columns and 'total_length_of_bwd_packets' in df.columns:
            features['total_bytes'] = df['total_length_of_fwd_packets'] + df['total_length_of_bwd_packets']
            features['byte_ratio'] = df['total_length_of_fwd_packets'] / (df['total_length_of_bwd_packets'] + 1e-10)

        # Flow efficiency metrics
        if 'flow_duration' in df.columns and 'total_packets' in features:
            features['packets_per_second'] = features['total_packets'] / (df['flow_duration'] / 1e6 + 1e-10)  # Convert microseconds

        if 'flow_bytes/s' in df.columns:
            features['bytes_per_second'] = df['flow_bytes/s']

        return features

    def _extract_timing_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract timing-based features"""
        features = {}

        # Inter-arrival times
        iat_columns = ['flow_iat_mean', 'flow_iat_std', 'flow_iat_max', 'flow_iat_min',
                       'fwd_iat_mean', 'fwd_iat_std', 'bwd_iat_mean', 'bwd_iat_std']

        for col in iat_columns:
            if col in df.columns:
                features[f'{col}_norm'] = df[col] / (df[col].max() + 1e-10)

        # Timing regularity
        if 'flow_iat_std' in df.columns and 'flow_iat_mean' in df.columns:
            features['iat_regularity'] = df['flow_iat_std'] / (df['flow_iat_mean'] + 1e-10)

        # Burst detection
        if 'fwd_iat_min' in df.columns and 'fwd_iat_max' in df.columns:
            features['fwd_burst_factor'] = df['fwd_iat_max'] / (df['fwd_iat_min'] + 1e-10)

        return features

    def _extract_size_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract packet size-based features"""
        features = {}

        # Packet length statistics
        size_columns = ['fwd_packet_length_max', 'fwd_packet_length_min', 'fwd_packet_length_mean',
                        'bwd_packet_length_max', 'bwd_packet_length_min', 'bwd_packet_length_mean']

        for col in size_columns:
            if col in df.columns:
                features[f'{col}_norm'] = df[col] / (df[col].max() + 1e-10)

        # Size variability
        if 'fwd_packet_length_std' in df.columns and 'fwd_packet_length_mean' in df.columns:
            features['fwd_size_variability'] = df['fwd_packet_length_std'] / (df['fwd_packet_length_mean'] + 1e-10)

        if 'bwd_packet_length_std' in df.columns and 'bwd_packet_length_mean' in df.columns:
            features['bwd_size_variability'] = df['bwd_packet_length_std'] / (df['bwd_packet_length_mean'] + 1e-10)

        # Size patterns
        if 'packet_length_mean' in df.columns:
            features['is_small_packets'] = (df['packet_length_mean'] < 100).astype(int)
            features['is_large_packets'] = (df['packet_length_mean'] > 1400).astype(int)

        return features

    def _extract_protocol_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract protocol-specific features"""
        features = {}

        # Flag counts
        flag_columns = ['fin_flag_count', 'syn_flag_count', 'rst_flag_count',
                        'psh_flag_count', 'ack_flag_count', 'urg_flag_count']

        for col in flag_columns:
            if col in df.columns:
                features[f'{col}_ratio'] = df[col] / (df.get('total_fwd_packets', 1) + 1e-10)

        # Protocol encoding
        if 'protocol' in df.columns:
            # One-hot encode common protocols
            for proto_name, proto_num in self.protocol_map.items():
                features[f'is_{proto_name}'] = (df['protocol'] == proto_num).astype(int)

        # Port analysis
        if 'destination_port' in df.columns:
            features['is_well_known_port'] = (df['destination_port'] < 1024).astype(int)
            features['is_ephemeral_port'] = (df['destination_port'] > 32767).astype(int)

        return features

    def _extract_behavioral_features(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract behavioral patterns"""
        features = {}

        # Connection patterns
        if 'down/up_ratio' in df.columns:
            features['connection_asymmetry'] = df['down/up_ratio']

        # Activity patterns
        if 'active_mean' in df.columns and 'idle_mean' in df.columns:
            features['activity_ratio'] = df['active_mean'] / (df['idle_mean'] + 1e-10)

        # Subflow analysis
        if 'subflow_fwd_packets' in df.columns and 'total_fwd_packets' in df.columns:
            features['subflow_efficiency'] = df['subflow_fwd_packets'] / (df['total_fwd_packets'] + 1e-10)

        return features


class TemporalFeatureEngineer:
    """Engineer temporal and time-series features"""

    def __init__(self, window_sizes: List[int] = [10, 60, 300]):
        self.window_sizes = window_sizes  # seconds
        self.flow_buffer = defaultdict(deque)

    def extract_temporal_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """Extract temporal features using sliding windows"""
        logger.info("Extracting temporal features...")

        if timestamp_col not in df.columns:
            logger.warning(f"Timestamp column {timestamp_col} not found, skipping temporal features")
            return df

        features = df.copy()

        # Convert timestamp if needed
        if df[timestamp_col].dtype == 'object':
            features[timestamp_col] = pd.to_datetime(df[timestamp_col])

        # Sort by timestamp
        features = features.sort_values(timestamp_col).reset_index(drop=True)

        # Time-based features
        features.update(self._extract_time_features(features, timestamp_col))

        # Multi-window aggregations
        for window_size in self.window_sizes:
            window_features = self._extract_window_features(features, timestamp_col, window_size)
            features.update(window_features)

        return features

    def _extract_time_features(self, df: pd.DataFrame, timestamp_col: str) -> Dict[str, pd.Series]:
        """Extract basic time-based features"""
        features = {}

        timestamps = df[timestamp_col]

        # Time of day features
        features['hour'] = timestamps.dt.hour
        features['day_of_week'] = timestamps.dt.dayofweek
        features['is_weekend'] = (timestamps.dt.dayofweek >= 5).astype(int)
        features['is_business_hours'] = ((timestamps.dt.hour >= 9) & (timestamps.dt.hour <= 17)).astype(int)

        # Periodicity features
        features['hour_sin'] = np.sin(2 * np.pi * timestamps.dt.hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * timestamps.dt.hour / 24)
        features['day_sin'] = np.sin(2 * np.pi * timestamps.dt.dayofweek / 7)
        features['day_cos'] = np.cos(2 * np.pi * timestamps.dt.dayofweek / 7)

        return features

    def _extract_window_features(self, df: pd.DataFrame, timestamp_col: str,
                             window_size: int) -> Dict[str, pd.Series]:
        """Optimized sliding window feature extraction"""
        features = {}
        window_suffix = f'_{window_size}s'
        n_samples = len(df)
        
        # Pre-allocate arrays
        volume_mean = np.zeros(n_samples, dtype=np.float32)
        volume_std = np.zeros(n_samples, dtype=np.float32)
        packet_rate = np.zeros(n_samples, dtype=np.float32)
        unique_sources = np.zeros(n_samples, dtype=np.float32)
        
        timestamps = df[timestamp_col]
        
        # Optimize: only process every Nth sample for large datasets
        step_size = max(1, n_samples // 10000)  # Process max 10k points for efficiency
        sample_indices = range(0, n_samples, step_size)
        
        logger.info(f"Processing {len(sample_indices)} samples for {window_size}s window (step={step_size})")
        
        # Vectorized processing where possible
        for i in sample_indices:
            current_time = timestamps.iloc[i]
            window_start = current_time - timedelta(seconds=window_size)
            
            # Use boolean indexing for efficiency
            window_mask = (timestamps >= window_start) & (timestamps <= current_time)
            
            if window_mask.sum() > 0:
                window_data = df[window_mask]
                
                # Volume statistics
                if 'flow_bytes/s' in df.columns:
                    volume_series = window_data['flow_bytes/s']
                    volume_mean[i] = volume_series.mean()
                    volume_std[i] = volume_series.std()
                
                # Packet rate
                if 'flow_packets/s' in df.columns:
                    packet_rate[i] = window_data['flow_packets/s'].mean()
                
                # Source diversity (optimized)
                if 'source_ip' in df.columns:
                    unique_sources[i] = window_data['source_ip'].nunique()
        
        # Interpolate for skipped indices if step_size > 1
        if step_size > 1:
            from scipy import interpolate
            processed_indices = np.array(sample_indices)
            
            # Interpolate volume_mean
            f_vol_mean = interpolate.interp1d(processed_indices, volume_mean[processed_indices], 
                                            kind='linear', fill_value='extrapolate')
            volume_mean = f_vol_mean(np.arange(n_samples)).astype(np.float32)
            
            # Similar for other features
            f_vol_std = interpolate.interp1d(processed_indices, volume_std[processed_indices], 
                                            kind='linear', fill_value='extrapolate')
            volume_std = f_vol_std(np.arange(n_samples)).astype(np.float32)
            
            f_pkt_rate = interpolate.interp1d(processed_indices, packet_rate[processed_indices], 
                                            kind='linear', fill_value='extrapolate')
            packet_rate = f_pkt_rate(np.arange(n_samples)).astype(np.float32)
            
            f_unique_src = interpolate.interp1d(processed_indices, unique_sources[processed_indices], 
                                            kind='linear', fill_value='extrapolate')
            unique_sources = f_unique_src(np.arange(n_samples)).astype(np.float32)
        
        features[f'volume_mean{window_suffix}'] = volume_mean
        features[f'volume_std{window_suffix}'] = volume_std
        features[f'packet_rate{window_suffix}'] = packet_rate
        features[f'source_diversity{window_suffix}'] = unique_sources
        
        return features


class GraphFeatureEngineer:
    """Engineer graph-based features from network connections"""

    def __init__(self):
        self.graph_cache = {}
        self.node_cache = {}

    def extract_graph_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract graph-based network features"""
        logger.info("Extracting graph-based features...")

        if 'source_ip' not in df.columns or 'destination_ip' not in df.columns:
            logger.warning("IP columns not found, skipping graph features")
            return df

        features = df.copy()

        # Build network graph
        G = self._build_network_graph(df)

        # Extract centrality features
        features.update(self._extract_centrality_features(df, G))

        # Extract community features
        features.update(self._extract_community_features(df, G))

        # Extract path features
        features.update(self._extract_path_features(df, G))

        return features

    def _build_network_graph(self, df: pd.DataFrame) -> nx.Graph:
        """Build NetworkX graph from flow data"""
        G = nx.DiGraph()  # Directed graph for flow analysis

        for _, row in df.iterrows():
            src = row['source_ip']
            dst = row['destination_ip']

            # Add edge with flow attributes
            if G.has_edge(src, dst):
                G[src][dst]['weight'] += 1
                G[src][dst]['total_bytes'] = G[src][dst].get('total_bytes', 0) + row.get('total_bytes', 0)
            else:
                G.add_edge(src, dst, weight=1, total_bytes=row.get('total_bytes', 0))

        return G

    def _extract_centrality_features(self, df: pd.DataFrame, G: nx.Graph) -> Dict[str, pd.Series]:
        """Extract centrality-based features"""
        features = {}

        # Calculate centrality measures
        try:
            in_degree_cent = nx.in_degree_centrality(G)
            out_degree_cent = nx.out_degree_centrality(G)
            betweenness_cent = nx.betweenness_centrality(G, k=min(1000, len(G.nodes())))

            # Map to dataframe rows
            features['src_in_degree'] = df['source_ip'].map(in_degree_cent).fillna(0)
            features['src_out_degree'] = df['source_ip'].map(out_degree_cent).fillna(0)
            features['src_betweenness'] = df['source_ip'].map(betweenness_cent).fillna(0)

            features['dst_in_degree'] = df['destination_ip'].map(in_degree_cent).fillna(0)
            features['dst_out_degree'] = df['destination_ip'].map(out_degree_cent).fillna(0)
            features['dst_betweenness'] = df['destination_ip'].map(betweenness_cent).fillna(0)

        except Exception as e:
            logger.warning(f"Failed to compute centrality features: {e}")
            # Fill with zeros if computation fails
            for feature_name in ['src_in_degree', 'src_out_degree', 'src_betweenness',
                                 'dst_in_degree', 'dst_out_degree', 'dst_betweenness']:
                features[feature_name] = 0.0

        return features

    def _extract_community_features(self, df: pd.DataFrame, G: nx.Graph) -> Dict[str, pd.Series]:
        """Extract community detection features"""
        features = {}

        try:
            # Simple community detection using connected components
            components = list(nx.strongly_connected_components(G))

            # Create community mapping
            node_to_community = {}
            for i, component in enumerate(components):
                for node in component:
                    node_to_community[node] = i

            # Map to features
            features['src_community'] = df['source_ip'].map(node_to_community).fillna(-1)
            features['dst_community'] = df['destination_ip'].map(node_to_community).fillna(-1)
            features['same_community'] = (features['src_community'] == features['dst_community']).astype(int)

        except Exception as e:
            logger.warning(f"Failed to compute community features: {e}")
            features['src_community'] = 0
            features['dst_community'] = 0
            features['same_community'] = 0

        return features

    def _extract_path_features(self, df: pd.DataFrame, G: nx.Graph) -> Dict[str, pd.Series]:
        """Extract path-based features"""
        features = {}

        # Initialize arrays
        n_samples = len(df)
        shortest_path_length = np.full(n_samples, -1, dtype=float)

        # Calculate shortest paths (sample for large graphs)
        sample_size = min(1000, n_samples)
        sample_indices = np.random.choice(n_samples, sample_size, replace=False)

        for i in sample_indices:
            src = df.iloc[i]['source_ip']
            dst = df.iloc[i]['destination_ip']

            try:
                if src in G and dst in G:
                    path_length = nx.shortest_path_length(G, src, dst)
                    shortest_path_length[i] = path_length
            except nx.NetworkXNoPath:
                shortest_path_length[i] = np.inf
            except Exception:
                continue

        features['shortest_path_length'] = shortest_path_length
        features['has_path'] = (shortest_path_length > 0) & (shortest_path_length != np.inf)

        return features



class GeoIPEnricher:
    """
    GeoIP enrichment with pytricia + optional Redis caching + async external API support.
    Provide file paths & keys via config.

    Config keys (examples provided in the "config" dict below):
      - geoip_db_path: path to GeoLite2-City.mmdb (MaxMind)
      - geolite_blocks_csvs: list of City/ASN Blocks CSV (IPv4 and IPv6)
      - geolite_locations_csvs: list of Locations CSVs (language variants)
      - geolite_asn_csv: GeoLite2-ASN-Blocks-IPv4/6 CSV (optional)
      - ip2location_path: IP2LOCATION BIN path (optional)
      - abstractapi_key: AbstractAPI key (string)
      - ipgeolocation_key: ipgeolocation.io key (string)
      - redis_url: if provided, use redis.asyncio.from_url(redis_url)
      - geo_cache_shelve_path: optional fallback shelve path for persistent cache
      - geo_api_order: list like ['abstractapi','ipgeolocation']
    """

    def __init__(self, *,
                 geoip_db_path: Optional[str] = None,
                 geolite_blocks_csvs: Optional[List[str]] = None,
                 geolite_locations_csvs: Optional[List[str]] = None,
                 geolite_asn_csv: Optional[str] = None,
                 ip2location_path: Optional[str] = None,
                 abstractapi_key: Optional[str] = None,
                 ipgeolocation_key: Optional[str] = None,
                 redis_url: Optional[str] = None,
                 geo_cache_shelve_path: Optional[str] = None,
                 geo_api_order: Optional[List[str]] = None):
        self.geo_cache: Dict[str, Dict[str, Any]] = {}
        self._shelve_path = geo_cache_shelve_path
        self._shelve = None

        # load mmdb reader if provided
        self.reader = None
        if geoip_db_path and Path(geoip_db_path).exists():
            try:
                self.reader = geoip2.database.Reader(str(geoip_db_path))
                logger.info(f"Loaded MMDB: {geoip_db_path}")
            except Exception as e:
                logger.warning(f"Failed to open MMDB {geoip_db_path}: {e}")

        # pytricia tries for efficient CIDR lookup
        self._pt_v4 = None
        self._pt_v6 = None
        if pytricia:
            self._pt_v4 = pytricia.PyTricia(32)
            self._pt_v6 = pytricia.PyTricia(128)
        else:
            logger.warning("pytricia not installed — CSV block lookups will be slower/in-memory.")

        # store CSV lists
        self._blocks_csvs = geolite_blocks_csvs or []
        self._locations_csvs = geolite_locations_csvs or []
        self._asn_csv = geolite_asn_csv
        self._asn_entries = []  # fallback if pytricia missing

        # load CSV blocks -> pytricia
        if self._blocks_csvs and pytricia:
            self._load_blocks_to_pytricia(self._blocks_csvs)

        # load locations CSVs map (geoname_id -> row)
        self._locations_map = {}
        if self._locations_csvs:
            self._load_locations(self._locations_csvs)

        # ASN CSV -> pytricia or list
        if self._asn_csv:
            self._load_asn_csv(self._asn_csv)

        # ip2location bin support
        self.ip2_db = None
        if ip2location and ip2location_path and Path(ip2location_path).exists():
            try:
                self.ip2_db = ip2location.IP2Location(ip2location_path)
            except Exception as e:
                logger.warning(f"Failed to open IP2Location DB {ip2location_path}: {e}")

        # API keys + order
        self.abstractapi_key = abstractapi_key
        self.ipgeolocation_key = ipgeolocation_key
        self.api_order = geo_api_order or ['abstractapi', 'ipgeolocation']

        # daily API counters (simple)
        self.daily_api_counters = {
            'abstractapi': {'date': date.today(), 'count': 0},
            'ipgeolocation': {'date': date.today(), 'count': 0}
        }

        # aiohttp session lazy
        self._aiohttp_session = None

        # Redis optional (async)
        self.redis = None
        self.redis_url = redis_url
        if redis_url:
            if aioredis is None:
                logger.warning("redis.asyncio not available; install 'redis' package to use redis caching")
            else:
                try:
                    self.redis = aioredis.from_url(redis_url)
                    logger.info(f"Using Redis cache at {redis_url}")
                except Exception as e:
                    logger.warning(f"Failed to connect to Redis at {redis_url}: {e}")
                    self.redis = None

        # fallback persistent shelve (sync, simple)
        if not self.redis and self._shelve_path:
            try:
                import shelve
                self._shelve = shelve.open(self._shelve_path)
                # load existing geo_cache if present
                if 'geo_cache' in self._shelve:
                    self.geo_cache.update(self._shelve['geo_cache'])
                    logger.info(f"Loaded persistent geo_cache from {self._shelve_path}")
            except Exception as e:
                logger.warning(f"Failed to open shelve {self._shelve_path}: {e}")
                self._shelve = None

    def _load_blocks_to_pytricia(self, csv_paths: List[str]) -> None:
        if pytricia is None:
            return
        loaded = 0
        for p in csv_paths:
            try:
                with open(p, newline='', encoding='utf-8') as fh:
                    reader = csv.DictReader(fh)
                    for r in reader:
                        net = r.get('network') or r.get('Network') or r.get('cidr')
                        if not net:
                            continue
                        try:
                            # store meta as jsonable dict
                            meta = dict(r)
                            if ':' in net:
                                self._pt_v6[str(net)] = meta
                            else:
                                self._pt_v4[str(net)] = meta
                            loaded += 1
                        except Exception:
                            continue
                logger.info(f"Loaded blocks from {p} into pytricia")
            except Exception as e:
                logger.warning(f"Failed to load blocks CSV {p}: {e}")
        logger.info(f"pytricia: loaded {loaded} prefixes")

    def _load_locations(self, paths: List[str]) -> None:
        for p in paths:
            try:
                with open(p, newline='', encoding='utf-8') as fh:
                    reader = csv.DictReader(fh)
                    for r in reader:
                        gid = r.get('geoname_id') or r.get('geonameId')
                        if gid:
                            self._locations_map[str(gid)] = r
                logger.info(f"Loaded locations CSV {p} (entries={len(self._locations_map)})")
            except Exception as e:
                logger.warning(f"Failed to load locations CSV {p}: {e}")

    def _load_asn_csv(self, path: str) -> None:
        try:
            if pytricia:
                # attempt to load into pytricia as well for fast ASN match
                with open(path, newline='', encoding='utf-8') as fh:
                    reader = csv.DictReader(fh)
                    loaded = 0
                    for r in reader:
                        net = r.get('network')
                        if not net:
                            continue
                        meta = {'asn': r.get('autonomous_system_number'), 'org': r.get('autonomous_system_organization')}
                        if ':' in net:
                            self._pt_v6[str(net)] = {**(self._pt_v6.get(str(net), {})), **meta}
                        else:
                            self._pt_v4[str(net)] = {**(self._pt_v4.get(str(net), {})), **meta}
                        loaded += 1
                logger.info(f"Loaded ASN CSV into pytricia: {path} ({loaded} entries)")
            else:
                # fallback to list
                with open(path, newline='', encoding='utf-8') as fh:
                    reader = csv.DictReader(fh)
                    for r in reader:
                        try:
                            net = ip_network(r.get('network'))
                            self._asn_entries.append((net, {'asn': r.get('autonomous_system_number'),
                                                            'org': r.get('autonomous_system_organization')}))
                        except Exception:
                            continue
                logger.info(f"Loaded ASN CSV (list) {path}")
        except Exception as e:
            logger.warning(f"Failed to load ASN CSV {path}: {e}")

    async def _ensure_aiohttp(self):
        if not _HAVE_AIOHTTP:
            return None
        if self._aiohttp_session is None:
            self._aiohttp_session = aiohttp.ClientSession()
        return self._aiohttp_session

    async def _redis_get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.redis:
            return None
        try:
            b = await self.redis.get(key)
            if not b:
                return None
            return json.loads(b)
        except Exception:
            return None

    async def _redis_set(self, key: str, value: Dict[str, Any], ttl_seconds: int = 86400):
        if not self.redis:
            return
        try:
            await self.redis.set(key, json.dumps(value), ex=ttl_seconds)
        except Exception:
            pass

    def _shelve_get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self._shelve:
            return None
        try:
            return self._shelve.get(key)
        except Exception:
            return None

    def _shelve_set(self, key: str, value: Dict[str, Any]):
        if not self._shelve:
            return
        try:
            # store under a top-level dict 'geo_cache'
            existing = self._shelve.get('geo_cache', {})
            existing[key] = value
            self._shelve['geo_cache'] = existing
            self._shelve.sync()
        except Exception:
            pass

    async def enrich_with_geo_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main async entrypoint — returns df with src_/dst_ fields added"""
        if df is None or len(df) == 0:
            return df

        features = df.copy()
        ips = set()
        if 'source_ip' in features.columns:
            ips.update(features['source_ip'].dropna().unique().tolist())
        if 'destination_ip' in features.columns:
            ips.update(features['destination_ip'].dropna().unique().tolist())

        # concurrent lookups
        sem = asyncio.Semaphore(200)

        async def worker(ip):
            async with sem:
                return ip, await self._lookup_ip_async(ip)

        tasks = [worker(ip) for ip in ips if pd.notna(ip)]
        results = {}
        if tasks:
            for coro in asyncio.as_completed(tasks):
                try:
                    ip, res = await coro
                    results[ip] = res
                except Exception as e:
                    logger.debug(f"lookup worker error: {e}")

        def get_field(series, key, default):
            return series.map(lambda ip: results.get(ip, {}).get(key, default) if pd.notna(ip) else default)

        if 'source_ip' in features.columns:
            features['src_latitude'] = get_field(features['source_ip'], 'latitude', 0.0)
            features['src_longitude'] = get_field(features['source_ip'], 'longitude', 0.0)
            features['src_country'] = get_field(features['source_ip'], 'country', 'XX')
            features['src_is_suspicious'] = get_field(features['source_ip'], 'is_suspicious', False)
            features['src_asn'] = get_field(features['source_ip'], 'asn', -1)
            features['src_org'] = get_field(features['source_ip'], 'org', '')

        if 'destination_ip' in features.columns:
            features['dst_latitude'] = get_field(features['destination_ip'], 'latitude', 0.0)
            features['dst_longitude'] = get_field(features['destination_ip'], 'longitude', 0.0)
            features['dst_country'] = get_field(features['destination_ip'], 'country', 'XX')
            features['dst_is_suspicious'] = get_field(features['destination_ip'], 'is_suspicious', False)
            features['dst_asn'] = get_field(features['destination_ip'], 'asn', -1)
            features['dst_org'] = get_field(features['destination_ip'], 'org', '')

        # geo distance if lat/lon present
        if all(c in features.columns for c in ('src_latitude', 'src_longitude', 'dst_latitude', 'dst_longitude')):
            features['geo_distance'] = self._calculate_distances(
                features['src_latitude'].astype(float),
                features['src_longitude'].astype(float),
                features['dst_latitude'].astype(float),
                features['dst_longitude'].astype(float),
            )

        return features

    async def _lookup_ip_async(self, ip: str) -> Dict[str, Any]:
        """Lookup IP using: redis -> in-memory cache -> MMDB -> pytricia blocks -> ip2location -> external APIs -> fallback"""
        if not ip or pd.isna(ip):
            return {'latitude': 0.0, 'longitude': 0.0, 'country': 'XX', 'is_suspicious': False, 'asn': -1, 'org': ''}

        # 1) Redis cache
        if self.redis:
            key = f"geo:{ip}"
            try:
                cached = await self._redis_get(key)
                if cached:
                    return cached
            except Exception:
                pass

        # 2) In-memory cache
        if ip in self.geo_cache:
            return self.geo_cache[ip]

        # 3) Shelve fallback
        if not self.redis and self._shelve:
            cached = self._shelve_get(f"geo:{ip}")
            if cached:
                self.geo_cache[ip] = cached
                return cached

        # 4) MaxMind MMDB
        if self.reader:
            try:
                resp = self.reader.city(ip)
                country = resp.country.iso_code or 'XX'
                lat = float(resp.location.latitude or 0.0)
                lon = float(resp.location.longitude or 0.0)
                # ASN extraction if separate db exists not supported here; leave -1
                result = {'latitude': lat, 'longitude': lon, 'country': country,
                          'is_suspicious': self._is_suspicious_location(country), 'asn': -1, 'org': ''}
                # cache
                self.geo_cache[ip] = result
                if self.redis:
                    await self._redis_set(key, result)
                elif self._shelve:
                    self._shelve_set(key, result)
                return result
            except geoip2.errors.AddressNotFoundError:
                pass
            except Exception as e:
                logger.debug(f"MMDB lookup error for {ip}: {e}")

        # 5) pytricia CSV block lookup (fast & memory-efficient)
        try:
            ip_obj = ip_address(ip)
            pt = self._pt_v4 if isinstance(ip_obj, IPv4Address) else self._pt_v6
            if pt is not None:
                try:
                    meta = pt.get(str(ip))
                    if meta:
                        # try geoname linking to locations_map
                        geoname = meta.get('geoname_id') or meta.get('geonameId')
                        lat = None
                        lon = None
                        if geoname and str(geoname) in self._locations_map:
                            loc = self._locations_map[str(geoname)]
                            lat = float(loc.get('latitude') or loc.get('lat') or 0.0)
                            lon = float(loc.get('longitude') or loc.get('lon') or 0.0)
                        if lat is None:
                            lat = float(meta.get('latitude') or meta.get('lat') or 0.0)
                        if lon is None:
                            lon = float(meta.get('longitude') or meta.get('lon') or 0.0)
                        country = meta.get('country_iso_code') or meta.get('country_code') or meta.get('registered_country_iso_code') or meta.get('country') or 'XX'

                        # ASN via meta or _asn_entries
                        asn = -1
                        org = ''
                        if meta.get('autonomous_system_number'):
                            try:
                                asn = int(meta.get('autonomous_system_number'))
                            except Exception:
                                asn = -1
                            org = meta.get('autonomous_system_organization', '')

                        # fallback to search _asn_entries if present
                        if asn == -1 and self._asn_entries:
                            for net, asn_meta in self._asn_entries:
                                if ip_obj in net:
                                    try:
                                        asn = int(asn_meta.get('asn', -1))
                                    except Exception:
                                        asn = -1
                                    org = asn_meta.get('org', '')
                                    break

                        result = {'latitude': lat, 'longitude': lon, 'country': country,
                                  'is_suspicious': self._is_suspicious_location(country),
                                  'asn': asn, 'org': org}
                        self.geo_cache[ip] = result
                        if self.redis:
                            await self._redis_set(f"geo:{ip}", result)
                        elif self._shelve:
                            self._shelve_set(f"geo:{ip}", result)
                        return result
                except Exception:
                    pass
        except Exception:
            pass

        # 6) ip2location binary
        if self.ip2_db:
            try:
                rec = self.ip2_db.get_all(ip)
                lat = float(getattr(rec, 'latitude', 0.0) or 0.0)
                lon = float(getattr(rec, 'longitude', 0.0) or 0.0)
                country = getattr(rec, 'country_short', '') or getattr(rec, 'country_long', '') or 'XX'
                asn = int(getattr(rec, 'asn', -1) or -1)
                org = getattr(rec, 'isp', '') or ''
                result = {'latitude': lat, 'longitude': lon, 'country': country,
                          'is_suspicious': self._is_suspicious_location(country),
                          'asn': asn, 'org': org}
                self.geo_cache[ip] = result
                if self.redis:
                    await self._redis_set(f"geo:{ip}", result)
                elif self._shelve:
                    self._shelve_set(f"geo:{ip}", result)
                return result
            except Exception:
                pass

        # 7) External APIs (in configured order) with daily counters and conservative caps
        for api in self.api_order:
            if api == 'abstractapi' and self.abstractapi_key:
                today = date.today()
                cnt = self.daily_api_counters['abstractapi']
                if cnt['date'] != today:
                    cnt['date'] = today
                    cnt['count'] = 0
                if cnt['count'] >= 950:  # conservative cap, change if you want
                    continue
                res = await self._call_abstractapi(ip)
                if res:
                    cnt['count'] += 1
                    self.geo_cache[ip] = res
                    if self.redis:
                        await self._redis_set(f"geo:{ip}", res)
                    elif self._shelve:
                        self._shelve_set(f"geo:{ip}", res)
                    return res

            if api == 'ipgeolocation' and self.ipgeolocation_key:
                today = date.today()
                cnt = self.daily_api_counters['ipgeolocation']
                if cnt['date'] != today:
                    cnt['date'] = today
                    cnt['count'] = 0
                if cnt['count'] >= 1000:
                    continue
                res = await self._call_ipgeolocation(ip)
                if res:
                    cnt['count'] += 1
                    self.geo_cache[ip] = res
                    if self.redis:
                        await self._redis_set(f"geo:{ip}", res)
                    elif self._shelve:
                        self._shelve_set(f"geo:{ip}", res)
                    return res

        # final fallback
        result = {'latitude': 0.0, 'longitude': 0.0, 'country': 'XX', 'is_suspicious': False, 'asn': -1, 'org': ''}
        self.geo_cache[ip] = result
        if self.redis:
            await self._redis_set(f"geo:{ip}", result)
        elif self._shelve:
            self._shelve_set(f"geo:{ip}", result)
        return result

    async def _call_abstractapi(self, ip: str) -> Optional[Dict[str, Any]]:
        if not self.abstractapi_key:
            return None
        params = {'api_key': self.abstractapi_key, 'ip_address': ip}
        if _HAVE_AIOHTTP:
            sess = await self._ensure_aiohttp()
            try:
                async with sess.get('https://ipgeolocation.abstractapi.com/v1/', params=params, timeout=10) as r:
                    if r.status != 200:
                        return None
                    j = await r.json()
                    return {
                        'latitude': float(j.get('latitude') or 0.0),
                        'longitude': float(j.get('longitude') or 0.0),
                        'country': j.get('country') or j.get('country_code') or 'XX',
                        'is_suspicious': False,
                        'asn': j.get('connection', {}).get('autonomous_system_number', -1),
                        'org': j.get('connection', {}).get('autonomous_system_organization', '') or j.get('isp_name', '')
                    }
            except Exception:
                return None
        else:
            # sync fallback
            import requests
            try:
                r = requests.get('https://ipgeolocation.abstractapi.com/v1/', params=params, timeout=10)
                if r.status_code != 200:
                    return None
                j = r.json()
                return {
                    'latitude': float(j.get('latitude') or 0.0),
                    'longitude': float(j.get('longitude') or 0.0),
                    'country': j.get('country') or j.get('country_code') or 'XX',
                    'is_suspicious': False,
                    'asn': j.get('connection', {}).get('autonomous_system_number', -1),
                    'org': j.get('connection', {}).get('autonomous_system_organization', '') or j.get('isp_name', '')
                }
            except Exception:
                return None

    async def _call_ipgeolocation(self, ip: str) -> Optional[Dict[str, Any]]:
        if not self.ipgeolocation_key:
            return None
        params = {'apiKey': self.ipgeolocation_key, 'ip': ip}
        if _HAVE_AIOHTTP:
            sess = await self._ensure_aiohttp()
            try:
                async with sess.get('https://api.ipgeolocation.io/v2/ipgeo', params=params, timeout=10) as r:
                    if r.status != 200:
                        return None
                    j = await r.json()
                    loc = j.get('location', {})
                    return {
                        'latitude': float(loc.get('latitude') or j.get('latitude') or 0.0),
                        'longitude': float(loc.get('longitude') or j.get('longitude') or 0.0),
                        'country': j.get('country_code2') or j.get('country_name') or 'XX',
                        'is_suspicious': False,
                        'asn': j.get('asn', {}).get('asn') or j.get('autonomous_system_number', -1),
                        'org': j.get('asn', {}).get('name') or j.get('organisation', '') or ''
                    }
            except Exception:
                return None
        else:
            import requests
            try:
                r = requests.get('https://api.ipgeolocation.io/v2/ipgeo', params=params, timeout=10)
                if r.status_code != 200:
                    return None
                j = r.json()
                loc = j.get('location', {})
                return {
                    'latitude': float(loc.get('latitude') or j.get('latitude') or 0.0),
                    'longitude': float(loc.get('longitude') or j.get('longitude') or 0.0),
                    'country': j.get('country_code2') or j.get('country_name') or 'XX',
                    'is_suspicious': False,
                    'asn': j.get('asn', {}).get('asn') or j.get('autonomous_system_number', -1),
                    'org': j.get('asn', {}).get('name') or j.get('organisation', '') or ''
                }
            except Exception:
                return None

    def _is_suspicious_location(self, country_code: str) -> bool:
        try:
            return str(country_code).upper() in {'CN', 'RU', 'KP', 'IR'}
        except Exception:
            return False

    def _calculate_distances(self, lat1, lon1, lat2, lon2):
        # expects pandas Series or arraylike -> returns Series
        lat1 = np.radians(lat1.astype(float))
        lon1 = np.radians(lon1.astype(float))
        lat2 = np.radians(lat2.astype(float))
        lon2 = np.radians(lon2.astype(float))
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        return 6371 * c

    def close(self):
        # close aiohttp session and redis
        try:
            if self._aiohttp_session:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.run_until_complete(self._aiohttp_session.close())
                else:
                    asyncio.run(self._aiohttp_session.close())
        except Exception:
            pass
        try:
            if self.redis:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.run_until_complete(self.redis.close())
                else:
                    asyncio.run(self.redis.close())
        except Exception:
            pass
        try:
            if self._shelve:
                self._shelve.close()
        except Exception:
            pass


class AnomalyFeatureEngineer:
    """Memory-optimized anomaly detection features"""

    def __init__(self, max_features_per_type=90):
        self.baseline_stats = {}
        self.z_score_threshold = 3.0
        self.max_features_per_type = max_features_per_type  # Limit feature explosion
        
    def _extract_network_flow_anomalies(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """FIXED: Enhanced DDoS-focused network flow anomaly detection with memory optimization"""
        features = {}
        
        try:
            # *** PRESERVE CRITICAL DDOS FEATURES ***
            
            # 1. Enhanced Volume Detection with preserved feature names
            volume_cols = ['flow_bytes/s', 'flow bytes/s', 'total_bytes', 
                        'total_length_of_fwd_packets', 'total_length_of_bwd_packets']
            
            volume_data = None
            volume_col_used = None
            for col in volume_cols:
                if col in df.columns and df[col].std() > 0:
                    volume_data = df[col].astype('float32')
                    volume_col_used = col
                    break
            
            if volume_data is not None:
                # Calculate robust statistics
                volume_median = volume_data.median()
                volume_q75 = volume_data.quantile(0.75)
                volume_q90 = volume_data.quantile(0.90)
                volume_q95 = volume_data.quantile(0.95)
                volume_q99 = volume_data.quantile(0.99)
                
                # CRITICAL FEATURES - Use exact names for preservation
                features['volume_amplification'] = np.clip(
                    volume_data / (volume_median + 1), 0, 1000
                ).astype('float32')
                
                features['high_volume_flow'] = (volume_data > volume_q95).astype('int8')
                features['extreme_volume_flow'] = (volume_data > volume_q99).astype('int8')
                
                # Volume consistency patterns
                if len(volume_data) > 100:
                    rolling_mean = volume_data.rolling(window=min(50, len(volume_data)//10), center=True).mean()
                    volume_consistency = (np.abs(volume_data - rolling_mean) < (rolling_mean * 0.3))
                    features['volume_pattern_consistency'] = volume_consistency.fillna(False).astype('int8')
            
            # 2. Enhanced Packet Rate Analysis  
            rate_cols = ['flow_packets/s', 'flow packets/s', 'fwd_packets/s', 'bwd_packets/s']
            
            rate_data = None
            for col in rate_cols:
                if col in df.columns and df[col].std() > 0:
                    rate_data = df[col].astype('float32')
                    break
            
            if rate_data is not None:
                rate_q95 = rate_data.quantile(0.95)
                rate_q99 = rate_data.quantile(0.99)
                
                # CRITICAL RATE FEATURES
                features['high_packet_rate'] = (rate_data > rate_q95).astype('int8')
                features['extreme_packet_rate'] = (rate_data > rate_q99).astype('int8')
                
                # Rate burst detection
                if len(rate_data) > 100:
                    rate_rolling_max = rate_data.rolling(window=min(20, len(rate_data)//20)).max()
                    rate_rolling_mean = rate_data.rolling(window=min(50, len(rate_data)//10)).mean()
                    burst_ratio = rate_rolling_max / (rate_rolling_mean + 1)
                    features['packet_rate_burst'] = (burst_ratio > 5).fillna(False).astype('int8')
            
            # 3. CRITICAL: Flow Asymmetry Detection (Top correlator)
            if 'total_fwd_packets' in df.columns and 'total_backward_packets' in df.columns:
                fwd_pkts = df['total_fwd_packets'].astype('float32')
                bwd_pkts = df['total_backward_packets'].astype('float32')
                
                # PRESERVE EXACT FEATURE NAMES
                asymmetry_ratio = fwd_pkts / (bwd_pkts + 1)
                features['flow_asymmetry_ratio'] = np.clip(asymmetry_ratio, 0, 1000).astype('float32')
                
                features['unidirectional_flow'] = (bwd_pkts == 0).astype('int8')
                features['highly_asymmetric_flow'] = (asymmetry_ratio > 20).astype('int8')
                
                # Response efficiency (TOP CORRELATOR from logs)
                total_pkts = fwd_pkts + bwd_pkts
                response_pkts = np.minimum(fwd_pkts, bwd_pkts)
                features['response_efficiency'] = response_pkts / (total_pkts + 1)
            
            # 4. Enhanced Protocol-Specific Features
            if 'protocol' in df.columns:
                protocol = df['protocol']
                
                # Protocol-specific attack patterns
                is_udp = (protocol == 17).astype('int8')
                is_tcp = (protocol == 6).astype('int8')
                is_icmp = (protocol == 1).astype('int8')
                
                # Combine with volume for attack signatures
                if volume_data is not None:
                    volume_threshold = volume_data.quantile(0.9)
                    features['udp_high_volume'] = (is_udp & (volume_data > volume_threshold)).astype('int8')
                    features['tcp_high_volume'] = (is_tcp & (volume_data > volume_threshold)).astype('int8')
                    features['icmp_high_volume'] = (is_icmp & (volume_data > volume_threshold * 0.5)).astype('int8')
            
            # 5. Target Analysis (High correlators from logs)
            if 'destination_port' in df.columns:
                dst_port = df['destination_port'].fillna(0)
                
                # PRESERVE EXACT NAMES
                features['targets_dns'] = (dst_port == 53).astype('int8')
                features['targets_web'] = ((dst_port == 80) | (dst_port == 443)).astype('int8') 
                features['targets_common_services'] = (dst_port < 1024).astype('int8')
                
                # Enhanced target analysis
                features['targets_ssh'] = (dst_port == 22).astype('int8')
                features['targets_ftp'] = ((dst_port == 20) | (dst_port == 21)).astype('int8')
            
            # 6. Flag-based Attack Signatures (Top correlators)
            flag_cols = ['urg_flag_count', 'rst_flag_count', 'syn_flag_count', 'ack_flag_count']
            for col in flag_cols:
                if col in df.columns:
                    flag_data = df[col].fillna(0).astype('float32')
                    
                    # PRESERVE EXACT NAMES - these are top correlators
                    features[col] = flag_data
                    
                    # Enhanced flag analysis
                    if col == 'syn_flag_count' and 'ack_flag_count' in df.columns:
                        ack_flags = df['ack_flag_count'].fillna(0)
                        # SYN flood signature
                        features['syn_flood_signature'] = (
                            (flag_data > 0) & (ack_flags == 0)
                        ).astype('int8')
            
            logger.info(f"FIXED: Enhanced DDoS anomaly features: {len(features)} preserved features")
            
        except Exception as e:
            logger.error(f"Error in enhanced DDoS anomaly detection: {e}")
            # Ensure we return at least empty dict to avoid pipeline failures
            features = {}
        
        return features
        
    def extract_anomaly_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract anomaly-based features with memory optimization"""
        logger.info("Extracting anomaly features...")
        
        # Check memory usage before processing
        memory_usage_mb = df.memory_usage(deep=True).sum() / 1024**2
        logger.info(f"Input dataframe memory usage: {memory_usage_mb:.1f} MB")
        
        # If dataframe is too large, use chunked processing
        if memory_usage_mb > 1000:  # > 1GB
            logger.info("Large dataframe detected, using chunked processing")
            return self._extract_anomaly_features_chunked(df)
        
        features = df.copy()
        
        # Process features in batches to avoid memory explosion
        try:
            # Statistical anomalies (memory-optimized)
            stat_features = self._extract_statistical_anomalies_optimized(df)
            if stat_features:
                # Add features incrementally to avoid large temporary dict
                for col_name, col_data in stat_features.items():
                    features[col_name] = col_data
                    
            # Behavioral anomalies
            behavioral_features = self._extract_behavioral_anomalies_optimized(df)
            if behavioral_features:
                for col_name, col_data in behavioral_features.items():
                    features[col_name] = col_data
                    
            # Temporal anomalies
            temporal_features = self._extract_temporal_anomalies_optimized(df)
            if temporal_features:
                for col_name, col_data in temporal_features.items():
                    features[col_name] = col_data
                    
            ddos_features = self._extract_network_flow_anomalies(df)
            if ddos_features:
                for col_name, col_data in ddos_features.items():
                    features[col_name] = col_data
                    
        except MemoryError as e:
            logger.error(f"Memory error in anomaly feature extraction: {e}")
            # Return original dataframe if memory error
            return df
            
        logger.info(f"Anomaly features extracted: {len(features.columns) - len(df.columns)} new features")
        return features

    def _extract_anomaly_features_chunked(self, df: pd.DataFrame, chunk_size: int = 10000) -> pd.DataFrame:
        """Process anomaly features in chunks for large datasets"""
        logger.info(f"Processing {len(df)} samples in chunks of {chunk_size}")
        
        result_chunks = []
        
        for i in range(0, len(df), chunk_size):
            chunk = df.iloc[i:i+chunk_size].copy()
            
            # Process chunk
            chunk_features = {}
            
            # Statistical anomalies for chunk
            stat_features = self._extract_statistical_anomalies_optimized(chunk)
            chunk_features.update(stat_features or {})
            
            # Behavioral anomalies for chunk  
            behavioral_features = self._extract_behavioral_anomalies_optimized(chunk)
            chunk_features.update(behavioral_features or {})
            
            # Temporal anomalies for chunk
            temporal_features = self._extract_temporal_anomalies_optimized(chunk)
            chunk_features.update(temporal_features or {})
            
            # Add new features to chunk
            for col_name, col_data in chunk_features.items():
                chunk[col_name] = col_data
                
            result_chunks.append(chunk)
            
            # Force garbage collection between chunks
            gc.collect()
            
        # Combine chunks
        result = pd.concat(result_chunks, ignore_index=True)
        logger.info(f"Chunked processing complete: {len(result.columns) - len(df.columns)} new features")
        
        return result

    def _extract_statistical_anomalies_optimized(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract statistical anomaly indicators with memory optimization"""
        features = {}
        
        # Get numeric columns and limit them
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Skip columns that are likely already engineered features or IDs
        skip_patterns = ['_id', '_index', 'timestamp', '_z_score', '_percentile', '_outlier']
        numeric_cols = [col for col in numeric_cols 
                       if not any(pattern in col.lower() for pattern in skip_patterns)]
        
        # Limit to most important columns based on variance
        if len(numeric_cols) > self.max_features_per_type:
            logger.info(f"Limiting anomaly features from {len(numeric_cols)} to {self.max_features_per_type} columns")
            
            # Calculate variance for each column and select top ones
            variances = []
            for col in numeric_cols:
                try:
                    if df[col].std() > 1e-10:  # Skip near-constant columns
                        variances.append((col, df[col].var()))
                except:
                    continue
                    
            # Sort by variance and take top columns
            variances.sort(key=lambda x: x[1], reverse=True)
            numeric_cols = [col for col, _ in variances[:self.max_features_per_type]]
            
        logger.info(f"Processing anomaly features for {len(numeric_cols)} numeric columns")
        
        # Process each column individually to save memory
        for col in numeric_cols:
            try:
                if col not in df.columns or df[col].std() <= 1e-10:
                    continue
                    
                col_data = df[col].astype('float32')  # Use float32 to save memory
                col_mean = col_data.mean()
                col_std = col_data.std()
                
                # Z-scores (only if std > 0)
                if col_std > 0:
                    z_scores = np.abs((col_data - col_mean) / col_std).astype('float32')
                    features[f'{col}_z_score'] = z_scores
                    features[f'{col}_is_outlier'] = (z_scores > self.z_score_threshold).astype('int8')
                
                # Percentile ranks (memory efficient)
                try:
                    percentiles = col_data.rank(pct=True).astype('float32')
                    features[f'{col}_percentile'] = percentiles
                except:
                    pass  # Skip if ranking fails
                    
            except MemoryError:
                logger.warning(f"Memory error processing column {col}, skipping")
                continue
            except Exception as e:
                logger.debug(f"Error processing column {col}: {e}")
                continue
                
        return features

    def _extract_behavioral_anomalies_optimized(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract behavioral anomaly indicators with memory optimization"""
        features = {}
        
        try:
            # Volume anomalies
            volume_cols = ['flow_bytes/s', 'total_bytes', 'flow_bytes_s']
            for col in volume_cols:
                if col in df.columns:
                    volume = df[col].astype('float32')
                    if volume.std() > 0:
                        volume_mean = volume.mean()
                        volume_std = volume.std()
                        features['volume_z_score'] = np.abs((volume - volume_mean) / volume_std).astype('float32')
                        features['is_high_volume'] = (volume > volume.quantile(0.95)).astype('int8')
                    break
            
            # Rate anomalies  
            rate_cols = ['flow_packets/s', 'packets_per_second', 'flow_packets_s']
            for col in rate_cols:
                if col in df.columns:
                    rate = df[col].astype('float32')
                    if rate.std() > 0:
                        rate_mean = rate.mean()
                        rate_std = rate.std()
                        features['rate_z_score'] = np.abs((rate - rate_mean) / rate_std).astype('float32')
                        features['is_high_rate'] = (rate > rate.quantile(0.95)).astype('int8')
                    break
                    
        except MemoryError:
            logger.warning("Memory error in behavioral anomalies, skipping")
            return {}
        except Exception as e:
            logger.debug(f"Error in behavioral anomalies: {e}")
            return {}
            
        return features

    def _extract_temporal_anomalies_optimized(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Extract temporal anomaly indicators with memory optimization"""
        features = {}
        
        try:
            if 'timestamp' not in df.columns:
                return features
                
            timestamps = pd.to_datetime(df['timestamp'], errors='coerce')
            
            if timestamps.isna().all():
                return features
                
            # Time-of-day anomalies (memory efficient)
            hours = timestamps.dt.hour
            hour_counts = hours.value_counts()
            
            # Use map instead of lambda for better memory usage
            hour_rarity = hours.map(hour_counts).astype('float32')
            features['hour_rarity'] = (1 / (hour_rarity + 1)).astype('float32')
            
            # Day-of-week anomalies
            dow = timestamps.dt.dayofweek  
            dow_counts = dow.value_counts()
            dow_rarity = dow.map(dow_counts).astype('float32')
            features['dow_rarity'] = (1 / (dow_rarity + 1)).astype('float32')
            
        except MemoryError:
            logger.warning("Memory error in temporal anomalies, skipping")
            return {}
        except Exception as e:
            logger.debug(f"Error in temporal anomalies: {e}")
            return {}
            
        return features


class MasterFeatureEngineer:
    """Orchestrates all feature engineering components"""
    def _sanitize_feature_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sanitize feature names to be compatible with LightGBM"""
        df = df.copy()
        
        # Replace problematic characters
        new_columns = {}
        for col in df.columns:
            # Replace special characters with underscores
            new_col = str(col).replace('/', '_').replace('-', '_').replace(' ', '_')
            new_col = new_col.replace('(', '').replace(')', '').replace('[', '').replace(']', '')
            new_col = new_col.replace('{', '').replace('}', '').replace('<', '').replace('>', '')
            new_col = new_col.replace(':', '_').replace(';', '_').replace(',', '_')
            new_col = new_col.replace('"', '').replace("'", '').replace('\\', '_')
            
            # Remove consecutive underscores and leading/trailing underscores
            import re
            new_col = re.sub(r'_+', '_', new_col).strip('_')
            
            # Ensure it starts with letter or underscore (not number)
            if new_col and new_col[0].isdigit():
                new_col = f'f_{new_col}'
            
            new_columns[col] = new_col
        
        df = df.rename(columns=new_columns)
        return df
    
    
    def _log_feature_engineering_summary(self, features: pd.DataFrame, 
                                    y: Optional[pd.Series], 
                                    fit_transformers: bool):
        """Log comprehensive feature engineering summary for model training insights"""
        
        if not fit_transformers:
            return  # Only log during training
        
        try:
            logger.info("=" * 60)
            logger.info("FEATURE ENGINEERING SUMMARY")
            logger.info("=" * 60)
            
            # Feature categories analysis
            feature_cols = [col for col in features.columns if col != 'dataset_source']
            
            attack_features = [col for col in feature_cols if any(
                keyword in col.lower() for keyword in [
                    'flood', 'attack', 'signature', 'amplification', 'burst',
                    'high_', 'extreme_', 'targets_', 'suspicious'
                ]
            )]
            
            behavioral_features = [col for col in feature_cols if any(
                keyword in col.lower() for keyword in [
                    'efficiency', 'asymmetry', 'balance', 'consistency', 'ratio'
                ]
            )]
            
            volume_features = [col for col in feature_cols if any(
                keyword in col.lower() for keyword in [
                    'volume', 'rate', 'bytes', 'packets', 'size'
                ]
            )]
            
            logger.info(f"Feature Engineering Results:")
            logger.info(f"  Total Features: {len(feature_cols)}")
            logger.info(f"  Attack-Specific: {len(attack_features)}")
            logger.info(f"  Behavioral: {len(behavioral_features)}")
            logger.info(f"  Volume/Rate: {len(volume_features)}")
            
            # Feature importance analysis
            if y is not None and len(feature_cols) > 0:
                # Quick correlation analysis with target
                feature_data = features[feature_cols].fillna(0)
                correlations = {}
                
                for col in feature_cols[:20]:  # Analyze top 20 features
                    try:
                        corr = np.corrcoef(feature_data[col], y)[0, 1]
                        if not np.isnan(corr):
                            correlations[col] = abs(corr)
                    except Exception:
                        continue
                
                if correlations:
                    top_corr_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)[:10]
                    logger.info("Top 10 Features by Target Correlation:")
                    for i, (feature, corr) in enumerate(top_corr_features):
                        logger.info(f"  {i+1:2d}. {feature}: {corr:.6f}")
            
            # Data quality insights
            null_percentages = (features[feature_cols].isnull().sum() / len(features) * 100)
            high_null_features = null_percentages[null_percentages > 50].sort_values(ascending=False)
            
            if len(high_null_features) > 0:
                logger.warning(f"Features with >50% null values: {len(high_null_features)}")
                for feat, pct in high_null_features.head(5).items():
                    logger.warning(f"  {feat}: {pct:.1f}% null")
            
            # Memory usage
            memory_mb = features.memory_usage(deep=True).sum() / 1024**2
            logger.info(f"Final feature matrix memory usage: {memory_mb:.1f} MB")
            
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error in feature engineering summary: {e}")
            
        
        
    def prepare_multiclass_labels(self, labels: pd.Series, fit: bool = False) -> pd.Series:
        """Prepare labels for multi-class attack type prediction"""
        
        if fit and not self._is_multiclass_fitted:
            # Create attack type mapping
            self.attack_type_mapping = {
                'benign': 0,
                'ddos': 1,
                'syn': 2, 
                'udp': 3,
                'amplification': 4,
                'volumetric': 5,
                'reconnaissance': 6,
                'dos': 7,
                'bruteforce': 8,
                'infiltration': 9,
                'botnet': 10,
                'application': 11
            }
            
            # Map string labels to attack types
            mapped_labels = []
            for label in labels:
                label_lower = str(label).lower()
                
                if label_lower == 'benign' or label == 0:
                    mapped_labels.append(0)  # Benign
                elif any(attack in label_lower for attack in ['syn', 'tcp']):
                    mapped_labels.append(2)  # SYN attacks
                elif 'udp' in label_lower:
                    mapped_labels.append(3)  # UDP attacks  
                elif any(amp in label_lower for amp in ['amplification', 'drdos', 'ntp', 'dns']):
                    mapped_labels.append(4)  # Amplification
                elif any(vol in label_lower for vol in ['volumetric', 'hulk']):
                    mapped_labels.append(5)  # Volumetric
                elif any(recon in label_lower for recon in ['reconnaissance', 'portscan']):
                    mapped_labels.append(6)  # Reconnaissance
                elif any(dos in label_lower for dos in ['dos', 'slowloris', 'goldeneye']):
                    mapped_labels.append(7)  # DoS
                elif any(brute in label_lower for brute in ['brute', 'patator']):
                    mapped_labels.append(8)  # Brute force
                elif 'infiltration' in label_lower:
                    mapped_labels.append(9)  # Infiltration
                elif any(bot in label_lower for bot in ['bot', 'botnet']):
                    mapped_labels.append(10)  # Botnet
                elif any(app in label_lower for app in ['web', 'sql', 'xss']):
                    mapped_labels.append(11)  # Application attacks
                else:
                    mapped_labels.append(1)  # Generic DDoS
            
            self._is_multiclass_fitted = True
            
            result = pd.Series(mapped_labels, index=labels.index)
            logger.info(f"Multi-class label mapping complete: {result.value_counts().to_dict()}")
            return result
        
        else:
            # Use existing mapping for test data
            if not self._is_multiclass_fitted:
                raise ValueError("Multi-class labels not fitted")
            
            # Apply same mapping logic
            return self.prepare_multiclass_labels(labels, fit=True)
    
    def _attack_aware_feature_selection(self, X: pd.DataFrame, y: pd.Series, fit: bool = False) -> pd.DataFrame:
        """FIXED: Attack-optimized feature selection with preserved critical features"""
        logger.info(f"Attack-aware feature selection: {X.shape}")
        
        # Separate metadata columns
        metadata_cols = ['dataset_source']
        feature_cols = [col for col in X.columns if col not in metadata_cols]
        
        # *** CRITICAL FIX: Preserve attack features before any processing ***
        critical_attack_patterns = [
            'response_efficiency', 'urg_flag_count', 'unidirectional_flow', 
            'targets_dns', 'targets_common_services', 'volume_amplification',
            'flow_asymmetry_ratio', 'high_volume_flow', 'rst_flag_count'
        ]
        
        # Find and preserve critical features
        preserved_features = []
        for pattern in critical_attack_patterns:
            matching_features = [col for col in feature_cols if pattern in col.lower()]
            preserved_features.extend(matching_features)
        
        preserved_features = list(set(preserved_features))  # Remove duplicates
        logger.info(f"Preserving {len(preserved_features)} critical attack features")
        
        # Memory-safe numeric processing
        _downcast_numeric_df(X)
        numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c].dtype)]
        
        # Create safe numeric matrix
        try:
            X_features_arr = _memory_safe_numeric_view(X, numeric_cols, dtype=np.float32)
            X_features = pd.DataFrame(X_features_arr, columns=numeric_cols, index=X.index)
        except Exception as e:
            logger.warning(f"Memory-safe view failed: {e}, using standard approach")
            X_features = X[numeric_cols].astype('float32')
        
        # Sanitize numeric matrix
        X_features = self._sanitize_numeric_matrix(X_features)
        X_features = self._optimize_dtypes(X_features)
        
        if fit:
            # *** TRAINING PHASE: Build optimal feature set ***
            selected_features = []
            
            # 1. Always include preserved critical features
            available_preserved = [col for col in preserved_features if col in X_features.columns]
            selected_features.extend(available_preserved)
            logger.info(f"Included {len(available_preserved)} preserved critical features")
            
            # 2. Select additional features based on importance
            max_total_features = self.config.get('max_features', 300)
            remaining_slots = max_total_features - len(selected_features)
            
            if remaining_slots > 0:
                # Get remaining feature candidates
                remaining_candidates = [col for col in X_features.columns 
                                    if col not in selected_features]
                
                if len(remaining_candidates) > remaining_slots:
                    # Use enhanced DDoS scorer
                    selector = SelectKBest(
                        score_func=enhanced_ddos_feature_scorer, 
                        k=remaining_slots
                    )
                    
                    try:
                        selector.fit(X_features[remaining_candidates], y)
                        selected_indices = selector.get_support(indices=True)
                        additional_features = [remaining_candidates[i] for i in selected_indices]
                        selected_features.extend(additional_features)
                        
                        # Store for importance calculation
                        self.feature_selector = selector
                        self.feature_selector.feature_names_in_ = np.array(remaining_candidates)
                        
                    except Exception as e:
                        logger.warning(f"Feature selection failed: {e}, using all candidates")
                        selected_features.extend(remaining_candidates[:remaining_slots])
                else:
                    selected_features.extend(remaining_candidates)
            
            # Store selected features
            self._fitted_feature_names = selected_features
            self._feature_engineering_complete = True
            
            logger.info(f"Selected {len(selected_features)} total features:")
            logger.info(f"  - Critical preserved: {len(available_preserved)}")
            logger.info(f"  - Additional selected: {len(selected_features) - len(available_preserved)}")
            
        else:
            # *** TEST PHASE: Use previously selected features ***
            if self._fitted_feature_names is None:
                raise ValueError("Feature selection not fitted. Call with fit=True first.")
            
            selected_features = self._fitted_feature_names
            
            # Ensure all required features are present
            missing_features = [col for col in selected_features if col not in X_features.columns]
            if missing_features:
                logger.warning(f"Test data missing {len(missing_features)} features, filling with zeros")
                for col in missing_features:
                    X_features[col] = 0.0
        
        # Get final feature matrix
        final_features = [col for col in selected_features if col in X_features.columns]
        X_selected = X_features[final_features]
        
        # Apply scaling with enhanced safety
        if fit:
            self.scaler = RobustScaler()
            
            # Enhanced safety preprocessing
            X_selected = X_selected.replace([np.inf, -np.inf], np.nan)
            X_selected = X_selected.fillna(X_selected.median())
            X_selected = self._clip_by_quantiles(X_selected, lower_q=0.001, upper_q=0.999)
            
            # Ensure float32 safety
            max_safe = np.finfo(np.float32).max / 1000
            for col in X_selected.columns:
                if X_selected[col].dtype in ['float32', 'float64']:
                    X_selected[col] = X_selected[col].clip(-max_safe, max_safe).astype('float32')
            
            try:
                X_scaled = self.scaler.fit_transform(X_selected)
            except Exception as e:
                logger.error(f"Scaling failed: {e}, using manual standardization")
                X_scaled = self._manual_standardization(X_selected)
                
        else:
            # Transform phase
            X_selected = X_selected.replace([np.inf, -np.inf], np.nan).fillna(0)
            
            max_safe = np.finfo(np.float32).max / 1000
            for col in X_selected.columns:
                if X_selected[col].dtype in ['float32', 'float64']:
                    X_selected[col] = X_selected[col].clip(-max_safe, max_safe).astype('float32')
            
            try:
                X_scaled = self.scaler.transform(X_selected)
            except Exception as e:
                logger.error(f"Transform failed: {e}, using emergency fallback")
                X_scaled = self._emergency_transform_fallback(X_selected)
        
        # Create result dataframe
        result = pd.DataFrame(X_scaled, columns=final_features, index=X.index)
        
        # Add back metadata
        for col in metadata_cols:
            if col in X.columns:
                result[col] = X[col].values
        
        logger.info(f"FIXED Attack-aware feature selection: {len(final_features)} features preserved")
        return result

    def _manual_standardization(self, X: pd.DataFrame) -> np.ndarray:
        """Manual standardization fallback"""
        X_scaled = np.zeros_like(X.values, dtype=np.float32)
        
        for i, col in enumerate(X.columns):
            col_data = X[col].values.astype(np.float32)
            col_mean = np.nanmean(col_data)
            col_std = np.nanstd(col_data)
            
            if col_std > 1e-10:
                X_scaled[:, i] = (col_data - col_mean) / col_std
            else:
                X_scaled[:, i] = 0
        
        return X_scaled

    def _emergency_transform_fallback(self, X: pd.DataFrame) -> np.ndarray:
        """Emergency fallback for transform failures"""
        logger.warning("Using emergency transform fallback - features will not be scaled")
        return X.values.astype(np.float32)
    
    def _optimize_for_gpu_memory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize dataframe for GPU memory constraints"""
        if not self.use_gpu:
            return df
        
        # Convert to float32 to save GPU memory
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].dtype == 'float64':
                df[col] = df[col].astype('float32')
        
        return df

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.use_gpu = config.get('use_gpu', False)
        if self.use_gpu:
            try:
                import torch
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                if torch.cuda.is_available():
                    torch.cuda.set_per_process_memory_fraction(0.7)
                    logger.info(f"Feature engineering will use GPU: {torch.cuda.get_device_name()}")
                else:
                    logger.warning("No GPU available, falling back to CPU")
                    self.use_gpu = False
            except ImportError:
                logger.warning("PyTorch not available, falling back to CPU")
                self.use_gpu = False

        # Initialize components
        self.flow_extractor = NetworkFlowExtractor()
        self.temporal_engineer = TemporalFeatureEngineer(
            window_sizes=self.config.get('temporal_windows', [10, 60, 300])
        )
        logger = logging.getLogger(__name__)
        self.graph_engineer = GraphFeatureEngineer()
        self.geo_enricher = GeoIPEnricher(
            geoip_db_path=config.get('geoip_db_path', ''),
            geolite_blocks_csvs=config.get('geolite_blocks_csvs', []),
            geolite_locations_csvs=config.get('geolite_locations_csvs', []),
            geolite_asn_csv=config.get('geolite_asn_csv', ''),
            ip2location_path=config.get('ip2location_path', ''),
            abstractapi_key=config.get('abstractapi_key', ''),
            ipgeolocation_key=config.get('ipgeolocation_key', ''),
            redis_url=config.get('redis_url', ''),
            geo_cache_shelve_path=config.get('geo_cache_shelve_path', ''),
            geo_api_order=config.get('geo_api_order', []),
        )
        self.anomaly_engineer = AnomalyFeatureEngineer()
        
        # *** CRITICAL ADDITION: Proper feature state tracking ***
        self._fitted_feature_names = None
        self._feature_engineering_complete = False
        self._feature_columns_mapping = {}
        self._baseline_feature_set = None
        self._feature_importance_scores = {}

        # Feature selection with enhanced DDoS scoring
        self.feature_selector = SelectKBest(
            score_func=enhanced_ddos_feature_scorer,
            k=self.config.get('max_features', 300)
        )
        self.scaler = RobustScaler()
        
        # Add label encoding for multi-class attack prediction
        from sklearn.preprocessing import LabelEncoder
        self.label_encoder = LabelEncoder()
        self._is_multiclass_fitted = False
        
    def _ensure_feature_consistency(self, features: pd.DataFrame, 
                                original_features: set, 
                                fit_transformers: bool) -> pd.DataFrame:
        """Ensure consistent feature sets between train/test splits"""
        
        if fit_transformers:
            # Training phase: store the baseline feature set
            self._baseline_feature_set = set(features.columns)
            logger.info(f"Stored baseline feature set: {len(self._baseline_feature_set)} features")
        else:
            # Test phase: ensure consistency with training features
            if self._baseline_feature_set is not None:
                current_features = set(features.columns)
                
                # Find missing and extra features
                missing_features = self._baseline_feature_set - current_features
                extra_features = current_features - self._baseline_feature_set
                
                if missing_features:
                    logger.warning(f"Adding {len(missing_features)} missing features with zero values")
                    for feature in missing_features:
                        if feature != 'dataset_source':  # Skip metadata columns
                            features[feature] = 0.0
                
                if extra_features:
                    logger.info(f"Removing {len(extra_features)} extra features")
                    features = features.drop(columns=list(extra_features), errors='ignore')
                
                # Reorder columns to match training set
                baseline_cols = [col for col in self._baseline_feature_set if col in features.columns]
                other_cols = [col for col in features.columns if col not in baseline_cols]
                features = features[baseline_cols + other_cols]
        
        return features
        
        
    def _extract_protocol_attack_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract protocol-specific attack signature features"""
        features = df.copy()
        
        try:
            # *** PROTOCOL-SPECIFIC ATTACK SIGNATURES ***
            
            # 1. TCP-based Attack Features
            if 'protocol' in features.columns:
                is_tcp = (features['protocol'] == 6).astype('int8')
                
                # TCP SYN Flood Detection
                if 'syn_flag_count' in features.columns and 'ack_flag_count' in features.columns:
                    syn_flags = features['syn_flag_count'].fillna(0)
                    ack_flags = features['ack_flag_count'].fillna(0)
                    
                    # SYN flood signature: many SYNs, few ACKs
                    features['syn_flood_ratio'] = syn_flags / (ack_flags + 1)
                    features['syn_flood_signature'] = (
                        is_tcp & (syn_flags > 0) & (ack_flags == 0)
                    ).astype('int8')
                    features['tcp_half_open'] = (syn_flags > ack_flags).astype('int8')
                
                # TCP RST Flood Detection
                if 'rst_flag_count' in features.columns:
                    rst_flags = features['rst_flag_count'].fillna(0)
                    features['rst_flood_signature'] = (is_tcp & (rst_flags > 2)).astype('int8')
            
            # 2. UDP-based Attack Features
            if 'protocol' in features.columns:
                is_udp = (features['protocol'] == 17).astype('int8')
                
                # UDP flood characteristics
                if 'flow_packets/s' in features.columns or 'flow packets/s' in features.columns:
                    pkt_rate_col = 'flow_packets/s' if 'flow_packets/s' in features.columns else 'flow packets/s'
                    if pkt_rate_col in features.columns:
                        pkt_rate = features[pkt_rate_col].fillna(0)
                        features['udp_flood_signature'] = (
                            is_udp & (pkt_rate > pkt_rate.quantile(0.9))
                        ).astype('int8')
                
                # UDP amplification detection
                if ('total_length_of_fwd_packets' in features.columns and 
                    'total_length_of_bwd_packets' in features.columns):
                    fwd_bytes = features['total_length_of_fwd_packets'].fillna(0)
                    bwd_bytes = features['total_length_of_bwd_packets'].fillna(0)
                    
                    amp_ratio = bwd_bytes / (fwd_bytes + 1)
                    features['udp_amplification_ratio'] = np.clip(amp_ratio, 0, 1000).astype('float32')
                    features['udp_amplification_attack'] = (
                        is_udp & (amp_ratio > 5)
                    ).astype('int8')
            
            # 3. ICMP Attack Features
            if 'protocol' in features.columns:
                is_icmp = (features['protocol'] == 1).astype('int8')
                
                if 'flow_packets/s' in features.columns or 'flow packets/s' in features.columns:
                    pkt_rate_col = 'flow_packets/s' if 'flow_packets/s' in features.columns else 'flow packets/s'
                    if pkt_rate_col in features.columns:
                        pkt_rate = features[pkt_rate_col].fillna(0)
                        features['icmp_flood_signature'] = (
                            is_icmp & (pkt_rate > pkt_rate.quantile(0.8))
                        ).astype('int8')
            
            # 4. Port-based Attack Features
            if 'destination_port' in features.columns:
                dst_port = features['destination_port'].fillna(0)
                
                # Target service identification
                features['targets_web'] = ((dst_port == 80) | (dst_port == 443)).astype('int8')
                features['targets_dns'] = (dst_port == 53).astype('int8')
                features['targets_smtp'] = (dst_port == 25).astype('int8')
                features['targets_ssh'] = (dst_port == 22).astype('int8')
                features['targets_ftp'] = ((dst_port == 20) | (dst_port == 21)).astype('int8')
                features['targets_common_services'] = (
                    (dst_port < 1024) & (dst_port != 0)
                ).astype('int8')
                
                # Multi-target attacks (scanning behavior)
                if len(features) > 1000:
                    port_diversity = dst_port.nunique()
                    total_flows = len(dst_port)
                    features['port_scanning_ratio'] = (port_diversity / total_flows)
            
            # 5. Response Efficiency Features (Critical for attack detection)
            if ('total_fwd_packets' in features.columns and 
                'total_backward_packets' in features.columns):
                fwd_pkts = features['total_fwd_packets'].fillna(0)
                bwd_pkts = features['total_backward_packets'].fillna(0)
                
                # Response efficiency (attacks often have poor efficiency)
                total_pkts = fwd_pkts + bwd_pkts
                response_pkts = np.minimum(fwd_pkts, bwd_pkts)
                features['response_efficiency'] = response_pkts / (total_pkts + 1)
                
                # Communication patterns
                features['bidirectional_flow'] = (bwd_pkts > 0).astype('int8')
                features['communication_balance'] = np.minimum(fwd_pkts, bwd_pkts) / (
                    np.maximum(fwd_pkts, bwd_pkts) + 1
                )
            
            logger.info("Protocol-specific attack features extracted successfully")
            
        except Exception as e:
            logger.error(f"Error in protocol attack feature extraction: {e}")
        
        return features

    def _extract_ddos_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract DDoS-specific volume and rate features"""
        features = df.copy()
        
        try:
            # *** HIGH-IMPACT DDOS FEATURES ***
            
            # 1. Packet Rate Features (Critical for DDoS)
            rate_cols = ['flow_packets/s', 'flow packets/s', 'fwd_packets/s', 'bwd_packets/s']
            for col in rate_cols:
                if col in features.columns:
                    rate_data = features[col].fillna(0)
                    
                    # Rate-based attack indicators
                    features['high_packet_rate'] = (rate_data > rate_data.quantile(0.95)).astype('int8')
                    features['extreme_packet_rate'] = (rate_data > rate_data.quantile(0.99)).astype('int8')
                    features['packet_rate_log'] = np.log1p(rate_data).astype('float32')
                    
                    # Rate consistency (DDoS tools often maintain steady rates)
                    if len(rate_data) > 100:
                        rate_cv = rate_data.std() / (rate_data.mean() + 1e-10)
                        features['packet_rate_consistency'] = (rate_cv < 0.5).astype('int8')
                    break
            
            # 2. Volume Features (Critical for volumetric attacks)
            volume_cols = ['flow_bytes/s', 'flow bytes/s', 'total_bytes']
            for col in volume_cols:
                if col in features.columns:
                    volume_data = features[col].fillna(0)
                    
                    # Volume-based attack indicators
                    volume_95th = volume_data.quantile(0.95)
                    volume_99th = volume_data.quantile(0.99)
                    
                    features['high_volume_flow'] = (volume_data > volume_95th).astype('int8')
                    features['extreme_volume_flow'] = (volume_data > volume_99th).astype('int8')
                    features['volume_log'] = np.log1p(volume_data).astype('float32')
                    
                    # Volume amplification ratio
                    volume_median = volume_data.median()
                    features['volume_amplification'] = np.clip(
                        volume_data / (volume_median + 1), 0, 1000
                    ).astype('float32')
                    break
            
            # 3. Packet Count Features
            if 'total_fwd_packets' in features.columns and 'total_backward_packets' in features.columns:
                fwd_pkts = features['total_fwd_packets'].fillna(0)
                bwd_pkts = features['total_backward_packets'].fillna(0)
                
                total_pkts = fwd_pkts + bwd_pkts
                
                # Packet count indicators
                features['high_packet_count'] = (total_pkts > total_pkts.quantile(0.95)).astype('int8')
                features['packet_count_log'] = np.log1p(total_pkts).astype('float32')
                
                # Asymmetry features (key DDoS indicator)
                asymmetry = fwd_pkts / (bwd_pkts + 1)
                features['flow_asymmetry_ratio'] = np.clip(asymmetry, 0, 1000).astype('float32')
                features['highly_asymmetric_flow'] = (asymmetry > 10).astype('int8')
                features['unidirectional_flow'] = (bwd_pkts == 0).astype('int8')
            
            # 4. Duration-based Features
            if 'flow_duration' in features.columns:
                duration = features['flow_duration'].fillna(0)
                
                # Short duration attacks (common in DDoS)
                duration_median = duration.median()
                features['short_duration_flow'] = (duration < duration_median * 0.1).astype('int8')
                features['duration_log'] = np.log1p(duration).astype('float32')
                
                # Duration efficiency
                if 'total_bytes' in locals() or any(col in features.columns for col in volume_cols):
                    vol_col = next((col for col in volume_cols if col in features.columns), None)
                    if vol_col:
                        efficiency = features[vol_col] / (duration + 1)
                        features['attack_efficiency'] = np.log1p(efficiency).astype('float32')
            
            logger.info("DDoS volume features extracted successfully")
            
        except Exception as e:
            logger.error(f"Error in DDoS volume feature extraction: {e}")
        
        return features

    def _create_emergency_features(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Create minimal emergency features if main pipeline fails"""
        logger.warning("Creating emergency fallback features...")
        
        emergency_features = X.copy()
        
        try:
            # Basic statistical features
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            for col in numeric_cols[:20]:  # Limit to prevent explosion
                if X[col].std() > 1e-10:
                    # Z-score
                    emergency_features[f'{col}_z'] = ((X[col] - X[col].mean()) / X[col].std()).fillna(0)
                    # Binary high indicator
                    emergency_features[f'{col}_high'] = (X[col] > X[col].quantile(0.9)).astype(int)
            
            # Critical attack indicators if possible
            if 'total_fwd_packets' in X.columns and 'total_backward_packets' in X.columns:
                fwd = X['total_fwd_packets'].fillna(0)
                bwd = X['total_backward_packets'].fillna(0)
                emergency_features['response_efficiency'] = np.minimum(fwd, bwd) / (fwd + bwd + 1)
                emergency_features['unidirectional_flow'] = (bwd == 0).astype(int)
                
        except Exception as e:
            logger.error(f"Emergency feature creation failed: {e}")
            # Return original dataframe if even emergency features fail
            return X
        
        logger.info(f"Emergency features created: {len(emergency_features.columns)} total features")
        return emergency_features

    async def engineer_features(self, df: pd.DataFrame,
                                y: Optional[pd.Series] = None,
                                fit_transformers: bool = False) -> pd.DataFrame:
        """FIXED: Enhanced feature engineering pipeline optimized for DDoS attack detection with preserved features"""
        logger.info("Starting DDoS-optimized feature engineering...")
        
        # Store original feature set for consistency tracking
        original_features = set(df.columns)
        features = df.copy()
        
        # *** CRITICAL FIX: Extract attack features FIRST to prevent loss ***
        
        # 1. DDoS Volume and Rate Features (Critical for DDoS detection) - FIRST
        logger.info("Step 1: Extracting critical DDoS volume features...")
        features = self._extract_ddos_volume_features(features)
        logger.info(f"After critical DDoS volume features: {features.shape[1]} columns")
        
        # 2. Protocol-Specific Attack Signatures - SECOND  
        logger.info("Step 2: Extracting protocol attack signatures...")
        features = self._extract_protocol_attack_features(features)
        logger.info(f"After protocol attack features: {features.shape[1]} columns")

        # 3. Flow-level features (enhanced for attack detection) - THIRD
        logger.info("Step 3: Extracting flow features...")
        features = self.flow_extractor.extract_flow_features(features)
        logger.info(f"After flow features: {features.shape[1]} columns")

        # 4. Network behavior anomalies (FIXED to preserve critical features)
        logger.info("Step 4: Extracting anomaly features (with preservation)...")
        features = self.anomaly_engineer.extract_anomaly_features(features)
        logger.info(f"After anomaly features: {features.shape[1]} columns")
        
        # 5. Temporal features (only if timestamp available and dataset not too large)
        if len(features) < 50000:  # Limit for performance
            logger.info("Step 5: Extracting temporal features...")
            features = self.temporal_engineer.extract_temporal_features(features)
            logger.info(f"After temporal features: {features.shape[1]} columns")

        # 6. Geographic enrichment (async, only for smaller datasets)
        if len(features) < 30000:  # Further reduced limit
            logger.info("Step 6: Geographic enrichment...")
            try:
                features = await self.geo_enricher.enrich_with_geo_features(features)
                logger.info(f"After geo features: {features.shape[1]} columns")
            except Exception as e:
                logger.warning(f"Geographic enrichment failed: {e}, continuing without geo features")

        # 7. Graph features (only for very small datasets due to computational cost)
        if len(features) < 10000:  # Very small limit
            logger.info("Step 7: Graph features...")
            try:
                features = self.graph_engineer.extract_graph_features(features)
                logger.info(f"After graph features: {features.shape[1]} columns")
            except Exception as e:
                logger.warning(f"Graph feature extraction failed: {e}, continuing without graph features")

        # *** CRITICAL: Consistent feature handling ***
        features = self._ensure_feature_consistency(features, original_features, fit_transformers)
        
        # 8. Feature selection and scaling with PRESERVED attack-aware scoring
        if y is not None:
            logger.info("Step 8: Attack-aware feature selection with preservation...")
            features = self._attack_aware_feature_selection(features, y, fit_transformers)
            logger.info(f"After feature selection: {features.shape[1]} columns")
        else:
            # Apply previously fitted transformations
            logger.info("Step 8: Applying fitted transformations...")
            features = self._apply_fitted_transformations(features)
            logger.info(f"Applied fitted transformations: {features.shape[1]} columns")
        
        # 9. Final cleanup and validation
        features = self._sanitize_feature_names(features)
        features = self._validate_feature_consistency(features, fit_transformers)
        
        if self.use_gpu:
            features = self._optimize_for_gpu_memory(features)

        logger.info(f"FIXED Feature engineering complete: {features.shape}")
        
        # Log feature engineering summary for model training insights
        self._log_feature_engineering_summary(features, y, fit_transformers)
        
        features.index = df.index
        return features

    # Add this helper method (around line 1600)

    
    def _optimize_dtypes(self, X: pd.DataFrame) -> pd.DataFrame:
        """Optimize data types to save memory (more aggressive & safe)."""
        # Convert float64 -> float32 first (reduces memory immediately)
        float_cols = [c for c in X.columns if X[c].dtype == 'float64']
        for c in float_cols:
            try:
                X[c] = X[c].astype('float32', copy=False)
            except Exception:
                X[c] = pd.to_numeric(X[c], errors='coerce').astype('float32', copy=False)

        # Downcast int64 where feasible
        for col in X.columns:
            if X[col].dtype == 'int64':
                col_min = int(X[col].min(skipna=True)) if not X[col].isnull().all() else 0
                col_max = int(X[col].max(skipna=True)) if not X[col].isnull().all() else 0
                try:
                    if col_min >= -128 and col_max <= 127:
                        X[col] = X[col].astype('int8')
                    elif col_min >= -32768 and col_max <= 32767:
                        X[col] = X[col].astype('int16')
                    elif col_min >= -2147483648 and col_max <= 2147483647:
                        X[col] = X[col].astype('int32')
                except Exception:
                    # fallback: safe to leave as is
                    continue
        return X


    def _validate_feature_consistency(self, features: pd.DataFrame, fit_transformers: bool) -> pd.DataFrame:
        """Validate and ensure feature consistency"""
        
        feature_cols = [col for col in features.columns if col != 'dataset_source']
        # feature_cols = [col for col in features.columns if col != 'dataset_source']
    
    # Emergency infinity check and replacement
        for col in feature_cols:
            if features[col].dtype in ['float32', 'float64']:
                inf_mask = np.isinf(features[col])
                if inf_mask.any():
                    logger.warning(f"Found {inf_mask.sum()} infinity values in column {col}, replacing with safe values")
                    # Replace positive infinity with 99th percentile, negative with 1st percentile
                    finite_values = features[col][~inf_mask]
                    if len(finite_values) > 0:
                        pos_replacement = finite_values.quantile(0.99) if len(finite_values) > 1 else finite_values.iloc[0]
                        neg_replacement = finite_values.quantile(0.01) if len(finite_values) > 1 else finite_values.iloc[0]
                    else:
                        pos_replacement, neg_replacement = 1.0, -1.0
                    
                    features[col] = features[col].replace([np.inf], pos_replacement)
                    features[col] = features[col].replace([-np.inf], neg_replacement)
    
        # Check for infinite or NaN values
        inf_cols = []
        nan_cols = []
        
        for col in feature_cols:
            if features[col].dtype in ['float32', 'float64']:
                if np.isinf(features[col]).any():
                    inf_cols.append(col)
                if features[col].isnull().any():
                    nan_cols.append(col)
        
        if inf_cols:
            logger.warning(f"Replacing infinite values in {len(inf_cols)} columns (using median/clipping)")
            for col in inf_cols:
                try:
                    col_med = features[col].median()
                    features[col] = features[col].replace([np.inf, -np.inf], np.nan)
                    features[col] = features[col].fillna(col_med)
                except Exception:
                    features[col] = features[col].replace([np.inf, -np.inf], 0)

        if nan_cols:
            logger.warning(f"Filling NaN values in {len(nan_cols)} columns (median-impute)")
            for col in nan_cols:
                try:
                    features[col] = features[col].fillna(features[col].median())
                except Exception:
                    features[col] = features[col].fillna(0)

        # Additional clipping to remove single-value catastrophes
        numeric_features = features.select_dtypes(include=[np.number]).columns
        for col in numeric_features:
            try:
                q_low = features[col].quantile(0.001)
                q_high = features[col].quantile(0.999)
                if not (pd.isna(q_low) or pd.isna(q_high)):
                    features[col] = features[col].clip(q_low, q_high)
            except Exception:
                continue
        
        # Log final feature statistics
        if fit_transformers:
            logger.info("Final Feature Statistics:")
            logger.info(f"  Feature matrix shape: {features.shape}")
            logger.info(f"  Memory usage: {features.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
            logger.info(f"  Data types: {features.dtypes.value_counts().to_dict()}")
            
            # Feature value ranges
            numeric_features = features.select_dtypes(include=[np.number]).columns
            if len(numeric_features) > 0:
                feature_ranges = {}
                for col in numeric_features[:10]:  # Log first 10 for brevity
                    col_min = features[col].min()
                    col_max = features[col].max()
                    feature_ranges[col] = f"[{col_min:.3f}, {col_max:.3f}]"
                
                logger.info("Sample Feature Ranges:")
                for feature, range_str in feature_ranges.items():
                    logger.info(f"  {feature}: {range_str}")
        
        return features


    def _apply_fitted_transformations(self, X: pd.DataFrame) -> pd.DataFrame:
        """FIXED: Apply previously fitted transformations to test data with preserved features"""
        
        if not self._feature_engineering_complete:
            raise ValueError("Feature engineering transformations not fitted")
        
        # Ensure we have the required features
        if self._fitted_feature_names is None:
            raise ValueError("No fitted feature names stored")
        
        # Get feature columns (exclude metadata)
        feature_cols = [col for col in X.columns if col != 'dataset_source']
        
        # ***CRITICAL FIX: Don't process all numeric columns - preserve engineered features***
        # Only downcast what we have, don't reconstruct from numeric columns
        _downcast_numeric_df(X)
        
        # Get existing numeric features
        existing_features = []
        for col in feature_cols:
            if col in X.columns:
                existing_features.append(col)
        
        # Work with existing engineered features
        X_features = X[existing_features].copy()
        
        # Ensure all fitted features are present (add missing with zeros)
        missing_features = [col for col in self._fitted_feature_names if col not in X_features.columns]
        if missing_features:
            logger.warning(f"Adding {len(missing_features)} missing features with zero values")
            for feature in missing_features:
                X_features[feature] = 0.0
        
        # Select only the fitted features in the same order
        final_features = [col for col in self._fitted_feature_names if col in X_features.columns or col in missing_features]
        X_selected = X_features.reindex(columns=final_features, fill_value=0.0)
        
        # Final validation before scaling
        X_selected = X_selected.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Ensure all values are in float32 safe range
        max_safe = np.finfo(np.float32).max / 1000
        for col in X_selected.columns:
            if X_selected[col].dtype in ['float32', 'float64']:
                X_selected[col] = X_selected[col].clip(-max_safe, max_safe).astype('float32')
        
        # Apply fitted scaling with error handling
        try:
            X_scaled = self.scaler.transform(X_selected)
        except Exception as e:
            logger.error(f"Scaler transform failed: {e}")
            # Emergency fallback: return unscaled but safe data
            logger.warning("Using unscaled features as fallback")
            X_scaled = X_selected.values.astype('float32')
        
        # Create result dataframe
        result = pd.DataFrame(X_scaled, columns=final_features, index=X.index)
        
        # Add back metadata
        if 'dataset_source' in X.columns:
            result['dataset_source'] = X['dataset_source'].values
        
        return result

    def _clip_by_quantiles(self, df: pd.DataFrame, lower_q=0.001, upper_q=0.999) -> pd.DataFrame:
        """Winsorize/clip extremes column-wise to robust quantiles (keeps data, removes infinities/extremes)."""
        numeric = df.select_dtypes(include=[np.number]).columns
        if len(numeric) == 0:
            return df
        # compute quantiles in a memory-friendly way (column-wise)
        for col in numeric:
            col_series = df[col]
            # skip constant or tiny cols
            if col_series.size == 0:
                continue
            try:
                q_low = col_series.quantile(lower_q)
                q_high = col_series.quantile(upper_q)
                # If quantiles are NaN (all-NaN), skip
                if pd.isna(q_low) or pd.isna(q_high):
                    continue
                # Replace infinities first so quantile works
                col_series = col_series.replace([np.inf, -np.inf], np.nan)
                df[col] = col_series.clip(lower=q_low, upper=q_high)
            except Exception:
                # if something bad happens, fallback to clipping by absolute reasonable bound
                df[col] = df[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        return df

    def _sanitize_numeric_matrix(self, X: pd.DataFrame, fill_strategy: str = 'median') -> pd.DataFrame:
        """
        Replace infs, clip extreme outliers to robust quantiles, then impute NaNs.
        Keeps the data distribution but removes pathological values that break sklearn.
        """
        # 1. Replace +/-inf with NaN first
        X = X.replace([np.inf, -np.inf], np.nan)

        # 2. Clip by quantiles to remove extreme outliers (keeps features)
        X = self._clip_by_quantiles(X, lower_q=0.001, upper_q=0.999)

        # 3. Impute missing values with column median (robust)
        if fill_strategy == 'median':
            # Use a more robust median calculation
            for col in X.columns:
                if X[col].dtype in ['float32', 'float64']:
                    try:
                        col_median = X[col].median()
                        if pd.isna(col_median) or np.isinf(col_median):
                            col_median = 0.0
                        X[col] = X[col].fillna(col_median)
                    except Exception:
                        X[col] = X[col].fillna(0.0)
        else:
            X = X.fillna(0)

        # 4. Final safety check for any remaining infinities
        X = X.replace([np.inf, -np.inf], 0)
        
        # 5. Ensure no values are too large for float32
        for col in X.columns:
            if X[col].dtype in ['float32', 'float64']:
                # Clip to float32 safe range
                max_float32 = np.finfo(np.float32).max
                min_float32 = np.finfo(np.float32).min
                X[col] = X[col].clip(lower=min_float32/10, upper=max_float32/10)

        # 6. Downcast floats to float32 (reduce memory)
        for c in X.columns:
            if pd.api.types.is_float_dtype(X[c].dtype):
                # safe downcast with range check
                try:
                    X[c] = X[c].astype('float32')
                except (ValueError, OverflowError):
                    # If conversion fails, clip and try again
                    max_safe = np.finfo(np.float32).max / 100
                    X[c] = X[c].clip(-max_safe, max_safe).astype('float32')
            elif pd.api.types.is_integer_dtype(X[c].dtype):
                X[c] = pd.to_numeric(X[c], downcast='integer')
        
        return X
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Enhanced feature importance calculation with proper error handling"""
        try:
            if not self._feature_engineering_complete:
                logger.warning("Feature engineering not completed, no importance scores available")
                return {}
            
            importance_dict = {}
            
            # Method 1: Use feature selector scores if available
            if (hasattr(self.feature_selector, 'scores_') and 
                hasattr(self.feature_selector, 'feature_names_in_') and
                self.feature_selector.scores_ is not None):
                
                try:
                    feature_names = self.feature_selector.feature_names_in_
                    scores = self.feature_selector.scores_
                    selected_mask = self.feature_selector.get_support()
                    
                    # Map scores to selected features
                    selected_indices = np.where(selected_mask)[0]
                    selected_features = [feature_names[i] for i in selected_indices]
                    selected_scores = scores[selected_indices]
                    
                    # Normalize scores
                    if np.sum(selected_scores) > 1e-10:
                        normalized_scores = selected_scores / np.sum(selected_scores)
                    else:
                        normalized_scores = np.ones_like(selected_scores) / len(selected_scores)
                    
                    importance_dict = dict(zip(selected_features, normalized_scores))
                    
                    logger.info(f"Feature importance from selector: {len(importance_dict)} features")
                    return importance_dict
                    
                except Exception as e:
                    logger.debug(f"Selector importance extraction failed: {e}")
            
            # Method 2: Use fitted feature names with uniform scores as fallback
            if hasattr(self, '_fitted_feature_names') and self._fitted_feature_names:
                logger.info("Using fitted feature names with correlation-based importance")
                
                # Assign uniform importance to all selected features
                uniform_score = 1.0 / len(self._fitted_feature_names)
                importance_dict = {feature: uniform_score for feature in self._fitted_feature_names}
                
                return importance_dict
            
            logger.warning("No feature importance information available")
            return {}
            
        except Exception as e:
            logger.error(f"Error calculating feature importance: {e}")
            return {}
    
def enhanced_ddos_feature_scorer(X, y):
    """Enhanced scorer specifically optimized for DDoS attack detection"""
    from sklearn.feature_selection import f_classif, mutual_info_classif
    from sklearn.metrics import matthews_corrcoef
    import numpy as np
    
    n_features = X.shape[1]
    scores = np.zeros(n_features)
    
    # Analyze attack characteristics
    attack_ratio = y.mean()
    n_attacks = (y == 1).sum()
    n_benign = (y == 0).sum()
    
    logger.debug(f"Scoring {n_features} features with {attack_ratio:.2%} attack ratio")
    
    for i in range(n_features):
        feature = X[:, i]
        
        # Skip constant or near-constant features
        feature_std = np.std(feature)
        if feature_std < 1e-10:
            scores[i] = 0
            continue
        
        try:
            # Base statistical significance
            f_stat, p_val = f_classif(feature.reshape(-1, 1), y)
            base_score = f_stat[0] if not np.isnan(f_stat[0]) and not np.isinf(f_stat[0]) else 0
            
            # Matthews Correlation Coefficient for binary discrimination
            feature_binary = (feature > np.median(feature)).astype(int)
            mcc = matthews_corrcoef(y, feature_binary)
            mcc_score = abs(mcc) if not np.isnan(mcc) and not np.isinf(mcc) else 0
            
            # *** DDoS-SPECIFIC SCORING BONUSES ***
            ddos_bonus = 0
            
            if n_attacks > 10 and n_benign > 10:  # Ensure sufficient samples
                attack_values = feature[y == 1]
                benign_values = feature[y == 0]
                
                attack_mean = np.mean(attack_values)
                benign_mean = np.mean(benign_values)
                attack_std = np.std(attack_values)
                benign_std = np.std(benign_values)
                
                # Bonus 1: Volume/Rate separation (DDoS typically higher)
                if attack_mean > benign_mean * 1.5:
                    ddos_bonus += 0.5
                elif attack_mean > benign_mean * 3:
                    ddos_bonus += 1.0  # Strong separator
                
                # Bonus 2: Attack consistency vs benign variability
                if attack_std > 0 and benign_std > 0:
                    attack_cv = attack_std / (attack_mean + 1e-10)
                    benign_cv = benign_std / (benign_mean + 1e-10)
                    
                    # DDoS often shows more consistent patterns
                    if attack_cv < benign_cv * 0.8:
                        ddos_bonus += 0.3
                
                # Bonus 3: Extreme value detection (DDoS outliers)
                feature_99th = np.percentile(feature, 99)
                feature_95th = np.percentile(feature, 95)
                
                attack_extreme_ratio = np.mean(attack_values > feature_95th)
                benign_extreme_ratio = np.mean(benign_values > feature_95th)
                
                if attack_extreme_ratio > benign_extreme_ratio * 2:
                    ddos_bonus += 0.4
                
                # Bonus 4: Binary separation quality
                try:
                    from sklearn.metrics import roc_auc_score
                    auc_score = roc_auc_score(y, feature)
                    if auc_score > 0.7:
                        ddos_bonus += (auc_score - 0.7) * 2  # Extra bonus for good separators
                except Exception:
                    pass
            
            # Combine all scores with DDoS weighting
            combined_score = (
                0.3 * base_score +           # Statistical significance
                0.3 * mcc_score * 100 +      # Binary discrimination
                0.4 * ddos_bonus * 100       # DDoS-specific bonuses
            )
            
            scores[i] = max(0, combined_score)  # Ensure non-negative
            
        except Exception as e:
            logger.debug(f"Error scoring feature {i}: {e}")
            scores[i] = 0
    
    # Return scores and dummy p-values
    return scores, np.ones(n_features)

# Usage example (async)
if __name__ == "__main__":
    # Example usage
    config = {
    # MMDB paths
    'geoip_db_path': r"C:\Users\swapn\Downloads\GeoLite2-City_20250822\GeoLite2-City_20250822\GeoLite2-City.mmdb",

    # GeoLite2 CSV blocks (IPv4 + IPv6)
    'geolite_blocks_csvs': [
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Blocks-IPv4.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Blocks-IPv6.csv"
    ],

    # Locations CSVs (many language variants you provided)
    'geolite_locations_csvs': [
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-en.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-ru.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-pt-BR.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-zh-CN.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-de.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-es.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-fr.csv",
        r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-City-CSV_20250822\GeoLite2-City-CSV_20250822\GeoLite2-City-Locations-ja.csv",
    ],

    # ASN CSVs you provided
    'geolite_asn_csv': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\GeoLite2-ASN-CSV_20250823\GeoLite2-ASN-CSV_20250823\GeoLite2-ASN-Blocks-IPv4.csv",
    # (you also have IPv6 ASN CSV path if needed)
    # IP2Location / IP2PROXY BINs (optional)
    'ip2location_path': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\IP2LOCATION-LITE-DB11.IPV6.BIN\IP2LOCATION-LITE-DB11.IPV6.BIN",
    # Proxy / IP2Proxy path (optional)
    'ip2proxy_path': r"C:\Users\swapn\CPP Dev\ddos-attack-map-ADV\backend\MachineLearning\src\data\IP2PROXY-LITE-PX12.BIN\IP2PROXY-LITE-PX12.BIN",

    # API keys
    'abstractapi_key': 'dd1e5f27071a4883b8d0b8c7bf4cc816',
    'ipgeolocation_key': '34708d4674f24843ad540affdd8505de',

    # caching
    # Use Redis URL if you want persistent central cache (recommended for multi-process)
    # Example: "redis://localhost:6379/0"
    'redis_url': None,  # set to a Redis URL to enable Redis caching

    # fallback local persistent cache path (shelve)
    'geo_cache_shelve_path': r"C:\Users\swapn\Downloads\geo_cache.db",

    # API order and caps
    'geo_api_order': ['abstractapi', 'ipgeolocation'],
}


    engineer = MasterFeatureEngineer(config)

    # Mock data for testing
    n_samples = 200
    mock_data = pd.DataFrame({
        'flow_bytes/s': np.random.exponential(1000, n_samples),
        'flow_packets/s': np.random.exponential(100, n_samples),
        'total_fwd_packets': np.random.poisson(50, n_samples),
        'total_backward_packets': np.random.poisson(30, n_samples),
        'source_ip': [f"192.0.2.{i % 255}" for i in range(n_samples)],
        'destination_ip': [f"198.51.100.{i % 255}" for i in range(n_samples)],
        'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='1s')
    })

    mock_labels = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])

    async def test_features():
        features = await engineer.engineer_features(mock_data, pd.Series(mock_labels), fit_transformers=True)
        print(f"Engineered features shape: {features.shape}")
        try:
            print(f"Feature importance: {engineer.get_feature_importance()}")
        except Exception:
            pass

        # cleanup geo enricher resources
        engineer.geo_enricher.close()

    asyncio.run(test_features())