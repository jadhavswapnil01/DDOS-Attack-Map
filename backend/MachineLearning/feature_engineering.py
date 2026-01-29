"""
Feature Engineering for DDoS Attack Detection - FIXED VERSION
Extracts meaningful features from raw attack events with proper None handling
"""

import asyncio
import logging
import math
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd
from collections import Counter
import random
import uuid
import types

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Feature engineering focused on behavioral patterns without leakage"""
    
    def __init__(self):
        self.feature_cache = {}
        self.time_windows = {}
        self.baseline_stats = {}
        
        # Port categories for legitimate feature engineering
        self.web_ports = {80, 443, 8080, 8443}
        self.mail_ports = {25, 587, 993, 995, 143, 110}
        self.dns_ports = {53}
        self.ssh_ftp_ports = {22, 21, 20}
        self.database_ports = {1433, 1521, 3306, 5432, 27017}
        self.remote_access_ports = {3389, 5900, 5901}
        
    def _safe_float(self, value, default: float = 0.0) -> float:
        """Safely convert value to float, handling None and other issues"""
        if value is None:
            return default
        try:
            if isinstance(value, (int, float)):
                return float(value)
            elif isinstance(value, str):
                # Handle empty strings
                if value.strip() == '':
                    return default
                return float(value)
            else:
                return default
        except (ValueError, TypeError, AttributeError):
            return default

    def _safe_getattr_float(self, event, attr_name: str, default: float = 0.0) -> float:
        """Safely get attribute and convert to float with comprehensive error handling"""
        try:
            # First try to get the attribute
            value = getattr(event, attr_name, None)
            
            # If None or missing, return default
            if value is None:
                return default
                
            # Convert to float safely
            return self._safe_float(value, default)
            
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(f"Safe getattr failed for {attr_name}: {e}")
            return default
        
    def extract_features_batch(self, events: List) -> pd.DataFrame:
        """Extract features without data leakage - FIXED VERSION"""
        feature_rows = []
        
        for event in events:
            try:
                features = {}
                
                # Validate event first
                if not self._validate_event(event):
                    logger.warning(f"Invalid event structure: {getattr(event, 'id', 'unknown')}")
                    continue
                
                # Core behavioral features (no leakage)
                features.update(self._extract_volume_patterns(event))
                features.update(self._extract_packet_characteristics(event))
                features.update(self._extract_timing_patterns(event))
                features.update(self._extract_network_behavior(event))
                features.update(self._extract_geographic_patterns(event))
                features.update(self._extract_protocol_patterns(event))
                features.update(self._extract_session_patterns(event))
                
                features['event_id'] = getattr(event, 'id', str(uuid.uuid4()))
                feature_rows.append(features)
                
            except Exception as e:
                logger.warning(f"Failed to extract features for event: {e}")
                # Create minimal feature row to avoid breaking the batch
                fallback_features = self._create_fallback_features()
                fallback_features['event_id'] = getattr(event, 'id', str(uuid.uuid4()))
                feature_rows.append(fallback_features)
        
        if not feature_rows:
            logger.error("No valid features extracted from events")
            return pd.DataFrame()
        
        df = pd.DataFrame(feature_rows)
        
        # Fill NaN values more comprehensively
        for column in df.columns:
            if column == 'event_id':
                continue
            if df[column].dtype in ['object']:
                df[column] = df[column].fillna('')
            else:
                df[column] = df[column].fillna(0.0)
        
        return df
    
    def _validate_event(self, event) -> bool:
        """Validate event has minimum required structure"""
        try:
            # Check if event has basic attributes
            return hasattr(event, '__dict__') or hasattr(event, '__getattribute__')
        except:
            return False
    
    def _create_fallback_features(self) -> Dict[str, float]:
        """Create minimal feature set with default values"""
        return {
            'volume_rps': 0.0,
            'volume_bps': 0.0,
            'duration': 0.0,
            'packet_count': 0.0,
            'bytes_per_request': 0.0,
            'requests_per_second_log': 0.0,
            'volume_sustainability': 0.0,
            'volume_burst_ratio': 0.0,
            'rps_vs_web_ratio': 0.0,
            'rps_vs_api_ratio': 0.0,
            'bandwidth_category': 1.0,
            'packet_size_avg': 0.0,
            'packet_size_std': 0.0,
            'is_small_packets': 0.0,
            'is_medium_packets': 0.0,
            'is_large_packets': 0.0,
            'packet_size_cv': 0.0,
            'packet_uniformity': 0.0,
            'traffic_efficiency': 0.0,
            'duration_log': 0.0,
            'duration_category': 1.0,
            'hour_sin': 0.0,
            'hour_cos': 1.0,
            'day_sin': 0.0,
            'day_cos': 1.0,
            'is_business_hours': 0.0,
            'is_night_time': 0.0,
            'is_weekend': 0.0,
            'session_length_avg': 0.0,
            'request_timing_regularity': 0.0,
            'is_tcp': 1.0,
            'is_udp': 0.0,
            'is_icmp': 0.0,
            'src_port_category': 2.0,
            'dst_port_category': 1.0,
            'high_src_port': 0.0,
            'ephemeral_src_port': 1.0,
            'targets_web_service': 1.0,
            'targets_mail_service': 0.0,
            'targets_dns_service': 0.0,
            'targets_db_service': 0.0,
            'connection_pattern': 0.0,
            'geo_distance': 0.0,
            'geo_distance_log': 0.0,
            'is_same_country': 1.0,
            'is_intercontinental': 0.0,
            'is_regional': 1.0,
            'src_lat_norm': 0.0,
            'src_lon_norm': 0.0,
            'dst_lat_norm': 0.0,
            'dst_lon_norm': 0.0,
            'same_coordinates': 0.0,
            'tcp_web_consistency': 0.0,
            'tcp_mail_consistency': 0.0,
            'udp_dns_consistency': 0.0,
            'udp_unusual_port': 0.0,
            'tcp_size_normal': 0.0,
            'udp_size_pattern': 1.0,
            'protocol_anomaly_score': 0.0,
            'request_interval_std': 0.0,
            'timing_regularity': 1.0,
            'session_efficiency': 0.0,
            'activity_intensity': 0.0,
            'activity_concentration': 0.0,
            'path_entropy': 0.0,
            'user_agent_diversity': 1.0,
            'header_anomaly_score': 0.0,
            'low_ua_diversity': 1.0,
            'high_path_entropy': 0.0,
            'moderate_header_anomaly': 0.0
        }
    
    def _extract_volume_patterns(self, event) -> Dict[str, float]:
        """Extract volume-based behavioral patterns - FIXED"""
        features = {}
        
        try:
            # Use safe attribute access with proper defaults
            rps = self._safe_getattr_float(event, 'volume_rps', 0.0)
            bps = self._safe_getattr_float(event, 'volume_bps', 0.0)
            duration = max(0.1, self._safe_getattr_float(event, 'duration', 1.0))  # Prevent division by zero
            packet_count = self._safe_getattr_float(event, 'packet_count', 0.0)
            
            features['volume_rps'] = rps
            features['volume_bps'] = bps
            features['duration'] = duration
            features['packet_count'] = packet_count
            
            # Behavioral patterns with safe calculations
            if rps > 0:
                features['bytes_per_request'] = bps / rps
                features['requests_per_second_log'] = math.log10(rps + 1)
            else:
                features['bytes_per_request'] = 0.0
                features['requests_per_second_log'] = 0.0
            
            # Volume sustainability (high volume over time)
            features['volume_sustainability'] = rps * duration
            features['volume_burst_ratio'] = rps / max(duration, 1)
            
            # Volume anomaly indicators (compared to typical web traffic)
            typical_web_rps = 50
            typical_api_rps = 200
            
            features['rps_vs_web_ratio'] = rps / typical_web_rps if typical_web_rps > 0 else 0.0
            features['rps_vs_api_ratio'] = rps / typical_api_rps if typical_api_rps > 0 else 0.0
            
            # Bandwidth intensity categories
            if bps < 1000:
                features['bandwidth_category'] = 1.0  # Very low
            elif bps < 100000:
                features['bandwidth_category'] = 2.0  # Low
            elif bps < 10000000:
                features['bandwidth_category'] = 3.0  # Medium
            else:
                features['bandwidth_category'] = 4.0  # High
            
        except Exception as e:
            logger.debug(f"Error in volume patterns: {e}")
            # Return safe defaults
            features.update({
                'volume_rps': 0.0, 'volume_bps': 0.0, 'duration': 1.0, 'packet_count': 0.0,
                'bytes_per_request': 0.0, 'requests_per_second_log': 0.0,
                'volume_sustainability': 0.0, 'volume_burst_ratio': 0.0,
                'rps_vs_web_ratio': 0.0, 'rps_vs_api_ratio': 0.0, 'bandwidth_category': 1.0
            })
        
        return features
    
    def _extract_packet_characteristics(self, event) -> Dict[str, float]:
        """Extract packet-level behavioral features - FIXED"""
        features = {}
        
        try:
            packet_size_avg = self._safe_getattr_float(event, 'packet_size_avg', 0.0)
            packet_size_std = self._safe_getattr_float(event, 'packet_size_std', 0.0)
            
            features['packet_size_avg'] = packet_size_avg
            features['packet_size_std'] = packet_size_std
            
            # Packet size patterns
            features['is_small_packets'] = 1.0 if packet_size_avg < 100 else 0.0
            features['is_medium_packets'] = 1.0 if 100 <= packet_size_avg <= 1000 else 0.0
            features['is_large_packets'] = 1.0 if packet_size_avg > 1000 else 0.0
            
            # Packet size variability
            if packet_size_avg > 0:
                features['packet_size_cv'] = packet_size_std / packet_size_avg
            else:
                features['packet_size_cv'] = 0.0
            
            # Packet size uniformity (attacks often have very uniform packet sizes)
            features['packet_uniformity'] = 1.0 if packet_size_std < (packet_size_avg * 0.1) else 0.0
            
            # Size-volume relationship
            rps = self._safe_getattr_float(event, 'volume_rps', 0.0)
            if rps > 0 and packet_size_avg > 0:
                # Efficiency ratio
                features['traffic_efficiency'] = (rps * packet_size_avg) / (rps + packet_size_avg)
            else:
                features['traffic_efficiency'] = 0.0
            
        except Exception as e:
            logger.debug(f"Error in packet characteristics: {e}")
            features.update({
                'packet_size_avg': 0.0, 'packet_size_std': 0.0,
                'is_small_packets': 0.0, 'is_medium_packets': 0.0, 'is_large_packets': 0.0,
                'packet_size_cv': 0.0, 'packet_uniformity': 0.0, 'traffic_efficiency': 0.0
            })
        
        return features
    
    def _extract_timing_patterns(self, event) -> Dict[str, float]:
        """Extract timing-based behavioral patterns - FIXED"""
        features = {}
        
        try:
            duration = self._safe_getattr_float(event, 'duration', 0.0)
            
            # Get timestamp safely
            timestamp = getattr(event, 'timestamp', None)
            if timestamp is None:
                timestamp = datetime.utcnow()
            elif isinstance(timestamp, str):
                try:
                    timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                except:
                    timestamp = datetime.utcnow()
            
            # Duration patterns
            features['duration'] = duration
            features['duration_log'] = math.log10(duration + 1)
            
            # Duration categories
            if duration < 60:
                features['duration_category'] = 1.0  # Short burst
            elif duration < 600:
                features['duration_category'] = 2.0  # Medium
            elif duration < 3600:
                features['duration_category'] = 3.0  # Long
            else:
                features['duration_category'] = 4.0  # Very long
            
            # Time of day patterns (attacks often happen at specific times)
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            
            # Cyclical encoding for time
            features['hour_sin'] = math.sin(2 * math.pi * hour / 24)
            features['hour_cos'] = math.cos(2 * math.pi * hour / 24)
            features['day_sin'] = math.sin(2 * math.pi * day_of_week / 7)
            features['day_cos'] = math.cos(2 * math.pi * day_of_week / 7)
            
            # Business patterns
            features['is_business_hours'] = 1.0 if 9 <= hour <= 17 and day_of_week < 5 else 0.0
            features['is_night_time'] = 1.0 if hour < 6 or hour > 22 else 0.0
            features['is_weekend'] = 1.0 if day_of_week >= 5 else 0.0
            
            # Session timing patterns
            session_length = self._safe_getattr_float(event, 'session_length_avg', 0.0)
            features['session_length_avg'] = session_length
            
            # Request timing regularity
            request_interval_std = self._safe_getattr_float(event, 'request_interval_std', 0.0)
            features['request_timing_regularity'] = 1.0 / (1.0 + request_interval_std)
            
        except Exception as e:
            logger.debug(f"Error in timing patterns: {e}")
            features.update({
                'duration': 0.0, 'duration_log': 0.0, 'duration_category': 1.0,
                'hour_sin': 0.0, 'hour_cos': 1.0, 'day_sin': 0.0, 'day_cos': 1.0,
                'is_business_hours': 0.0, 'is_night_time': 0.0, 'is_weekend': 0.0,
                'session_length_avg': 0.0, 'request_timing_regularity': 1.0
            })
        
        return features
    
    def _extract_network_behavior(self, event) -> Dict[str, float]:
        """Extract network-level behavioral patterns - FIXED"""
        features = {}
        
        try:
            # Protocol patterns
            protocol = getattr(event, 'protocol', 'tcp')
            if protocol is None:
                protocol = 'tcp'
            protocol = str(protocol).lower()
            
            features['is_tcp'] = 1.0 if protocol == 'tcp' else 0.0
            features['is_udp'] = 1.0 if protocol == 'udp' else 0.0
            features['is_icmp'] = 1.0 if protocol == 'icmp' else 0.0
            
            # Port behavior patterns
            src_port = int(self._safe_getattr_float(event, 'src_port', 0))
            dst_port = int(self._safe_getattr_float(event, 'dst_port', 80))
            
            features['src_port_category'] = self._categorize_port(src_port)
            features['dst_port_category'] = self._categorize_port(dst_port)
            
            # Port scanning indicators (behavioral)
            features['high_src_port'] = 1.0 if src_port > 50000 else 0.0
            features['ephemeral_src_port'] = 1.0 if src_port > 1024 else 0.0
            
            # Service type based on destination port
            features['targets_web_service'] = 1.0 if dst_port in self.web_ports else 0.0
            features['targets_mail_service'] = 1.0 if dst_port in self.mail_ports else 0.0
            features['targets_dns_service'] = 1.0 if dst_port in self.dns_ports else 0.0
            features['targets_db_service'] = 1.0 if dst_port in self.database_ports else 0.0
            
            # Connection patterns
            connection_pattern = self._safe_getattr_float(event, 'connection_pattern', 0.0)
            features['connection_pattern'] = connection_pattern
            
        except Exception as e:
            logger.debug(f"Error in network behavior: {e}")
            features.update({
                'is_tcp': 1.0, 'is_udp': 0.0, 'is_icmp': 0.0,
                'src_port_category': 2.0, 'dst_port_category': 1.0,
                'high_src_port': 0.0, 'ephemeral_src_port': 1.0,
                'targets_web_service': 1.0, 'targets_mail_service': 0.0,
                'targets_dns_service': 0.0, 'targets_db_service': 0.0,
                'connection_pattern': 0.0
            })
        
        return features
    
    def _extract_geographic_patterns(self, event) -> Dict[str, float]:
        """Extract geographic behavioral patterns without bias - FIXED"""
        features = {}
        
        try:
            # Geographic information
            src_country = getattr(event, 'src_country_code', 'XX')
            dst_country = getattr(event, 'dst_country_code', 'XX')
            geo_distance = self._safe_getattr_float(event, 'geo_distance', 0.0)
            
            if src_country is None:
                src_country = 'XX'
            if dst_country is None:
                dst_country = 'XX'
            
            features['geo_distance'] = geo_distance
            features['geo_distance_log'] = math.log10(geo_distance + 1)
            
            # Geographic patterns (behavioral, not country-specific)
            features['is_same_country'] = 1.0 if src_country == dst_country else 0.0
            features['is_intercontinental'] = 1.0 if geo_distance > 8000 else 0.0  # > 8000km
            features['is_regional'] = 1.0 if geo_distance < 1000 else 0.0  # < 1000km
            
            # Coordinate patterns (normalized)
            src_lat = self._safe_getattr_float(event, 'src_lat', 0.0)
            src_lon = self._safe_getattr_float(event, 'src_lon', 0.0)
            dst_lat = self._safe_getattr_float(event, 'dst_lat', 0.0)
            dst_lon = self._safe_getattr_float(event, 'dst_lon', 0.0)
            
            features['src_lat_norm'] = src_lat / 90.0 if abs(src_lat) <= 90 else 0.0
            features['src_lon_norm'] = src_lon / 180.0 if abs(src_lon) <= 180 else 0.0
            features['dst_lat_norm'] = dst_lat / 90.0 if abs(dst_lat) <= 90 else 0.0
            features['dst_lon_norm'] = dst_lon / 180.0 if abs(dst_lon) <= 180 else 0.0
            
            # Geographic diversity (same coordinates might indicate bot behavior)
            coord_precision = 1  # Round to 1 decimal place
            src_coord_rounded = (round(src_lat, coord_precision), round(src_lon, coord_precision))
            dst_coord_rounded = (round(dst_lat, coord_precision), round(dst_lon, coord_precision))
            features['same_coordinates'] = 1.0 if src_coord_rounded == dst_coord_rounded else 0.0
            
        except Exception as e:
            logger.debug(f"Error in geographic patterns: {e}")
            features.update({
                'geo_distance': 0.0, 'geo_distance_log': 0.0,
                'is_same_country': 1.0, 'is_intercontinental': 0.0, 'is_regional': 1.0,
                'src_lat_norm': 0.0, 'src_lon_norm': 0.0,
                'dst_lat_norm': 0.0, 'dst_lon_norm': 0.0,
                'same_coordinates': 0.0
            })
        
        return features
    
    def _extract_protocol_patterns(self, event) -> Dict[str, float]:
        """Extract protocol-specific behavioral patterns - FIXED"""
        features = {}
        
        try:
            protocol = getattr(event, 'protocol', 'tcp')
            if protocol is None:
                protocol = 'tcp'
            protocol = str(protocol).lower()
            
            dst_port = int(self._safe_getattr_float(event, 'dst_port', 80))
            packet_size_avg = self._safe_getattr_float(event, 'packet_size_avg', 0.0)
            
            # Initialize all features
            features['tcp_web_consistency'] = 0.0
            features['tcp_mail_consistency'] = 0.0
            features['udp_dns_consistency'] = 0.0
            features['udp_unusual_port'] = 0.0
            features['tcp_size_normal'] = 0.0
            features['udp_size_pattern'] = 1.0
            
            # Protocol-port consistency
            if protocol == 'tcp':
                features['tcp_web_consistency'] = 1.0 if dst_port in {80, 443, 8080, 8443} else 0.0
                features['tcp_mail_consistency'] = 1.0 if dst_port in {25, 587, 993, 995} else 0.0
                features['tcp_size_normal'] = 1.0 if packet_size_avg >= 100 else 0.0
                
            elif protocol == 'udp':
                features['udp_dns_consistency'] = 1.0 if dst_port == 53 else 0.0
                features['udp_unusual_port'] = 1.0 if dst_port not in {53, 67, 68, 123, 161} else 0.0
                # UDP size pattern
                if packet_size_avg < 100:
                    features['udp_size_pattern'] = 2.0
                elif packet_size_avg > 1000:
                    features['udp_size_pattern'] = 1.0
                else:
                    features['udp_size_pattern'] = 3.0
            
            # Protocol anomalies
            features['protocol_anomaly_score'] = 0.0
            
            # Small TCP packets might indicate SYN flood
            if protocol == 'tcp' and packet_size_avg < 80:
                features['protocol_anomaly_score'] += 0.5
            
            # Large UDP packets to unusual ports might indicate amplification
            if protocol == 'udp' and packet_size_avg > 1000 and dst_port not in {53, 123, 161}:
                features['protocol_anomaly_score'] += 0.3
            
            # Ensure anomaly score doesn't exceed 1.0
            features['protocol_anomaly_score'] = min(1.0, features['protocol_anomaly_score'])
            
        except Exception as e:
            logger.debug(f"Error in protocol patterns: {e}")
            features.update({
                'tcp_web_consistency': 0.0, 'tcp_mail_consistency': 0.0,
                'udp_dns_consistency': 0.0, 'udp_unusual_port': 0.0,
                'tcp_size_normal': 0.0, 'udp_size_pattern': 1.0,
                'protocol_anomaly_score': 0.0
            })
        
        return features
    
    def _extract_session_patterns(self, event) -> Dict[str, float]:
        """Extract session and behavioral patterns - FIXED"""
        features = {}
        
        try:
            # Session characteristics
            session_length = self._safe_getattr_float(event, 'session_length_avg', 0.0)
            request_interval_std = self._safe_getattr_float(event, 'request_interval_std', 0.0)
            
            features['session_length_avg'] = session_length
            features['request_interval_std'] = request_interval_std
            
            # Behavioral patterns
            rps = self._safe_getattr_float(event, 'volume_rps', 0.0)
            duration = max(0.1, self._safe_getattr_float(event, 'duration', 1.0))
            
            # Request pattern regularity
            features['timing_regularity'] = 1.0 / (1.0 + request_interval_std)
            
            # Session efficiency (requests per session duration)
            if session_length > 0:
                features['session_efficiency'] = rps / session_length
            else:
                features['session_efficiency'] = 0.0
            
            # Sustained activity patterns
            features['activity_intensity'] = rps * duration
            features['activity_concentration'] = rps / duration
            
            # Content patterns (without using obvious attack indicators)
            path_entropy = self._safe_getattr_float(event, 'path_entropy', 0.0)
            user_agent_diversity = self._safe_getattr_float(event, 'user_agent_diversity', 1.0)
            header_anomaly_score = self._safe_getattr_float(event, 'header_anomaly_score', 0.0)
            
            features['path_entropy'] = path_entropy
            features['user_agent_diversity'] = user_agent_diversity
            features['header_anomaly_score'] = header_anomaly_score
            
            # Behavioral anomaly indicators
            features['low_ua_diversity'] = 1.0 if user_agent_diversity < 3 else 0.0
            features['high_path_entropy'] = 1.0 if path_entropy > 4.0 else 0.0
            features['moderate_header_anomaly'] = 1.0 if 0.3 < header_anomaly_score < 0.7 else 0.0
            
        except Exception as e:
            logger.debug(f"Error in session patterns: {e}")
            features.update({
                'session_length_avg': 0.0, 'request_interval_std': 0.0,
                'timing_regularity': 1.0, 'session_efficiency': 0.0,
                'activity_intensity': 0.0, 'activity_concentration': 0.0,
                'path_entropy': 0.0, 'user_agent_diversity': 1.0,
                'header_anomaly_score': 0.0, 'low_ua_diversity': 1.0,
                'high_path_entropy': 0.0, 'moderate_header_anomaly': 0.0
            })
        
        return features
    
    def _categorize_port(self, port: int) -> float:
        """Categorize port without bias"""
        try:
            port = int(port)
            if port == 0:
                return 0.0  # Unknown
            elif port < 1024:
                return 1.0  # System/well-known ports
            elif port < 49152:
                return 2.0  # Registered ports
            else:
                return 3.0  # Dynamic/private ports
        except (ValueError, TypeError):
            return 0.0  # Unknown
    
    def get_feature_names(self) -> List[str]:
        """Get all feature names from improved feature set"""
        # Return the feature names from our fallback features (which includes all features)
        fallback_features = self._create_fallback_features()
        return list(fallback_features.keys())
    
    
class RealisticDDoSDataGenerator:
    """Generate more realistic DDoS attack data without obvious leakage"""
    
    def __init__(self, feature_engineer):
        self.feature_engineer = feature_engineer
        
        # More realistic attack type probabilities
        self.attack_types = {
            'volumetric': 0.30,
            'protocol': 0.25,
            'application': 0.20,
            'reflection': 0.15,
            'amplification': 0.10
        }
        
        # Country probabilities (less extreme bias)
        self.country_probs = {
            'US': 0.12, 'CN': 0.15, 'RU': 0.12, 'DE': 0.10, 'GB': 0.08,
            'JP': 0.08, 'FR': 0.08, 'IN': 0.10, 'BR': 0.08, 'KR': 0.06,
            'NL': 0.03
        }
        
        # Realistic base traffic patterns
        self.legitimate_patterns = {
            'web_browsing': {'rps_range': (1, 50), 'size_range': (500, 1500), 'duration_range': (30, 300)},
            'api_calls': {'rps_range': (10, 200), 'size_range': (200, 800), 'duration_range': (5, 120)},
            'file_download': {'rps_range': (1, 10), 'size_range': (1000, 1500), 'duration_range': (60, 1800)},
            'video_streaming': {'rps_range': (5, 30), 'size_range': (1200, 1500), 'duration_range': (300, 3600)},
            'bulk_transfer': {'rps_range': (20, 100), 'size_range': (1400, 1500), 'duration_range': (120, 1800)}
        }
    
    
    def generate_dataset_FIXED(self, n_samples: int = 100000, attack_ratio: float = 0.3) -> Tuple:
        """FIXED: Generate realistic dataset with much better overlap"""
        logger.info(f"Generating IMPROVED realistic training data ({n_samples:,} samples)...")
        
        events = []
        labels = []
        
        n_attacks = int(n_samples * attack_ratio)
        n_benign = n_samples - n_attacks
        
        # Generate attack events with MUCH more realistic characteristics
        for i in range(n_attacks):
            event = self._generate_realistic_attack_IMPROVED()  # Use improved version
            events.append(event)
            labels.append(1)
        
        # Generate benign events with some high-volume legitimate traffic
        for i in range(n_benign):
            event = self._generate_realistic_benign_IMPROVED()  # Use improved version
            events.append(event)
            labels.append(0)
        
        # Extract features
        features_df = self.feature_engineer.extract_features_batch(events)
        if 'event_id' in features_df.columns:
            features_df = features_df.drop('event_id', axis=1)
        
        # Ensure consistent ordering
        feature_names = sorted(features_df.columns)
        features_df = features_df[feature_names]
        
        # Add additional noise to make classification harder
        numeric_columns = features_df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            col_std = features_df[col].std()
            if col_std > 0:
                noise = np.random.normal(0, col_std * 0.1, size=len(features_df))
                features_df[col] += noise
        
        logger.info(f"Generated {len(features_df):,} samples with {len(features_df.columns)} features")
        logger.info("Applied improvements:")
        logger.info("  - Increased overlap between attack/benign distributions")
        logger.info("  - Added realistic high-volume legitimate traffic")
        logger.info("  - Applied additional noise for robustness")
        logger.info("  - Reduced maximum attack volumes to realistic levels")
        
        return features_df, labels   
    def _generate_realistic_attack_IMPROVED(self):
        """IMPROVED: Generate attack with MUCH MORE overlapping characteristics"""
        event = types.SimpleNamespace()
        
        event.id = str(uuid.uuid4())
        event.timestamp = datetime.utcnow() - timedelta(
            seconds=random.randint(0, 7*24*3600)
        )
        
        # Choose attack type
        attack_type = np.random.choice(
            list(self.attack_types.keys()),
            p=list(self.attack_types.values())
        )
        
        # CRITICAL FIX: Don't expose attack_type as a feature
        event._internal_type = attack_type
        event.attack_type = 'unknown'  # Hide from model
        
        # MAJOR IMPROVEMENT: Make attacks look MUCH more like legitimate traffic
        base_multiplier = np.random.uniform(0.1, 3.0)  # Much more varied
        
        if attack_type == 'volumetric':
            # DRASTICALLY reduce volume overlap
            event.volume_rps = max(10, np.random.lognormal(4.0, 2.5) * base_multiplier)  # Much lower
            event.packet_size_avg = np.random.normal(1100, 600)  # Much closer to benign
            event.duration = np.random.exponential(200)  # Shorter, more realistic
            
        elif attack_type == 'protocol':
            # Make protocol attacks almost indistinguishable from heavy legitimate traffic
            event.volume_rps = max(5, np.random.lognormal(3.5, 2.0) * base_multiplier)
            event.packet_size_avg = np.random.normal(950, 500)
            event.duration = np.random.exponential(400)
            
        elif attack_type == 'application':
            # Application attacks should be nearly identical to legitimate traffic
            event.volume_rps = max(1, np.random.lognormal(2.5, 2.0) * base_multiplier)
            event.packet_size_avg = np.random.normal(1200, 400)
            event.duration = np.random.exponential(600)
            
        else:  # reflection/amplification
            # Much more moderate characteristics
            event.volume_rps = max(8, np.random.lognormal(3.8, 2.2) * base_multiplier)
            event.packet_size_avg = np.random.normal(800, 600)
            event.duration = np.random.exponential(300)
        
        # CRITICAL: Add heavy noise to prevent easy separation
        noise_factor = np.random.uniform(0.1, 5.0)  # Extreme noise
        event.volume_rps *= noise_factor
        
        # Much more conservative bounds (realistic traffic levels)
        event.volume_rps = min(2000, max(1, event.volume_rps))  # Much lower max
        event.packet_size_avg = max(64, min(1500, event.packet_size_avg))
        event.duration = max(1, min(1800, event.duration))  # Shorter max
        
        # Calculate derived metrics
        event.volume_bps = event.volume_rps * event.packet_size_avg
        event.packet_count = int(event.volume_rps * event.duration)
        event.packet_size_std = event.packet_size_avg * np.random.uniform(0.05, 0.5)  # More variation
        
        # Network properties (make more similar to benign)
        event.protocol = np.random.choice(['tcp', 'udp'], p=[0.85, 0.15])  # Closer to benign ratio
        event.src_port = random.randint(1024, 65535)
        event.dst_port = np.random.choice([80, 443, 53, 22, 25, 3389, 993, 587], 
                                        p=[0.30, 0.25, 0.12, 0.08, 0.06, 0.05, 0.07, 0.07])
        
        # Geographic - same distribution as benign
        src_country = np.random.choice(list(self.country_probs.keys()),
                                    p=list(self.country_probs.values()))
        dst_country = np.random.choice(list(self.country_probs.keys()),
                                    p=list(self.country_probs.values()))
        
        event.src_country_code = src_country
        event.dst_country_code = dst_country
        event.src_lat, event.src_lon = self._get_country_coords(src_country)
        event.dst_lat, event.dst_lon = self._get_country_coords(dst_country)
        event.geo_distance = self._calculate_distance(
            event.src_lat, event.src_lon, event.dst_lat, event.dst_lon
        )
        
        # Content features - MUCH MORE OVERLAP
        # Make path entropy very similar to benign
        event.path_entropy = np.random.gamma(2.2, 0.8)  # Very close to benign
        event.user_agent_diversity = max(1, np.random.poisson(10))  # Closer to benign
        event.header_anomaly_score = np.random.beta(2.5, 4.5)  # Much closer to benign
        event.payload_entropy = np.random.uniform(1.5, 4.5)  # More overlap
        
        # Reputation - HEAVY OVERLAP (most attacks have good reputation)
        if np.random.random() < 0.7:  # 70% of attacks have good reputation
            event.asn_reputation = np.random.beta(6, 2)  # Very good reputation
            event.ip_reputation = np.random.beta(7, 2)
        else:
            event.asn_reputation = np.random.beta(4, 3)  # Still decent
            event.ip_reputation = np.random.beta(4, 3)
        
        event.confidence_score = np.random.beta(3, 5)  # Lower confidence
        
        # Session characteristics - make very similar to benign
        event.session_length_avg = np.random.exponential(120)  # Closer to benign
        event.request_interval_std = np.random.exponential(6)  # Closer to benign
        event.connection_pattern = np.random.uniform(0, 1)
        
        # Network identifiers
        event.src_ip = self._generate_ip_address()
        event.dst_ip = self._generate_ip_address()
        event.src_asn = f"AS{random.randint(1000, 99999)}"
        event.dst_asn = f"AS{random.randint(1000, 99999)}"
        
        # NO THREAT INTELLIGENCE for attacks
        event.threat_intel = {}
        
        return event
    
    def _generate_realistic_benign_IMPROVED(self):
        """Generate benign traffic including some suspicious-looking legitimate cases"""
        event = types.SimpleNamespace()
        
        event.id = str(uuid.uuid4())
        event.timestamp = datetime.utcnow() - timedelta(
            seconds=random.randint(0, 7*24*3600)
        )
        event.attack_type = 'benign'
        
        traffic_type = np.random.choice([
        'normal_browsing', 'api_heavy', 'cdn_traffic', 'backup_sync', 
        'video_streaming', 'software_update', 'data_migration'
        ], p=[0.4, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05])
        
        if traffic_type == 'normal_browsing':
            event.volume_rps = np.random.lognormal(2.0, 1.5)
            event.packet_size_avg = np.random.normal(1000, 400)
            event.duration = np.random.exponential(120)
            
        elif traffic_type in ['api_heavy', 'cdn_traffic']:
            # These can look VERY suspicious but are legitimate
            event.volume_rps = np.random.lognormal(5.0, 2.0)  # Can be very high
            event.packet_size_avg = np.random.normal(800, 500)
            event.duration = np.random.exponential(300)
            
        elif traffic_type in ['backup_sync', 'data_migration']:
            # Sustained high volume - looks like attack but legitimate
            event.volume_rps = np.random.lognormal(4.5, 1.8)
            event.packet_size_avg = np.random.normal(1400, 200)  # Large packets
            event.duration = np.random.exponential(1200)  # Long duration
            
        else:  # video_streaming, software_update
            event.volume_rps = np.random.lognormal(3.5, 2.0)
            event.packet_size_avg = np.random.normal(1200, 300)
            event.duration = np.random.exponential(600)
        
        # Choose legitimate traffic pattern
        pattern_name = np.random.choice(list(self.legitimate_patterns.keys()))
        pattern = self.legitimate_patterns[pattern_name]
        
        # Generate based on pattern with some HIGH VOLUME legitimate traffic
        rps_min, rps_max = pattern['rps_range']
        size_min, size_max = pattern['size_range']
        dur_min, dur_max = pattern['duration_range']
        
        # Some legitimate traffic can look very suspicious
        if pattern_name in ['bulk_transfer', 'video_streaming']:
            # Occasionally generate high-volume legitimate traffic that looks like attacks
            if np.random.random() < 0.2:  # 20% of these are high volume
                rps_max *= 50  # Can go VERY high (legitimate CDN traffic, etc.)
        
        event.volume_rps = np.random.uniform(rps_min, rps_max)
        event.packet_size_avg = np.random.uniform(size_min, size_max)
        event.duration = np.random.uniform(dur_min, dur_max)
        
        # Some benign traffic looks suspicious
        if np.random.random() < 0.25:  # 25% of benign looks suspicious
            event.volume_rps *= np.random.uniform(3, 10)  # Much higher volume
            event.header_anomaly_score = np.random.beta(4, 2)  # Higher anomaly
            event.path_entropy = np.random.gamma(3, 1.2)  # Higher entropy
            
        noise_factor = np.random.uniform(0.2, 4.0)
        event.volume_rps *= noise_factor
        event.volume_rps = min(3000, max(0.1, event.volume_rps))
        # Calculate derived metrics
        event.volume_bps = event.volume_rps * event.packet_size_avg
        event.packet_count = int(event.volume_rps * event.duration)
        event.packet_size_std = event.packet_size_avg * np.random.uniform(0.05, 0.25)
        
        # Rest of the method remains the same...
        # Network properties
        event.protocol = np.random.choice(['tcp', 'udp'], p=[0.92, 0.08])
        event.src_port = random.randint(1024, 65535)
        event.dst_port = np.random.choice([80, 443, 53, 993, 587, 22], 
                                        p=[0.4, 0.35, 0.1, 0.08, 0.05, 0.02])
        
        # Geographic distribution (same as attacks)
        src_country = np.random.choice(list(self.country_probs.keys()),
                                    p=list(self.country_probs.values()))
        dst_country = np.random.choice(list(self.country_probs.keys()),
                                    p=list(self.country_probs.values()))
        
        event.src_country_code = src_country
        event.dst_country_code = dst_country
        event.src_lat, event.src_lon = self._get_country_coords(src_country)
        event.dst_lat, event.dst_lon = self._get_country_coords(dst_country)
        event.geo_distance = self._calculate_distance(
            event.src_lat, event.src_lon, event.dst_lat, event.dst_lon
        )
        
        # Content features - some overlap with attacks
        event.path_entropy = np.random.gamma(1.8, 1)  # Can be similar to attacks
        event.user_agent_diversity = max(1, np.random.poisson(12))
        event.header_anomaly_score = np.random.beta(2, 6)
        event.payload_entropy = np.random.uniform(1, 4)
        
        # Reputation - OVERLAPPING with attacks
        if np.random.random() < 0.25:  # 25% of benign has poor reputation
            event.asn_reputation = np.random.beta(3, 5)
            event.ip_reputation = np.random.beta(3, 4)
        else:
            event.asn_reputation = np.random.beta(6, 3)
            event.ip_reputation = np.random.beta(7, 2)
        
        event.confidence_score = np.random.beta(3, 5)
        
        # Session characteristics
        event.session_length_avg = np.random.exponential(150)
        event.request_interval_std = np.random.exponential(8)
        event.connection_pattern = np.random.uniform(0, 1)
        
        # Network identifiers
        event.src_ip = self._generate_ip_address()
        event.dst_ip = self._generate_ip_address()
        event.src_asn = f"AS{random.randint(1000, 99999)}"
        event.dst_asn = f"AS{random.randint(1000, 99999)}"
        
        # No threat intelligence
        event.threat_intel = {}
        
        return event
    
    def _detect_and_fix_data_leakage(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Detect and remove features that cause data leakage"""
        
        logger.info("Detecting potential data leakage...")
        
        features_to_remove = []
        suspicious_features = []
        
        for feature in X.columns:
            # Check for perfect or near-perfect separation
            feature_values = X[feature]
            
            # Skip if all values are the same
            if feature_values.nunique() <= 1:
                features_to_remove.append(feature)
                continue
                
            attack_values = feature_values[y == 1]
            benign_values = feature_values[y == 0]
            
            if len(attack_values) == 0 or len(benign_values) == 0:
                continue
                
            # Check for perfect separation
            attack_max, attack_min = attack_values.max(), attack_values.min()
            benign_max, benign_min = benign_values.max(), benign_values.min()
            
            # Perfect separation detection
            if attack_min > benign_max or benign_min > attack_max:
                features_to_remove.append(feature)
                logger.warning(f"Removing {feature}: Perfect class separation detected")
                continue
            
            # Check for very high correlation with target
            try:
                correlation = np.corrcoef(feature_values, y)[0, 1]
                if abs(correlation) > 0.95:
                    suspicious_features.append((feature, correlation))
                    logger.warning(f"High correlation detected: {feature} (r={correlation:.3f})")
            except:
                pass
            
            # Check for extremely low overlap
            total_range = max(attack_max, benign_max) - min(attack_min, benign_min)
            if total_range > 0:
                overlap_start = max(attack_min, benign_min)
                overlap_end = min(attack_max, benign_max)
                overlap_range = max(0, overlap_end - overlap_start)
                overlap_ratio = overlap_range / total_range
                
                if overlap_ratio < 0.1:  # Less than 10% overlap
                    suspicious_features.append((feature, f"low_overlap_{overlap_ratio:.3f}"))
        
        # Remove features with clear leakage
        if features_to_remove:
            logger.info(f"Removing {len(features_to_remove)} features with data leakage")
            X_cleaned = X.drop(columns=features_to_remove)
        else:
            X_cleaned = X
        
        if suspicious_features:
            logger.warning(f"Found {len(suspicious_features)} suspicious features:")
            for feature, issue in suspicious_features[:10]:
                logger.warning(f"  - {feature}: {issue}")
        
        return X_cleaned
    
    def _get_country_coords(self, country_code: str) -> Tuple[float, float]:
        """Get approximate coordinates with jitter"""
        coords = {
            'US': (39.0, -77.0), 'CN': (35.0, 104.0), 'RU': (61.0, 105.0),
            'DE': (51.0, 9.0), 'GB': (54.0, -2.0), 'JP': (36.0, 138.0),
            'FR': (46.0, 2.0), 'IN': (20.0, 77.0), 'BR': (-14.0, -51.0),
            'KR': (37.0, 127.5), 'NL': (52.5, 5.75)
        }
        
        lat, lon = coords.get(country_code, (0.0, 0.0))
        # Add realistic jitter
        lat += np.random.uniform(-3, 3)
        lon += np.random.uniform(-3, 3)
        
        return lat, lon
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate distance between coordinates"""
        import math
        
        if lat1 == 0 and lon1 == 0:
            return 0.0
        
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)
        
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = (math.sin(dlat / 2) ** 2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
        
        c = 2 * math.asin(math.sqrt(a))
        r = 6371  # Earth's radius in km
        
        return c * r
    
    def _generate_ip_address(self) -> str:
        """Generate realistic IP addresses"""
        # Generate random public IP
        while True:
            a = random.randint(1, 223)
            b = random.randint(0, 255)
            c = random.randint(0, 255)
            d = random.randint(1, 254)
            
            # Avoid private ranges
            if (a == 10 or 
                (a == 172 and 16 <= b <= 31) or 
                (a == 192 and b == 168) or
                a == 127):
                continue
                
            return f"{a}.{b}.{c}.{d}"


class TimeSeriesFeatureEngineer:
    """Time series specific feature engineering for temporal patterns"""
    
    def __init__(self, window_size: int = 60):
        self.window_size = window_size  # seconds
        self.time_windows = {}  # event_id -> list of timestamps
        self.volume_windows = {}  # event_id -> list of volumes
    
    def extract_temporal_patterns(self, events: List, time_column: str = 'timestamp') -> Dict[str, List[float]]:
        """Extract temporal patterns from event sequences"""
        features = {
            'inter_arrival_times': [],
            'burst_indicators': [],
            'trend_slopes': [],
            'periodicity_scores': []
        }
        
        if len(events) < 2:
            return features
        
        # Sort events by timestamp
        sorted_events = sorted(events, key=lambda x: getattr(x, time_column))
        
        # Calculate inter-arrival times
        timestamps = [getattr(event, time_column) for event in sorted_events]
        inter_arrivals = []
        
        for i in range(1, len(timestamps)):
            delta = (timestamps[i] - timestamps[i-1]).total_seconds()
            inter_arrivals.append(delta)
        
        features['inter_arrival_times'] = inter_arrivals
        
        # Detect bursts (sudden increases in frequency)
        burst_indicators = []
        window_size = min(10, len(inter_arrivals))
        
        for i in range(window_size, len(inter_arrivals)):
            recent_avg = np.mean(inter_arrivals[i-window_size:i])
            current = inter_arrivals[i]
            
            if recent_avg > 0:
                burst_ratio = recent_avg / max(current, 0.1)
                burst_indicators.append(burst_ratio)
            else:
                burst_indicators.append(1.0)
        
        features['burst_indicators'] = burst_indicators
        
        # Calculate trend slopes (using volume over time)
        volumes = [getattr(event, 'volume_rps', 0) for event in sorted_events]
        if len(volumes) >= 3:
            slopes = []
            for i in range(2, len(volumes)):
                # Simple 3-point slope calculation
                slope = (volumes[i] - volumes[i-2]) / 2
                slopes.append(slope)
            features['trend_slopes'] = slopes
        
        return features
    
    def calculate_periodicity_score(self, values: List[float], max_period: int = 60) -> float:
        """Calculate periodicity score using autocorrelation"""
        if len(values) < max_period:
            return 0.0
        
        values_array = np.array(values)
        autocorr_scores = []
        
        for lag in range(1, min(max_period, len(values) // 2)):
            if len(values) > lag:
                corr = np.corrcoef(values_array[:-lag], values_array[lag:])[0, 1]
                if not np.isnan(corr):
                    autocorr_scores.append(abs(corr))
        
        return max(autocorr_scores) if autocorr_scores else 0.0


class NetworkBehaviorAnalyzer:
    """Analyze network behavior patterns for anomaly detection"""
    
    def __init__(self):
        self.connection_patterns = {}
        self.protocol_distributions = {}
        self.port_scan_indicators = {}
    
    def analyze_connection_patterns(self, events: List) -> Dict[str, float]:
        """Analyze connection patterns and behaviors"""
        if not events:
            return {}
        
        # Group by source IP
        src_ip_groups = {}
        for event in events:
            src_ip = getattr(event, 'src_ip', 'unknown')
            if src_ip not in src_ip_groups:
                src_ip_groups[src_ip] = []
            src_ip_groups[src_ip].append(event)
        
        features = {}
        
        # Calculate connection diversity metrics
        for src_ip, ip_events in src_ip_groups.items():
            # Destination diversity
            dst_ips = set(getattr(event, 'dst_ip', '') for event in ip_events)
            dst_ports = set(getattr(event, 'dst_port', 0) for event in ip_events)
            protocols = set(getattr(event, 'protocol', 'tcp') for event in ip_events)
            
            features[f'{src_ip}_dst_diversity'] = len(dst_ips)
            features[f'{src_ip}_port_diversity'] = len(dst_ports)
            features[f'{src_ip}_protocol_diversity'] = len(protocols)
            
            # Port scan indicators
            if len(dst_ports) > 10:  # Scanning multiple ports
                features[f'{src_ip}_port_scan_score'] = min(1.0, len(dst_ports) / 100)
            else:
                features[f'{src_ip}_port_scan_score'] = 0.0
        
        return features
    
    def detect_amplification_attacks(self, events: List) -> Dict[str, float]:
        """Detect amplification attack patterns"""
        features = {}
        
        for event in events:
            packet_size = getattr(event, 'packet_size_avg', 0)
            volume_bps = getattr(event, 'volume_bps', 0)
            volume_rps = getattr(event, 'volume_rps', 0)
            
            # Calculate amplification ratio
            if volume_rps > 0:
                amplification_ratio = volume_bps / volume_rps
                features[f'{event.id}_amplification_ratio'] = amplification_ratio
                
                # Common amplification thresholds
                if amplification_ratio > 1000:  # DNS amplification
                    features[f'{event.id}_likely_dns_amp'] = 1.0
                elif amplification_ratio > 500:  # NTP amplification
                    features[f'{event.id}_likely_ntp_amp'] = 1.0
                else:
                    features[f'{event.id}_likely_dns_amp'] = 0.0
                    features[f'{event.id}_likely_ntp_amp'] = 0.0
            else:
                features[f'{event.id}_amplification_ratio'] = 0.0
                features[f'{event.id}_likely_dns_amp'] = 0.0
                features[f'{event.id}_likely_ntp_amp'] = 0.0
        
        return features