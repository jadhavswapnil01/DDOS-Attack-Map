"""
Pydantic schemas for Live DDoS Attack Map
Defines data models for events, API requests/responses
"""

from datetime import datetime
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, validator
import uuid

class AttackEvent(BaseModel):
    """Base attack event schema"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Network identifiers
    src_ip: str = Field(..., description="Source IP address")
    dst_ip: str = Field(..., description="Destination IP address")
    src_port: Optional[int] = Field(None, ge=1, le=65535)
    dst_port: Optional[int] = Field(None, ge=1, le=65535)
    protocol: Optional[str] = Field("tcp", pattern="^(tcp|udp|icmp|other)$")
    
    # Attack characteristics
    attack_type: str = Field(..., description="Type of attack (e.g., syn_flood, http_flood)")
    volume_rps: float = Field(..., ge=0, description="Requests per second")
    volume_bps: float = Field(..., ge=0, description="Bytes per second") 
    packet_count: Optional[int] = Field(None, ge=0)
    packet_size_avg: float = Field(..., ge=0, description="Average packet size in bytes")
    packet_size_std: Optional[float] = Field(None, ge=0)
    duration: float = Field(..., ge=0, description="Attack duration in seconds")
    
    # Advanced features
    path_entropy: Optional[float] = Field(0.0, ge=0, description="HTTP path entropy")
    user_agent_diversity: Optional[float] = Field(1.0, ge=1, description="Unique user agents")
    header_anomaly_score: Optional[float] = Field(0.0, ge=0, le=1)
    session_length_avg: Optional[float] = Field(None, ge=0)
    request_interval_std: Optional[float] = Field(None, ge=0)
    
    # Geolocation (will be populated by enricher)
    src_country: Optional[str] = None
    src_country_code: Optional[str] = None
    src_city: Optional[str] = None
    src_lat: Optional[float] = Field(None, ge=-90, le=90)
    src_lon: Optional[float] = Field(None, ge=-180, le=180)
    src_asn: Optional[str] = None
    src_org: Optional[str] = None
    
    dst_country: Optional[str] = None
    dst_country_code: Optional[str] = None
    dst_city: Optional[str] = None
    dst_lat: Optional[float] = Field(None, ge=-90, le=90)
    dst_lon: Optional[float] = Field(None, ge=-180, le=180)
    dst_asn: Optional[str] = None
    dst_org: Optional[str] = None
    
    geo_distance: Optional[float] = Field(None, ge=0, description="Distance in kilometers")
    
    # Network reputation
    asn_reputation: Optional[float] = Field(0.5, ge=0, le=1)
    ip_reputation: Optional[float] = Field(0.5, ge=0, le=1)
    
    # Confidence and metadata
    confidence_score: float = Field(0.5, ge=0, le=1, description="Detection confidence")
    threat_intel: Optional[Dict[str, Any]] = Field(default_factory=dict)
    raw_data: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    @validator('timestamp', pre=True)
    def parse_timestamp(cls, v):
        if isinstance(v, str):
            return datetime.fromisoformat(v.replace('Z', '+00:00'))
        return v
    
    @validator('src_ip', 'dst_ip')
    def validate_ip(cls, v):
        import ipaddress
        try:
            ipaddress.ip_address(v)
            return v
        except ValueError:
            raise ValueError(f"Invalid IP address: {v}")

class ScoredEvent(AttackEvent):
    """Attack event with ML scoring results"""
    model_config = {'protected_namespaces': ()}
    
    ml_score: float
    ml_prediction: str = Field(pattern=r'^(attack|benign)$')
    ml_confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    
    # SHAP explanations
    shap_features: Optional[Dict[str, float]] = Field(default_factory=dict)
    shap_base_value: Optional[float] = None
    
    # Additional computed features
    features_used: Optional[List[str]] = Field(default_factory=list)
    model_version: Optional[str] = None
    scoring_timestamp: datetime = Field(default_factory=datetime.utcnow)

class EventBatch(BaseModel):
    """Batch of events for processing"""
    events: List[AttackEvent]
    batch_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.utcnow)
    source: str = "unknown"

class SystemMetrics(BaseModel):
    """System performance and health metrics"""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Event processing stats
    events_processed_total: int = 0
    events_processed_last_hour: int = 0
    events_processed_per_second: float = 0.0
    
    # ML model stats
    predictions_made: int = 0
    avg_ml_score: float = 0.0
    high_risk_events: int = 0
    
    # System resources
    cpu_usage: Optional[float] = None
    memory_usage: Optional[float] = None
    disk_usage: Optional[float] = None
    
    # API stats
    api_calls_made: int = 0
    api_failures: int = 0
    cache_hit_rate: float = 0.0
    
    # WebSocket stats
    active_connections: int = 0
    messages_sent: int = 0

class GeoAggregatedEvent(BaseModel):
    """Geographically aggregated attack events"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Aggregation info
    src_country: str
    src_country_code: str
    dst_country: str 
    dst_country_code: str
    
    # Aggregated metrics
    event_count: int = Field(..., ge=1)
    total_volume_rps: float = Field(..., ge=0)
    total_volume_bps: float = Field(..., ge=0)
    avg_ml_score: float = Field(..., ge=0, le=1)
    max_ml_score: float = Field(..., ge=0, le=1)
    
    # Attack type distribution
    attack_types: Dict[str, int] = Field(default_factory=dict)
    
    # Time window
    window_start: datetime
    window_end: datetime
    
    # Representative coordinates (privacy-jittered)
    src_lat: float = Field(..., ge=-90, le=90)
    src_lon: float = Field(..., ge=-180, le=180)
    dst_lat: float = Field(..., ge=-90, le=90)
    dst_lon: float = Field(..., ge=-180, le=180)

class APIResponse(BaseModel):
    """Standard API response wrapper"""
    success: bool = True
    message: str = "OK"
    data: Optional[Any] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

class ErrorResponse(BaseModel):
    """Error response schema"""
    success: bool = False
    error_code: str
    message: str
    details: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))

class HealthCheck(BaseModel):
    """Health check response"""
    status: str = Field(..., pattern="^(healthy|degraded|unhealthy)$")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    uptime_seconds: float
    
    components: Dict[str, str] = Field(default_factory=dict)  # component -> status
    version: str = "1.0.0"
    
class MLModelInfo(BaseModel):
    """ML model information and metadata"""
    model_config = {'protected_namespaces': ()}
    model_name: str
    model_version: str
    algorithm: str  # "lightgbm", "xgboost", etc.
    training_date: datetime
    
    # Performance metrics
    test_accuracy: float = Field(..., ge=0, le=1)
    test_precision: float = Field(..., ge=0, le=1) 
    test_recall: float = Field(..., ge=0, le=1)
    test_f1_score: float = Field(..., ge=0, le=1)
    test_auc_roc: float = Field(..., ge=0, le=1)
    test_auc_pr: float = Field(..., ge=0, le=1)
    
    # Feature information
    feature_count: int = Field(..., ge=1)
    feature_names: List[str] = Field(default_factory=list)
    feature_importance: Optional[Dict[str, float]] = Field(default_factory=dict)
    
    # Model characteristics
    inference_time_ms: float = Field(..., ge=0)
    model_size_mb: float = Field(..., ge=0)
    
class ThreatIntelligence(BaseModel):
    """Threat intelligence data structure"""
    source: str  # "abuseipdb", "pulsedive", "otx", etc.
    indicator_type: str  # "ip", "domain", "url", "hash"
    indicator_value: str
    
    # Threat classification
    threat_types: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0, le=1)
    severity: str = Field(..., pattern="^(low|medium|high|critical)$")
    
    # Temporal info
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    
    # Additional context
    tags: List[str] = Field(default_factory=list)
    malware_families: List[str] = Field(default_factory=list)
    campaign_ids: List[str] = Field(default_factory=list)
    
    # Source-specific metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)

class WebSocketMessage(BaseModel):
    """WebSocket message schema"""
    type: str = Field(..., pattern="^(event|batch|ping|pong|error|status)$")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    data: Optional[Any] = None
    sequence_id: Optional[int] = None

class EventFilter(BaseModel):
    """Event filtering criteria"""
    # Time range
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    # Geographic filters
    src_countries: Optional[List[str]] = None
    dst_countries: Optional[List[str]] = None
    
    # Attack characteristics
    attack_types: Optional[List[str]] = None
    min_ml_score: Optional[float] = Field(None, ge=0, le=1)
    max_ml_score: Optional[float] = Field(None, ge=0, le=1)
    min_volume_rps: Optional[float] = Field(None, ge=0)
    max_volume_rps: Optional[float] = None
    
    # Network filters
    src_asns: Optional[List[str]] = None
    dst_asns: Optional[List[str]] = None
    protocols: Optional[List[str]] = None
    
    # Pagination
    offset: int = Field(0, ge=0)
    limit: int = Field(100, ge=1, le=10000)
    
    # Sorting
    sort_by: str = Field("timestamp", pattern="^(timestamp|ml_score|volume_rps|duration)$")
    sort_order: str = Field("desc", pattern="^(asc|desc)$")

class AttackStatistics(BaseModel):
    """Attack statistics and analytics"""
    time_period: str  # "1h", "24h", "7d", etc.
    total_events: int = Field(..., ge=0)
    
    # Volume statistics
    total_volume_rps: float = Field(..., ge=0)
    avg_volume_rps: float = Field(..., ge=0)
    peak_volume_rps: float = Field(..., ge=0)
    
    # Geographic distribution
    top_source_countries: List[Dict[str, Union[str, int]]] = Field(default_factory=list)
    top_target_countries: List[Dict[str, Union[str, int]]] = Field(default_factory=list)
    
    # Attack type distribution
    attack_type_distribution: Dict[str, int] = Field(default_factory=dict)
    
    # ML scoring statistics
    avg_ml_score: float = Field(..., ge=0, le=1)
    high_risk_percentage: float = Field(..., ge=0, le=100)
    
    # Temporal patterns
    hourly_distribution: List[int] = Field(default_factory=list)
    
    # Network statistics
    top_source_asns: List[Dict[str, Union[str, int]]] = Field(default_factory=list)
    unique_source_ips: int = Field(..., ge=0)
    unique_target_ips: int = Field(..., ge=0)

# Configuration models
class DatabaseConfig(BaseModel):
    """Database configuration"""
    url: str = "sqlite:///./ddos_events.db"
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30
    
class APIConfig(BaseModel):
    """API configuration"""
    abuseipdb_api_key: Optional[str] = None
    pulsedive_api_key: Optional[str] = None
    otx_api_key: Optional[str] = None
    ipinfo_api_key: Optional[str] = None
    maxmind_license_key: Optional[str] = None
    
    rate_limit_enabled: bool = True
    max_requests_per_minute: int = 100
    request_timeout_seconds: int = 10

class AppConfig(BaseModel):
    """Main application configuration"""
    model_config = {'protected_namespaces': ()}
    debug: bool = False
    log_level: str = "INFO"
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    
    # WebSocket settings
    max_websocket_connections: int = 1000
    websocket_heartbeat_interval: int = 30
    
    # Data processing
    batch_size: int = 100
    processing_interval_seconds: int = 5
    
    # Privacy settings
    enable_coordinate_jittering: bool = True
    jitter_radius_km: float = 5.0
    
    # ML settings
    model_path: str = "ml/model.joblib"
    enable_shap_explanations: bool = True
    shap_feature_count: int = 5