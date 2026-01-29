"""
Data ingestion module for Live DDoS Attack Map
Handles API integration and synthetic data generation
"""

import asyncio
import json
import logging
import os
import random
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import uuid

import aiohttp
import numpy as np
from pydantic import BaseModel

from .schemas import AttackEvent

logger = logging.getLogger(__name__)

class APIConfig:
    """Configuration for external APIs"""
    ABUSEIPDB_API_KEY = 'abf5102eeb339c01624031b5baf80bc42a5c20fc6ec897be021b4872d594a810727e52dd3ce0f5ce'
    PULSEDIVE_API_KEY = os.getenv("PULSEDIVE_API_KEY")
    OTX_API_KEY = '9b8600e2a51a71be983e2478268c0d9fca8baeab1ba256791c0905b2733e2ca8'
    IPINFO_API_KEY = '00222e27beea40'
    
    # Rate limiting
    MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", "30"))
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "10"))

class AttackDataIngestor:
    """Main data ingestion class handling multiple threat intelligence APIs"""
    
    def __init__(self):
        self.config = APIConfig()
        self.session: Optional[aiohttp.ClientSession] = None
        self.last_fetch_times = {}
        self.rate_limits = {}
        
    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.REQUEST_TIMEOUT)
        )
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session"""
        if not self.session:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.config.REQUEST_TIMEOUT)
            )
        return self.session
    
    async def fetch_recent_events(self, limit: int = 50) -> List[AttackEvent]:
        """Fetch recent attack events from all available APIs"""
        events = []
        
        # Try each API source
        apis_to_try = [
            ("abuseipdb", self._fetch_from_abuseipdb),
            ("pulsedive", self._fetch_from_pulsedive),
            ("otx", self._fetch_from_otx),
        ]
        
        for api_name, fetch_func in apis_to_try:
            try:
                if self._can_make_request(api_name):
                    api_events = await fetch_func(limit // len(apis_to_try))
                    events.extend(api_events)
                    self._update_rate_limit(api_name)
                    logger.info(f"Fetched {len(api_events)} events from {api_name}")
            except Exception as e:
                logger.warning(f"Failed to fetch from {api_name}: {e}")
                
        return events[:limit]
    
    def _can_make_request(self, api_name: str) -> bool:
        """Check if we can make a request to this API (rate limiting)"""
        now = datetime.utcnow()
        
        if api_name not in self.rate_limits:
            self.rate_limits[api_name] = []
            
        # Clean old timestamps (older than 1 minute)
        minute_ago = now - timedelta(minutes=1)
        self.rate_limits[api_name] = [
            ts for ts in self.rate_limits[api_name] if ts > minute_ago
        ]
        
        # Check if under rate limit
        return len(self.rate_limits[api_name]) < (self.config.MAX_REQUESTS_PER_MINUTE // 3)
    
    def _update_rate_limit(self, api_name: str):
        """Update rate limiting tracker"""
        self.rate_limits[api_name].append(datetime.utcnow())
    
    async def _fetch_from_abuseipdb(self, limit: int = 20) -> List[AttackEvent]:
        """Fetch from AbuseIPDB API"""
        if not self.config.ABUSEIPDB_API_KEY:
            return []
            
        session = await self._get_session()
        events = []
        
        # Get recent malicious IPs
        url = "https://api.abuseipdb.com/api/v2/blacklist"
        headers = {
            "Key": self.config.ABUSEIPDB_API_KEY,
            "Accept": "application/json"
        }
        params = {
            "confidenceMinimum": 75,
            "limit": limit
        }
        
        try:
            async with session.get(url, headers=headers, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    for item in data.get("data", [])[:limit]:
                        event = self._convert_abuseipdb_to_event(item)
                        if event:
                            events.append(event)
                else:
                    logger.warning(f"AbuseIPDB API error: {response.status}")
        except Exception as e:
            logger.error(f"AbuseIPDB fetch error: {e}")
            
        return events
    
    async def _fetch_from_pulsedive(self, limit: int = 20) -> List[AttackEvent]:
        """Fetch from Pulsedive API"""
        if not self.config.PULSEDIVE_API_KEY:
            return []
            
        session = await self._get_session()
        events = []
        
        # Get recent threats
        url = "https://pulsedive.com/api/explore.php"
        params = {
            "key": self.config.PULSEDIVE_API_KEY,
            "risk": "high,critical",
            "limit": limit,
            "pretty": 1
        }
        
        try:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    for item in data.get("results", [])[:limit]:
                        event = self._convert_pulsedive_to_event(item)
                        if event:
                            events.append(event)
                else:
                    logger.warning(f"Pulsedive API error: {response.status}")
        except Exception as e:
            logger.error(f"Pulsedive fetch error: {e}")
            
        return events
    
    async def _fetch_from_otx(self, limit: int = 20) -> List[AttackEvent]:
        """Fetch from AlienVault OTX API"""
        if not self.config.OTX_API_KEY:
            return []
            
        session = await self._get_session()
        events = []
        
        # Get recent pulses
        url = "https://otx.alienvault.com/api/v1/pulses/subscribed"
        headers = {
            "X-OTX-API-KEY": self.config.OTX_API_KEY
        }
        params = {
            "limit": limit,
            "modified_since": (datetime.utcnow() - timedelta(hours=24)).isoformat()
        }
        
        try:
            async with session.get(url, headers=headers, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    for pulse in data.get("results", [])[:limit]:
                        for indicator in pulse.get("indicators", []):
                            if indicator.get("type") == "IPv4":
                                event = self._convert_otx_to_event(pulse, indicator)
                                if event:
                                    events.append(event)
                else:
                    logger.warning(f"OTX API error: {response.status}")
        except Exception as e:
            logger.error(f"OTX fetch error: {e}")
            
        return events
    
    def _convert_abuseipdb_to_event(self, item: Dict[str, Any]) -> Optional[AttackEvent]:
        """Convert AbuseIPDB data to AttackEvent"""
        try:
            return AttackEvent(
                id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                src_ip=item.get("ipAddress", ""),
                dst_ip=self._generate_random_target_ip(),
                volume_rps=random.uniform(100, 5000),
                volume_bps=random.uniform(1000000, 100000000),
                packet_size_avg=random.uniform(64, 1500),
                duration=random.uniform(60, 3600),
                attack_type="abuse_report",
                confidence_score=item.get("abuseConfidenceScore", 0) / 100.0,
                threat_intel={
                    "source": "abuseipdb",
                    "country": item.get("countryCode", ""),
                    "isp": item.get("isp", ""),
                    "usage_type": item.get("usageType", ""),
                    "total_reports": item.get("totalReports", 0)
                },
                raw_data=item
            )
        except Exception as e:
            logger.warning(f"Failed to convert AbuseIPDB item: {e}")
            return None
    
    def _convert_pulsedive_to_event(self, item: Dict[str, Any]) -> Optional[AttackEvent]:
        """Convert Pulsedive data to AttackEvent"""
        try:
            return AttackEvent(
                id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                src_ip=item.get("indicator", ""),
                dst_ip=self._generate_random_target_ip(),
                volume_rps=random.uniform(200, 8000),
                volume_bps=random.uniform(2000000, 200000000),
                packet_size_avg=random.uniform(64, 1500),
                duration=random.uniform(120, 7200),
                attack_type="threat_intel",
                confidence_score=item.get("risk_score", 50) / 100.0,
                threat_intel={
                    "source": "pulsedive",
                    "risk": item.get("risk", ""),
                    "feeds": item.get("feeds", []),
                    "properties": item.get("properties", {})
                },
                raw_data=item
            )
        except Exception as e:
            logger.warning(f"Failed to convert Pulsedive item: {e}")
            return None
    
    def _convert_otx_to_event(self, pulse: Dict[str, Any], indicator: Dict[str, Any]) -> Optional[AttackEvent]:
        """Convert OTX data to AttackEvent"""
        try:
            return AttackEvent(
                id=str(uuid.uuid4()),
                timestamp=datetime.utcnow(),
                src_ip=indicator.get("indicator", ""),
                dst_ip=self._generate_random_target_ip(),
                volume_rps=random.uniform(150, 6000),
                volume_bps=random.uniform(1500000, 150000000),
                packet_size_avg=random.uniform(64, 1500),
                duration=random.uniform(90, 5400),
                attack_type="otx_pulse",
                confidence_score=random.uniform(0.6, 0.95),
                threat_intel={
                    "source": "otx",
                    "pulse_name": pulse.get("name", ""),
                    "pulse_id": pulse.get("id", ""),
                    "tlp": pulse.get("TLP", ""),
                    "tags": pulse.get("tags", [])
                },
                raw_data={"pulse": pulse, "indicator": indicator}
            )
        except Exception as e:
            logger.warning(f"Failed to convert OTX item: {e}")
            return None
    
    def _generate_random_target_ip(self) -> str:
        """Generate a random target IP address"""
        # Generate common server/infrastructure IP ranges
        ranges = [
            "8.8.8.0/24",    # Google DNS
            "1.1.1.0/24",    # Cloudflare
            "208.67.220.0/24", # OpenDNS
        ]
        
        # Simple random IP generation
        return f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"


class SyntheticDataGenerator:
    """Generates realistic synthetic DDoS attack data for testing and fallback"""
    
    def __init__(self):
        self.attack_types = [
            "volumetric", "protocol", "application", "reflection", 
            "amplification", "botnet", "syn_flood", "udp_flood",
            "http_flood", "dns_amplification", "ntp_amplification"
        ]
        
        self.country_codes = [
            "US", "CN", "RU", "DE", "GB", "JP", "FR", "IN", 
            "BR", "CA", "AU", "IT", "ES", "NL", "KR", "PL"
        ]
        
        # Common malicious IP ranges (for educational purposes)
        self.malicious_ranges = [
            "185.220.100.0/24",  # Tor exit nodes
            "192.42.116.0/24",   # Known botnet range
            "103.224.182.0/24",  # Compromised hosting
        ]
        
    async def generate_events(self, batch_size: int = 10) -> List[AttackEvent]:
        """Generate a batch of synthetic attack events"""
        events = []
        
        for _ in range(batch_size):
            event = self._generate_single_event()
            events.append(event)
            
        return events
    
    def _generate_single_event(self) -> AttackEvent:
        """Generate a single synthetic attack event"""
        attack_type = random.choice(self.attack_types)
        
        # Generate realistic metrics based on attack type
        volume_multiplier = self._get_volume_multiplier(attack_type)
        base_rps = random.uniform(100, 2000) * volume_multiplier
        
        # Add some randomness and spikes
        if random.random() < 0.1:  # 10% chance of major spike
            base_rps *= random.uniform(5, 20)
            
        event_dict = {  # Move this line out of the if block (unindent by 4 spaces)
            'id': str(uuid.uuid4()),
            'timestamp': datetime.utcnow() - timedelta(seconds=random.randint(0, 300)),
            'src_ip': self._generate_malicious_ip(),
            'dst_ip': self._generate_target_ip(),
            'volume_rps': base_rps,
            'volume_bps': base_rps * random.uniform(500, 1500),
            'packet_size_avg': self._get_packet_size_for_attack(attack_type),
            'packet_size_std': 0.0,  # Add this field
            'packet_count': int(base_rps * random.uniform(60, 3600)),  # Add this field
            'duration': random.uniform(30, 3600),
            'attack_type': attack_type,
            'confidence_score': random.uniform(0.7, 0.98),
            'path_entropy': random.uniform(0, 5),
            'user_agent_diversity': random.uniform(1, 50),
            'header_anomaly_score': random.uniform(0, 1),
            'geo_distance': random.uniform(100, 20000),
            'asn_reputation': random.uniform(0, 1),
            'ip_reputation': random.uniform(0, 1),  # Add this field
            'protocol': random.choice(['tcp', 'udp']),
            'src_port': random.randint(1024, 65535),
            'dst_port': random.choice([80, 443, 53, 22]),
            'src_country_code': random.choice(['US', 'CN', 'RU', 'DE']),
            'dst_country_code': random.choice(['US', 'GB', 'DE', 'JP']),
            'src_lat': random.uniform(-90, 90),
            'src_lon': random.uniform(-180, 180),
            'dst_lat': random.uniform(-90, 90),
            'dst_lon': random.uniform(-180, 180),
            'session_length_avg': random.uniform(10, 300),
            'request_interval_std': random.uniform(0.1, 10.0),
            'connection_pattern': random.uniform(0, 1),
            # Add any other fields that feature engineering expects
            'threat_intel': {
                "source": "synthetic",
                "attack_family": self._get_attack_family(attack_type),
                "botnet_name": self._get_random_botnet_name(),
                "campaign_id": f"campaign_{random.randint(1000, 9999)}"
            },
            'raw_data': {
                "synthetic": True,
                "generated_at": datetime.utcnow().isoformat(),
                "simulation_scenario": self._get_simulation_scenario(attack_type)
            }
        }
        
        return AttackEvent(**event_dict)
    
    def _get_volume_multiplier(self, attack_type: str) -> float:
        """Get volume multiplier based on attack type"""
        multipliers = {
            "volumetric": 10.0,
            "amplification": 15.0,
            "reflection": 12.0,
            "udp_flood": 8.0,
            "syn_flood": 6.0,
            "http_flood": 3.0,
            "application": 2.0,
            "protocol": 5.0,
            "botnet": 7.0,
            "dns_amplification": 20.0,
            "ntp_amplification": 18.0
        }
        return multipliers.get(attack_type, 5.0)
    
    def _get_packet_size_for_attack(self, attack_type: str) -> float:
        """Get realistic packet size for attack type"""
        sizes = {
            "syn_flood": random.uniform(40, 80),
            "udp_flood": random.uniform(64, 1500),
            "dns_amplification": random.uniform(60, 4000),
            "ntp_amplification": random.uniform(48, 1500),
            "http_flood": random.uniform(200, 8000),
            "volumetric": random.uniform(64, 1500),
            "application": random.uniform(500, 2000)
        }
        return sizes.get(attack_type, random.uniform(64, 1500))
    
    def _generate_malicious_ip(self) -> str:
        """Generate a malicious source IP"""
        if random.random() < 0.3:  # 30% from known ranges
            range_base = random.choice([
                "185.220.100", "192.42.116", "103.224.182"
            ])
            return f"{range_base}.{random.randint(1, 254)}"
        else:
            # Random IP with bias toward certain countries
            return f"{random.randint(1, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"
    
    def _generate_target_ip(self) -> str:
        """Generate a target IP (servers, CDNs)"""
        # Common target ranges
        target_ranges = [
            "104.16.0", "104.17.0",  # Cloudflare
            "23.185.0", "23.67.0",   # Akamai
            "13.107.42", "40.76.4",  # Microsoft
            "172.217.0", "216.58.0"  # Google
        ]
        
        range_base = random.choice(target_ranges)
        return f"{range_base}.{random.randint(1, 254)}"
    
    def _get_attack_family(self, attack_type: str) -> str:
        """Get attack family classification"""
        families = {
            "volumetric": "Layer3_4",
            "protocol": "Layer3_4", 
            "application": "Layer7",
            "reflection": "Amplification",
            "amplification": "Amplification",
            "syn_flood": "TCP",
            "udp_flood": "UDP",
            "http_flood": "HTTP",
            "dns_amplification": "DNS",
            "ntp_amplification": "NTP"
        }
        return families.get(attack_type, "Unknown")
    
    def _get_random_botnet_name(self) -> str:
        """Get a random botnet name for realism"""
        botnets = [
            "Mirai", "Emotet", "TrickBot", "Qbot", "BazaLoader",
            "IcedID", "Dridex", "Zeus", "Necurs", "Conficker",
            "Sality", "Kelihos", "Gameover", "Citadel"
        ]
        return random.choice(botnets) if random.random() < 0.4 else "Unknown"
    
    def _get_simulation_scenario(self, attack_type: str) -> str:
        """Get simulation scenario description"""
        scenarios = {
            "volumetric": "High-volume traffic flooding simulation",
            "amplification": "DNS/NTP amplification attack simulation", 
            "http_flood": "Layer 7 HTTP flooding simulation",
            "syn_flood": "TCP SYN flood attack simulation",
            "botnet": "Coordinated botnet attack simulation"
        }
        return scenarios.get(attack_type, f"{attack_type} attack simulation")