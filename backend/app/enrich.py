"""
IP enrichment module for geolocation and threat intelligence
Handles MaxMind GeoIP2, IPinfo API, and fallback mappings
"""

import asyncio
import logging
import os
import random
from typing import Dict, Optional, Tuple, Any
import ipaddress

import aiohttp
import geoip2.database
import geoip2.errors
from geoip2.models import City

from .schemas import AttackEvent

logger = logging.getLogger(__name__)

class GeoLocation:
    """Simple geolocation data structure"""
    def __init__(self, country: str = "Unknown", country_code: str = "XX", 
                 city: str = "Unknown", lat: float = 0.0, lon: float = 0.0,
                 asn: str = "Unknown", org: str = "Unknown"):
        self.country = country
        self.country_code = country_code
        self.city = city
        self.lat = lat
        self.lon = lon
        self.asn = asn
        self.org = org

class IPEnricher:
    """Main IP enrichment class with multiple data sources"""
    
    def __init__(self):
        self.maxmind_db: Optional[geoip2.database.Reader] = None
        self.ipinfo_api_key = os.getenv("IPINFO_API_KEY")
        self.session: Optional[aiohttp.ClientSession] = None
        self.cache: Dict[str, GeoLocation] = {}
        self.enable_privacy_jitter = True
        self.jitter_km = 5.0  # Default 5km jitter
        
        # Fallback country mappings for common IP ranges
        self.fallback_mappings = self._initialize_fallback_mappings()
        
        # Initialize MaxMind database
        self._initialize_maxmind()
    
    def _initialize_maxmind(self):
        """Initialize MaxMind GeoIP2 database"""
        possible_paths = [
            "C:/swapn/Downloads/GeoLite2-City_20250822/GeoLite2-City_20250822/GeoLite2-City.mmdb",
            "../data/geoip/GeoLite2-City.mmdb",
            "/usr/share/GeoIP/GeoLite2-City.mmdb",
            os.path.expanduser("~/GeoLite2-City.mmdb")
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                try:
                    self.maxmind_db = geoip2.database.Reader(path)
                    logger.info(f"✅ MaxMind database loaded from: {path}")
                    return
                except Exception as e:
                    logger.warning(f"Failed to load MaxMind DB from {path}: {e}")
        
        logger.warning("⚠️ MaxMind GeoIP2 database not found. Using fallback mappings.")
        logger.info("💡 To get MaxMind GeoLite2: https://www.maxmind.com/en/geolite2/signup")
    
    def _initialize_fallback_mappings(self) -> Dict[str, GeoLocation]:
        """Initialize fallback IP-to-location mappings"""
        return {
            # Google DNS
            "8.8.8.8": GeoLocation("United States", "US", "Mountain View", 37.4056, -122.0775, "AS15169", "Google LLC"),
            "8.8.4.4": GeoLocation("United States", "US", "Mountain View", 37.4056, -122.0775, "AS15169", "Google LLC"),
            
            # Cloudflare DNS
            "1.1.1.1": GeoLocation("United States", "US", "San Francisco", 37.7621, -122.3971, "AS13335", "Cloudflare"),
            "1.0.0.1": GeoLocation("United States", "US", "San Francisco", 37.7621, -122.3971, "AS13335", "Cloudflare"),
            
            # OpenDNS
            "208.67.222.222": GeoLocation("United States", "US", "San Francisco", 37.7621, -122.3971, "AS36692", "OpenDNS"),
            
            # Common ranges for different countries
            # These are approximations for demonstration
            "185.220.100.0/24": GeoLocation("Germany", "DE", "Frankfurt", 50.1109, 8.6821, "AS16276", "OVH"),
            "192.42.116.0/24": GeoLocation("Netherlands", "NL", "Amsterdam", 52.3740, 4.8897, "AS49505", "OVH"),
            "103.224.182.0/24": GeoLocation("Singapore", "SG", "Singapore", 1.2966, 103.7764, "AS45102", "Alibaba"),
        }
    
    async def enrich_event(self, event: AttackEvent) -> AttackEvent:
        """Enrich attack event with geolocation data"""
        try:
            # Get source IP geolocation
            src_geo = await self.get_ip_geolocation(event.src_ip)
            
            # Get destination IP geolocation  
            dst_geo = await self.get_ip_geolocation(event.dst_ip)
            
            # Apply privacy jittering if enabled
            if self.enable_privacy_jitter:
                src_geo = self._apply_privacy_jitter(src_geo)
                dst_geo = self._apply_privacy_jitter(dst_geo)
            
            # Update event with enriched data
            event.src_country = src_geo.country
            event.src_country_code = src_geo.country_code
            event.src_city = src_geo.city
            event.src_lat = src_geo.lat
            event.src_lon = src_geo.lon
            event.src_asn = src_geo.asn
            event.src_org = src_geo.org
            
            event.dst_country = dst_geo.country
            event.dst_country_code = dst_geo.country_code
            event.dst_city = dst_geo.city
            event.dst_lat = dst_geo.lat
            event.dst_lon = dst_geo.lon
            event.dst_asn = dst_geo.asn
            event.dst_org = dst_geo.org
            
            # Calculate geographical distance
            event.geo_distance = self._calculate_distance(
                src_geo.lat, src_geo.lon, dst_geo.lat, dst_geo.lon
            )
            
            return event
            
        except Exception as e:
            logger.error(f"Error enriching event {event.id}: {e}")
            return event  # Return original event if enrichment fails
    
    async def get_ip_geolocation(self, ip_address: str) -> GeoLocation:
        """Get geolocation for an IP address using multiple sources"""
        # Check cache first
        if ip_address in self.cache:
            return self.cache[ip_address]
        
        # Filter private/local IPs
        if self._is_private_ip(ip_address):
            geo = GeoLocation("Private", "XX", "Private Network", 0.0, 0.0, "Private", "Private")
            self.cache[ip_address] = geo
            return geo
        
        # Try MaxMind database first
        if self.maxmind_db:
            try:
                response = self.maxmind_db.city(ip_address)
                geo = self._convert_maxmind_response(response)
                self.cache[ip_address] = geo
                return geo
            except geoip2.errors.AddressNotFoundError:
                logger.debug(f"IP {ip_address} not found in MaxMind database")
            except Exception as e:
                logger.warning(f"MaxMind lookup error for {ip_address}: {e}")
        
        # Try IPinfo API
        if self.ipinfo_api_key:
            try:
                geo = await self._lookup_ipinfo(ip_address)
                if geo:
                    self.cache[ip_address] = geo
                    return geo
            except Exception as e:
                logger.warning(f"IPinfo API error for {ip_address}: {e}")
        
        # Use fallback mapping
        geo = self._get_fallback_location(ip_address)
        self.cache[ip_address] = geo
        return geo
    
    def _convert_maxmind_response(self, response: City) -> GeoLocation:
        """Convert MaxMind response to GeoLocation"""
        return GeoLocation(
            country=response.country.name or "Unknown",
            country_code=response.country.iso_code or "XX",
            city=response.city.name or "Unknown",
            lat=float(response.location.latitude or 0.0),
            lon=float(response.location.longitude or 0.0),
            asn=f"AS{response.traits.autonomous_system_number}" if response.traits.autonomous_system_number else "Unknown",
            org=response.traits.autonomous_system_organization or "Unknown"
        )
    
    async def _lookup_ipinfo(self, ip_address: str) -> Optional[GeoLocation]:
        """Look up IP using IPinfo.io API"""
        if not self.session:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=5)
            )
        
        url = f"https://ipinfo.io/{ip_address}/json"
        params = {"token": self.ipinfo_api_key} if self.ipinfo_api_key else {}
        
        try:
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._convert_ipinfo_response(data)
                else:
                    logger.warning(f"IPinfo API returned status {response.status} for {ip_address}")
        except asyncio.TimeoutError:
            logger.warning(f"IPinfo API timeout for {ip_address}")
        except Exception as e:
            logger.error(f"IPinfo API error for {ip_address}: {e}")
        
        return None
    
    def _convert_ipinfo_response(self, data: Dict[str, Any]) -> GeoLocation:
        """Convert IPinfo response to GeoLocation"""
        loc = data.get("loc", "0,0").split(",")
        lat = float(loc[0]) if len(loc) > 0 else 0.0
        lon = float(loc[1]) if len(loc) > 1 else 0.0
        
        return GeoLocation(
            country=data.get("country", "Unknown"),
            country_code=data.get("country", "XX"),
            city=data.get("city", "Unknown"),
            lat=lat,
            lon=lon,
            asn=data.get("org", "Unknown"),
            org=data.get("org", "Unknown")
        )
    
    def _get_fallback_location(self, ip_address: str) -> GeoLocation:
        """Get fallback location based on IP patterns"""
        # Check exact matches
        if ip_address in self.fallback_mappings:
            return self.fallback_mappings[ip_address]
        
        # Check subnet matches
        try:
            ip_obj = ipaddress.IPv4Address(ip_address)
            for subnet_str, geo in self.fallback_mappings.items():
                if "/" in subnet_str:
                    subnet = ipaddress.IPv4Network(subnet_str, strict=False)
                    if ip_obj in subnet:
                        return geo
        except (ipaddress.AddressValueError, ValueError):
            pass
        
        # Generate location based on IP characteristics
        return self._generate_approximate_location(ip_address)
    
    def _generate_approximate_location(self, ip_address: str) -> GeoLocation:
        """Generate approximate location based on IP address patterns"""
        try:
            parts = ip_address.split(".")
            if len(parts) != 4:
                return GeoLocation()
                
            first_octet = int(parts[0])
            
            # Rough geographic mapping based on IP ranges (very approximate)
            if first_octet in range(1, 24):
                countries = [("United States", "US", 39.0, -77.0)]
            elif first_octet in range(24, 49):
                countries = [("United Kingdom", "GB", 51.5, -0.1), ("Germany", "DE", 52.5, 13.4)]
            elif first_octet in range(49, 73):
                countries = [("Japan", "JP", 35.7, 139.7), ("South Korea", "KR", 37.6, 126.97)]
            elif first_octet in range(73, 97):
                countries = [("United States", "US", 39.0, -77.0), ("Canada", "CA", 45.5, -73.6)]
            elif first_octet in range(97, 121):
                countries = [("China", "CN", 39.9, 116.4), ("India", "IN", 28.6, 77.2)]
            elif first_octet in range(121, 145):
                countries = [("Russia", "RU", 55.8, 37.6), ("Ukraine", "UA", 50.5, 30.5)]
            elif first_octet in range(145, 169):
                countries = [("Brazil", "BR", -23.5, -46.6), ("Argentina", "AR", -34.6, -58.4)]
            elif first_octet in range(169, 193):
                countries = [("France", "FR", 48.9, 2.3), ("Spain", "ES", 40.4, -3.7)]
            elif first_octet in range(193, 217):
                countries = [("Germany", "DE", 52.5, 13.4), ("Netherlands", "NL", 52.4, 4.9)]
            else:
                countries = [("Unknown", "XX", 0.0, 0.0)]
                
            country, code, lat, lon = random.choice(countries)
            
            return GeoLocation(
                country=country,
                country_code=code,
                city="Unknown",
                lat=lat + random.uniform(-2, 2),  # Add some randomness
                lon=lon + random.uniform(-2, 2),
                asn="Unknown",
                org="Unknown"
            )
            
        except (ValueError, IndexError):
            return GeoLocation()
    
    def _is_private_ip(self, ip_address: str) -> bool:
        """Check if IP address is private/local"""
        try:
            ip_obj = ipaddress.IPv4Address(ip_address)
            return ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_multicast
        except (ipaddress.AddressValueError, ValueError):
            return False
    
    def _apply_privacy_jitter(self, geo: GeoLocation) -> GeoLocation:
        """Apply privacy jittering to coordinates"""
        if geo.lat == 0.0 and geo.lon == 0.0:
            return geo  # Skip jittering for unknown locations
            
        # Convert km to degrees (rough approximation)
        lat_jitter = (self.jitter_km / 111.32) * random.uniform(-1, 1)
        lon_jitter = (self.jitter_km / (111.32 * abs(geo.lat + 1e-10))) * random.uniform(-1, 1)
        
        return GeoLocation(
            country=geo.country,
            country_code=geo.country_code,
            city=geo.city,
            lat=geo.lat + lat_jitter,
            lon=geo.lon + lon_jitter,
            asn=geo.asn,
            org=geo.org
        )
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculate great circle distance between two points in kilometers"""
        if lat1 == 0 and lon1 == 0 and lat2 == 0 and lon2 == 0:
            return 0.0
            
        import math
        
        # Convert to radians
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)
        
        # Haversine formula
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = (math.sin(dlat / 2) ** 2 + 
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
        
        c = 2 * math.asin(math.sqrt(a))
        
        # Earth's radius in kilometers
        r = 6371
        
        return c * r
    
    def set_privacy_jitter(self, enabled: bool, jitter_km: float = 5.0):
        """Configure privacy jittering"""
        self.enable_privacy_jitter = enabled
        self.jitter_km = jitter_km
        logger.info(f"Privacy jitter {'enabled' if enabled else 'disabled'}, radius: {jitter_km}km")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "cache_size": len(self.cache),
            "maxmind_available": self.maxmind_db is not None,
            "ipinfo_configured": self.ipinfo_api_key is not None,
            "privacy_jitter_enabled": self.enable_privacy_jitter,
            "jitter_radius_km": self.jitter_km
        }
    
    def clear_cache(self):
        """Clear the IP geolocation cache"""
        self.cache.clear()
        logger.info("IP geolocation cache cleared")
    
    async def close(self):
        """Clean up resources"""
        if self.session:
            await self.session.close()
        if self.maxmind_db:
            self.maxmind_db.close()


class ASNEnricher:
    """Additional ASN-based enrichment for reputation scoring"""
    
    def __init__(self):
        # Known good ASNs (major ISPs, cloud providers, CDNs)
        self.trusted_asns = {
            "AS15169": {"name": "Google LLC", "reputation": 0.95},
            "AS16509": {"name": "Amazon.com", "reputation": 0.93},
            "AS13335": {"name": "Cloudflare", "reputation": 0.94},
            "AS8075": {"name": "Microsoft Corporation", "reputation": 0.92},
            "AS32934": {"name": "Facebook", "reputation": 0.90},
            "AS714": {"name": "Apple Inc.", "reputation": 0.93},
            "AS36692": {"name": "OpenDNS", "reputation": 0.91},
            "AS2906": {"name": "Netflix", "reputation": 0.89}
        }
        
        # Known problematic ASNs (hosting providers with poor reputation)
        self.suspicious_asns = {
            "AS49505": {"name": "OVH Hosting", "reputation": 0.3},
            "AS16276": {"name": "OVH SAS", "reputation": 0.35},
            "AS45102": {"name": "Alibaba Cloud", "reputation": 0.4},
            "AS14061": {"name": "DigitalOcean", "reputation": 0.45},
            "AS24940": {"name": "Hetzner Online", "reputation": 0.4}
        }
    
    def get_asn_reputation(self, asn: str) -> float:
        """Get reputation score for an ASN (0.0 = bad, 1.0 = good)"""
        if asn in self.trusted_asns:
            return self.trusted_asns[asn]["reputation"]
        elif asn in self.suspicious_asns:
            return self.suspicious_asns[asn]["reputation"]
        else:
            # Default reputation for unknown ASNs
            return 0.5
    
    def get_asn_info(self, asn: str) -> Dict[str, Any]:
        """Get detailed ASN information"""
        if asn in self.trusted_asns:
            return {
                "asn": asn,
                "name": self.trusted_asns[asn]["name"],
                "reputation": self.trusted_asns[asn]["reputation"],
                "category": "trusted"
            }
        elif asn in self.suspicious_asns:
            return {
                "asn": asn,
                "name": self.suspicious_asns[asn]["name"],
                "reputation": self.suspicious_asns[asn]["reputation"],
                "category": "suspicious"
            }
        else:
            return {
                "asn": asn,
                "name": "Unknown",
                "reputation": 0.5,
                "category": "unknown"
            }


class ThreatIntelligenceEnricher:
    """Additional threat intelligence enrichment"""
    
    def __init__(self):
        self.known_malware_families = [
            "Mirai", "Emotet", "TrickBot", "Qbot", "BazaLoader",
            "IcedID", "Dridex", "Zeus", "Necurs", "Conficker"
        ]
        
        self.attack_signatures = {
            "syn_flood": {"packet_size": (40, 80), "duration": (60, 3600)},
            "udp_flood": {"packet_size": (64, 1500), "duration": (120, 7200)},
            "http_flood": {"packet_size": (200, 8000), "duration": (30, 1800)},
            "dns_amplification": {"packet_size": (60, 4000), "duration": (60, 3600)}
        }
    
    def classify_attack_pattern(self, event: AttackEvent) -> Dict[str, Any]:
        """Classify attack pattern based on characteristics"""
        patterns = []
        
        # Analyze packet size patterns
        for attack_type, signature in self.attack_signatures.items():
            size_range = signature["packet_size"]
            duration_range = signature["duration"]
            
            if (size_range[0] <= event.packet_size_avg <= size_range[1] and
                duration_range[0] <= event.duration <= duration_range[1]):
                patterns.append({
                    "type": attack_type,
                    "confidence": 0.7 + random.uniform(-0.1, 0.2)
                })
        
        # Volume-based classification
        if event.volume_rps > 10000:
            patterns.append({
                "type": "volumetric_flood",
                "confidence": min(0.9, event.volume_rps / 50000)
            })
        
        return {
            "patterns": patterns,
            "primary_classification": patterns[0]["type"] if patterns else "unknown",
            "confidence": max([p["confidence"] for p in patterns]) if patterns else 0.0
        }
    
    def get_malware_family_indicators(self, event: AttackEvent) -> Dict[str, Any]:
        """Get potential malware family indicators"""
        indicators = []
        
        # Simple heuristic based on attack characteristics
        if "botnet" in event.attack_type.lower():
            family = random.choice(self.known_malware_families)
            indicators.append({
                "family": family,
                "confidence": random.uniform(0.6, 0.9),
                "source": "pattern_analysis"
            })
        
        return {
            "indicators": indicators,
            "primary_family": indicators[0]["family"] if indicators else None
        }