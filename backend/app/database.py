"""
Database module for Live DDoS Attack Map
Handles SQLite database operations for storing attack events
"""

import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import json
import aiosqlite

from .schemas import AttackEvent, ScoredEvent

logger = logging.getLogger(__name__)

class Database:
    """Async SQLite database handler for attack events"""
    
    def __init__(self, db_path: str = "ddos_events.db"):
        self.db_path = db_path
        self.connection = None
        
    async def initialize(self):
        """Initialize database and create tables"""
        try:
            # Create database connection
            self.connection = await aiosqlite.connect(self.db_path)
            
            # Enable foreign keys and WAL mode for better performance
            await self.connection.execute("PRAGMA foreign_keys = ON")
            await self.connection.execute("PRAGMA journal_mode = WAL")
            
            # Create tables
            await self._create_tables()
            
            logger.info(f"✅ Database initialized: {self.db_path}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize database: {e}")
            raise
    
    async def _create_tables(self):
        """Create database tables"""
        
        # Events table
        events_table = """
        CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY,
            timestamp DATETIME NOT NULL,
            
            -- Network identifiers
            src_ip TEXT NOT NULL,
            dst_ip TEXT NOT NULL,
            src_port INTEGER,
            dst_port INTEGER,
            protocol TEXT,
            
            -- Attack characteristics
            attack_type TEXT NOT NULL,
            volume_rps REAL NOT NULL,
            volume_bps REAL NOT NULL,
            packet_count INTEGER,
            packet_size_avg REAL NOT NULL,
            packet_size_std REAL,
            duration REAL NOT NULL,
            
            -- Geographic data
            src_country TEXT,
            src_country_code TEXT,
            src_city TEXT,
            src_lat REAL,
            src_lon REAL,
            src_asn TEXT,
            src_org TEXT,
            
            dst_country TEXT,
            dst_country_code TEXT,
            dst_city TEXT,
            dst_lat REAL,
            dst_lon REAL,
            dst_asn TEXT,
            dst_org TEXT,
            
            geo_distance REAL,
            
            -- ML scoring results
            ml_score REAL,
            ml_prediction TEXT,
            ml_confidence REAL,
            
            -- Advanced features
            path_entropy REAL,
            user_agent_diversity REAL,
            header_anomaly_score REAL,
            asn_reputation REAL,
            ip_reputation REAL,
            confidence_score REAL,
            
            -- Metadata
            shap_features TEXT,  -- JSON
            threat_intel TEXT,   -- JSON
            raw_data TEXT,       -- JSON
            
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        # Aggregated events table for performance
        aggregated_events_table = """
        CREATE TABLE IF NOT EXISTS aggregated_events (
            id TEXT PRIMARY KEY,
            time_bucket DATETIME NOT NULL,
            src_country_code TEXT NOT NULL,
            dst_country_code TEXT NOT NULL,
            
            -- Aggregated metrics
            event_count INTEGER NOT NULL,
            total_volume_rps REAL NOT NULL,
            total_volume_bps REAL NOT NULL,
            avg_ml_score REAL NOT NULL,
            max_ml_score REAL NOT NULL,
            
            -- Attack type distribution (JSON)
            attack_types TEXT,
            
            -- Representative coordinates
            src_lat REAL,
            src_lon REAL,
            dst_lat REAL,
            dst_lon REAL,
            
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        # System metrics table
        metrics_table = """
        CREATE TABLE IF NOT EXISTS system_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME NOT NULL,
            
            -- Performance metrics
            events_processed INTEGER,
            processing_rate REAL,
            ml_predictions INTEGER,
            avg_ml_score REAL,
            
            -- System resources
            cpu_usage REAL,
            memory_usage REAL,
            active_connections INTEGER,
            
            -- API statistics
            api_calls INTEGER,
            api_failures INTEGER,
            cache_hit_rate REAL,
            
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        await self.connection.execute(events_table)
        await self.connection.execute(aggregated_events_table)
        await self.connection.execute(metrics_table)
        
        # Create indexes for performance
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_events_src_country ON events(src_country_code)",
            "CREATE INDEX IF NOT EXISTS idx_events_dst_country ON events(dst_country_code)",
            "CREATE INDEX IF NOT EXISTS idx_events_ml_score ON events(ml_score)",
            "CREATE INDEX IF NOT EXISTS idx_events_attack_type ON events(attack_type)",
            "CREATE INDEX IF NOT EXISTS idx_aggregated_time_bucket ON aggregated_events(time_bucket)",
            "CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON system_metrics(timestamp)"
        ]
        
        for index in indexes:
            await self.connection.execute(index)
        
        await self.connection.commit()
    
    async def store_event(self, event: ScoredEvent):
        """Store a scored attack event"""
        try:
            query = """
            INSERT OR REPLACE INTO events (
                id, timestamp, src_ip, dst_ip, src_port, dst_port, protocol,
                attack_type, volume_rps, volume_bps, packet_count, packet_size_avg, packet_size_std,
                duration, src_country, src_country_code, src_city, src_lat, src_lon, src_asn, src_org,
                dst_country, dst_country_code, dst_city, dst_lat, dst_lon, dst_asn, dst_org,
                geo_distance, ml_score, ml_prediction, ml_confidence, path_entropy, user_agent_diversity,
                header_anomaly_score, asn_reputation, ip_reputation, confidence_score, shap_features,
                threat_intel, raw_data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            values = (
                event.id, event.timestamp, event.src_ip, event.dst_ip, event.src_port, event.dst_port,
                event.protocol, event.attack_type, event.volume_rps, event.volume_bps, event.packet_count,
                event.packet_size_avg, event.packet_size_std, event.duration, event.src_country,
                event.src_country_code, event.src_city, event.src_lat, event.src_lon, event.src_asn,
                event.src_org, event.dst_country, event.dst_country_code, event.dst_city, event.dst_lat,
                event.dst_lon, event.dst_asn, event.dst_org, event.geo_distance, event.ml_score,
                event.ml_prediction, event.ml_confidence, event.path_entropy, event.user_agent_diversity,
                event.header_anomaly_score, event.asn_reputation, event.ip_reputation, event.confidence_score,
                json.dumps(event.shap_features) if event.shap_features else None,
                json.dumps(event.threat_intel) if event.threat_intel else None,
                json.dumps(event.raw_data) if event.raw_data else None
            )
            
            await self.connection.execute(query, values)
            await self.connection.commit()
            
        except Exception as e:
            logger.error(f"Failed to store event {event.id}: {e}")
    
    async def get_recent_events(self, limit: int = 100, hours: int = 24) -> List[Dict[str, Any]]:
        """Get recent events from database"""
        try:
            cutoff_time = datetime.utcnow() - timedelta(hours=hours)
            
            query = """
            SELECT id, timestamp, src_ip, dst_ip, src_country_code, dst_country_code,
                   src_lat, src_lon, dst_lat, dst_lon, attack_type, volume_rps, volume_bps,
                   ml_score, ml_prediction, shap_features, threat_intel
            FROM events 
            WHERE timestamp >= ?
            ORDER BY timestamp DESC
            LIMIT ?
            """
            
            async with self.connection.execute(query, (cutoff_time, limit)) as cursor:
                rows = await cursor.fetchall()
                
                events = []
                for row in rows:
                    event_data = {
                        'id': row[0],
                        'timestamp': row[1],
                        'src_ip': row[2],
                        'dst_ip': row[3],
                        'src_country_code': row[4],
                        'dst_country_code': row[5],
                        'src_lat': row[6],
                        'src_lon': row[7],
                        'dst_lat': row[8],
                        'dst_lon': row[9],
                        'attack_type': row[10],
                        'volume_rps': row[11],
                        'volume_bps': row[12],
                        'ml_score': row[13],
                        'ml_prediction': row[14],
                        'shap_features': json.loads(row[15]) if row[15] else {},
                        'threat_intel': json.loads(row[16]) if row[16] else {}
                    }
                    events.append(event_data)
                
                return events
                
        except Exception as e:
            logger.error(f"Failed to get recent events: {e}")
            return []
    
    async def get_event_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get event statistics for specified time period"""
        try:
            cutoff_time = datetime.utcnow() - timedelta(hours=hours)
            
            # Total events
            total_query = "SELECT COUNT(*) FROM events WHERE timestamp >= ?"
            async with self.connection.execute(total_query, (cutoff_time,)) as cursor:
                total_events = (await cursor.fetchone())[0]
            
            # Attack type distribution
            attack_type_query = """
            SELECT attack_type, COUNT(*) as count 
            FROM events 
            WHERE timestamp >= ? 
            GROUP BY attack_type 
            ORDER BY count DESC
            """
            async with self.connection.execute(attack_type_query, (cutoff_time,)) as cursor:
                attack_types = [{'type': row[0], 'count': row[1]} for row in await cursor.fetchall()]
            
            # Top source countries
            src_country_query = """
            SELECT src_country_code, COUNT(*) as count 
            FROM events 
            WHERE timestamp >= ? AND src_country_code IS NOT NULL
            GROUP BY src_country_code 
            ORDER BY count DESC 
            LIMIT 10
            """
            async with self.connection.execute(src_country_query, (cutoff_time,)) as cursor:
                src_countries = [{'country': row[0], 'count': row[1]} for row in await cursor.fetchall()]
            
            # Top destination countries
            dst_country_query = """
            SELECT dst_country_code, COUNT(*) as count 
            FROM events 
            WHERE timestamp >= ? AND dst_country_code IS NOT NULL
            GROUP BY dst_country_code 
            ORDER BY count DESC 
            LIMIT 10
            """
            async with self.connection.execute(dst_country_query, (cutoff_time,)) as cursor:
                dst_countries = [{'country': row[0], 'count': row[1]} for row in await cursor.fetchall()]
            
            # ML score statistics
            ml_stats_query = """
            SELECT 
                AVG(ml_score) as avg_score,
                COUNT(CASE WHEN ml_score > 0.7 THEN 1 END) as high_risk_count,
                COUNT(CASE WHEN ml_prediction = 'attack' THEN 1 END) as predicted_attacks
            FROM events 
            WHERE timestamp >= ?
            """
            async with self.connection.execute(ml_stats_query, (cutoff_time,)) as cursor:
                ml_stats = await cursor.fetchone()
            
            # Volume statistics
            volume_stats_query = """
            SELECT 
                AVG(volume_rps) as avg_rps,
                MAX(volume_rps) as max_rps,
                SUM(volume_rps * duration) as total_requests,
                AVG(volume_bps) as avg_bps,
                MAX(volume_bps) as max_bps
            FROM events 
            WHERE timestamp >= ?
            """
            async with self.connection.execute(volume_stats_query, (cutoff_time,)) as cursor:
                volume_stats = await cursor.fetchone()
            
            # Hourly distribution
            hourly_query = """
            SELECT 
                strftime('%H', timestamp) as hour,
                COUNT(*) as count
            FROM events 
            WHERE timestamp >= ?
            GROUP BY hour
            ORDER BY hour
            """
            async with self.connection.execute(hourly_query, (cutoff_time,)) as cursor:
                hourly_dist = [{'hour': int(row[0]), 'count': row[1]} for row in await cursor.fetchall()]
            
            return {
                'time_period_hours': hours,
                'total_events': total_events,
                'attack_types': attack_types,
                'top_source_countries': src_countries,
                'top_destination_countries': dst_countries,
                'ml_statistics': {
                    'avg_score': float(ml_stats[0]) if ml_stats[0] else 0.0,
                    'high_risk_count': ml_stats[1],
                    'predicted_attacks': ml_stats[2],
                    'high_risk_percentage': (ml_stats[1] / max(total_events, 1)) * 100
                },
                'volume_statistics': {
                    'avg_rps': float(volume_stats[0]) if volume_stats[0] else 0.0,
                    'max_rps': float(volume_stats[1]) if volume_stats[1] else 0.0,
                    'total_requests': float(volume_stats[2]) if volume_stats[2] else 0.0,
                    'avg_bps': float(volume_stats[3]) if volume_stats[3] else 0.0,
                    'max_bps': float(volume_stats[4]) if volume_stats[4] else 0.0
                },
                'hourly_distribution': hourly_dist
            }
            
        except Exception as e:
            logger.error(f"Failed to get event stats: {e}")
            return {'error': str(e)}
    
    async def get_metrics(self) -> Dict[str, Any]:
        """Get system metrics"""
        try:
            # Get recent event count
            one_hour_ago = datetime.utcnow() - timedelta(hours=1)
            
            events_query = """
            SELECT 
                COUNT(*) as total_events,
                COUNT(CASE WHEN timestamp >= ? THEN 1 END) as events_last_hour,
                AVG(ml_score) as avg_ml_score
            FROM events
            """
            
            async with self.connection.execute(events_query, (one_hour_ago,)) as cursor:
                metrics = await cursor.fetchone()
            
            # Get attack type distribution
            attack_types_query = """
            SELECT attack_type, COUNT(*) as count
            FROM events
            WHERE timestamp >= ?
            GROUP BY attack_type
            ORDER BY count DESC
            LIMIT 5
            """
            
            async with self.connection.execute(attack_types_query, (one_hour_ago,)) as cursor:
                attack_types = [{'type': row[0], 'count': row[1]} for row in await cursor.fetchall()]
            
            # Get top countries
            countries_query = """
            SELECT src_country_code, COUNT(*) as count
            FROM events
            WHERE timestamp >= ? AND src_country_code IS NOT NULL
            GROUP BY src_country_code
            ORDER BY count DESC
            LIMIT 5
            """
            
            async with self.connection.execute(countries_query, (one_hour_ago,)) as cursor:
                countries = [{'country': row[0], 'count': row[1]} for row in await cursor.fetchall()]
            
            return {
                'total_events': metrics[0],
                'events_last_hour': metrics[1], 
                'avg_ml_score': float(metrics[2]) if metrics[2] else 0.0,
                'top_attack_types': attack_types,
                'top_countries': countries
            }
            
        except Exception as e:
            logger.error(f"Failed to get metrics: {e}")
            return {}
    
    async def store_aggregated_events(self, time_bucket: datetime, 
                                    aggregated_data: List[Dict[str, Any]]):
        """Store aggregated events for performance"""
        try:
            query = """
            INSERT OR REPLACE INTO aggregated_events (
                id, time_bucket, src_country_code, dst_country_code,
                event_count, total_volume_rps, total_volume_bps, avg_ml_score, max_ml_score,
                attack_types, src_lat, src_lon, dst_lat, dst_lon
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            for data in aggregated_data:
                values = (
                    data['id'], time_bucket, data['src_country_code'], data['dst_country_code'],
                    data['event_count'], data['total_volume_rps'], data['total_volume_bps'],
                    data['avg_ml_score'], data['max_ml_score'],
                    json.dumps(data['attack_types']), data['src_lat'], data['src_lon'],
                    data['dst_lat'], data['dst_lon']
                )
                
                await self.connection.execute(query, values)
            
            await self.connection.commit()
            
        except Exception as e:
            logger.error(f"Failed to store aggregated events: {e}")
    
    async def get_aggregated_events(self, start_time: datetime, end_time: datetime,
                                  country_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get aggregated events for efficient visualization"""
        try:
            query = """
            SELECT id, time_bucket, src_country_code, dst_country_code,
                   event_count, total_volume_rps, total_volume_bps, avg_ml_score, max_ml_score,
                   attack_types, src_lat, src_lon, dst_lat, dst_lon
            FROM aggregated_events
            WHERE time_bucket BETWEEN ? AND ?
            """
            params = [start_time, end_time]
            
            if country_filter:
                query += " AND (src_country_code = ? OR dst_country_code = ?)"
                params.extend([country_filter, country_filter])
            
            query += " ORDER BY time_bucket DESC, total_volume_rps DESC"
            
            async with self.connection.execute(query, params) as cursor:
                rows = await cursor.fetchall()
                
                events = []
                for row in rows:
                    event_data = {
                        'id': row[0],
                        'time_bucket': row[1],
                        'src_country_code': row[2],
                        'dst_country_code': row[3],
                        'event_count': row[4],
                        'total_volume_rps': row[5],
                        'total_volume_bps': row[6],
                        'avg_ml_score': row[7],
                        'max_ml_score': row[8],
                        'attack_types': json.loads(row[9]) if row[9] else {},
                        'src_lat': row[10],
                        'src_lon': row[11],
                        'dst_lat': row[12],
                        'dst_lon': row[13]
                    }
                    events.append(event_data)
                
                return events
                
        except Exception as e:
            logger.error(f"Failed to get aggregated events: {e}")
            return []
    
    async def cleanup_old_events(self, days_to_keep: int = 30):
        """Clean up old events to manage database size"""
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)
            
            # Delete old events
            delete_query = "DELETE FROM events WHERE timestamp < ?"
            await self.connection.execute(delete_query, (cutoff_date,))
            
            # Delete old aggregated events
            delete_agg_query = "DELETE FROM aggregated_events WHERE time_bucket < ?"
            await self.connection.execute(delete_agg_query, (cutoff_date,))
            
            # Delete old metrics
            delete_metrics_query = "DELETE FROM system_metrics WHERE timestamp < ?"
            await self.connection.execute(delete_metrics_query, (cutoff_date,))
            
            await self.connection.commit()
            
            # Vacuum to reclaim space
            await self.connection.execute("VACUUM")
            
            logger.info(f"Cleaned up events older than {days_to_keep} days")
            
        except Exception as e:
            logger.error(f"Failed to cleanup old events: {e}")
    
    async def store_system_metrics(self, metrics_data: Dict[str, Any]):
        """Store system performance metrics"""
        try:
            query = """
            INSERT INTO system_metrics (
                timestamp, events_processed, processing_rate, ml_predictions, avg_ml_score,
                cpu_usage, memory_usage, active_connections, api_calls, api_failures, cache_hit_rate
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            
            values = (
                datetime.utcnow(),
                metrics_data.get('events_processed', 0),
                metrics_data.get('processing_rate', 0.0),
                metrics_data.get('ml_predictions', 0),
                metrics_data.get('avg_ml_score', 0.0),
                metrics_data.get('cpu_usage', 0.0),
                metrics_data.get('memory_usage', 0.0),
                metrics_data.get('active_connections', 0),
                metrics_data.get('api_calls', 0),
                metrics_data.get('api_failures', 0),
                metrics_data.get('cache_hit_rate', 0.0)
            )
            
            await self.connection.execute(query, values)
            await self.connection.commit()
            
        except Exception as e:
            logger.error(f"Failed to store system metrics: {e}")
    
    async def get_system_metrics_history(self, hours: int = 24) -> List[Dict[str, Any]]:
        """Get system metrics history"""
        try:
            cutoff_time = datetime.utcnow() - timedelta(hours=hours)
            
            query = """
            SELECT timestamp, events_processed, processing_rate, ml_predictions, avg_ml_score,
                   cpu_usage, memory_usage, active_connections, api_calls, api_failures, cache_hit_rate
            FROM system_metrics
            WHERE timestamp >= ?
            ORDER BY timestamp DESC
            """
            
            async with self.connection.execute(query, (cutoff_time,)) as cursor:
                rows = await cursor.fetchall()
                
                metrics = []
                for row in rows:
                    metric_data = {
                        'timestamp': row[0],
                        'events_processed': row[1],
                        'processing_rate': row[2],
                        'ml_predictions': row[3],
                        'avg_ml_score': row[4],
                        'cpu_usage': row[5],
                        'memory_usage': row[6],
                        'active_connections': row[7],
                        'api_calls': row[8],
                        'api_failures': row[9],
                        'cache_hit_rate': row[10]
                    }
                    metrics.append(metric_data)
                
                return metrics
                
        except Exception as e:
            logger.error(f"Failed to get system metrics history: {e}")
            return []
    
    async def get_database_info(self) -> Dict[str, Any]:
        """Get database information and statistics"""
        try:
            # Table sizes
            tables = ['events', 'aggregated_events', 'system_metrics']
            table_info = {}
            
            for table in tables:
                count_query = f"SELECT COUNT(*) FROM {table}"
                async with self.connection.execute(count_query) as cursor:
                    count = (await cursor.fetchone())[0]
                table_info[table] = count
            
            # Database file size (if accessible)
            import os
            try:
                db_size = os.path.getsize(self.db_path)
            except:
                db_size = 0
            
            # Oldest and newest event timestamps
            timestamp_query = """
            SELECT MIN(timestamp) as oldest, MAX(timestamp) as newest
            FROM events
            """
            async with self.connection.execute(timestamp_query) as cursor:
                timestamps = await cursor.fetchone()
            
            return {
                'database_path': self.db_path,
                'database_size_bytes': db_size,
                'database_size_mb': round(db_size / (1024 * 1024), 2),
                'table_counts': table_info,
                'oldest_event': timestamps[0],
                'newest_event': timestamps[1],
                'total_events': table_info.get('events', 0)
            }
            
        except Exception as e:
            logger.error(f"Failed to get database info: {e}")
            return {'error': str(e)}
    
    async def close(self):
        """Close database connection"""
        if self.connection:
            await self.connection.close()
            logger.info("Database connection closed")


class DatabaseAggregator:
    """Handles data aggregation for performance optimization"""
    
    def __init__(self, db: Database):
        self.db = db
        
    async def aggregate_hourly_events(self, target_hour: datetime):
        """Aggregate events by hour for efficient querying"""
        try:
            # Define hour boundaries
            hour_start = target_hour.replace(minute=0, second=0, microsecond=0)
            hour_end = hour_start + timedelta(hours=1)
            
            # Query events for this hour
            query = """
            SELECT src_country_code, dst_country_code, src_lat, src_lon, dst_lat, dst_lon,
                   COUNT(*) as event_count,
                   SUM(volume_rps) as total_rps,
                   SUM(volume_bps) as total_bps,
                   AVG(ml_score) as avg_ml_score,
                   MAX(ml_score) as max_ml_score,
                   attack_type
            FROM events
            WHERE timestamp BETWEEN ? AND ?
              AND src_country_code IS NOT NULL 
              AND dst_country_code IS NOT NULL
            GROUP BY src_country_code, dst_country_code, attack_type
            """
            
            async with self.db.connection.execute(query, (hour_start, hour_end)) as cursor:
                rows = await cursor.fetchall()
                
                # Group by country pairs
                country_pairs = {}
                
                for row in rows:
                    src_country = row[0]
                    dst_country = row[1]
                    attack_type = row[11]
                    
                    key = f"{src_country}-{dst_country}"
                    
                    if key not in country_pairs:
                        country_pairs[key] = {
                            'id': f"{key}-{hour_start.isoformat()}",
                            'src_country_code': src_country,
                            'dst_country_code': dst_country,
                            'src_lat': row[2],
                            'src_lon': row[3],
                            'dst_lat': row[4],
                            'dst_lon': row[5],
                            'event_count': 0,
                            'total_volume_rps': 0.0,
                            'total_volume_bps': 0.0,
                            'avg_ml_score': 0.0,
                            'max_ml_score': 0.0,
                            'attack_types': {}
                        }
                    
                    # Accumulate data
                    pair = country_pairs[key]
                    pair['event_count'] += row[6]
                    pair['total_volume_rps'] += row[7]
                    pair['total_volume_bps'] += row[8]
                    pair['max_ml_score'] = max(pair['max_ml_score'], row[10])
                    
                    if attack_type not in pair['attack_types']:
                        pair['attack_types'][attack_type] = 0
                    pair['attack_types'][attack_type] += row[6]
                
                # Calculate weighted averages
                for pair in country_pairs.values():
                    if pair['event_count'] > 0:
                        pair['avg_ml_score'] = pair['avg_ml_score'] / pair['event_count']
                
                # Store aggregated data
                if country_pairs:
                    await self.db.store_aggregated_events(hour_start, list(country_pairs.values()))
                    logger.info(f"Aggregated {len(country_pairs)} country pairs for hour {hour_start}")
                
        except Exception as e:
            logger.error(f"Failed to aggregate hourly events: {e}")
    
    async def run_aggregation_job(self):
        """Run periodic aggregation job"""
        try:
            # Aggregate last 2 hours (to handle any late-arriving data)
            current_hour = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
            
            for hours_back in range(2):
                target_hour = current_hour - timedelta(hours=hours_back)
                await self.aggregate_hourly_events(target_hour)
                
            logger.info("Hourly aggregation job completed")
            
        except Exception as e:
            logger.error(f"Aggregation job failed: {e}")