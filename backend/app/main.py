"""
FastAPI main application for Live DDoS Attack Map
Handles WebSocket streaming, REST endpoints, and real-time event processing
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
from pydantic import BaseModel

from .ingest import AttackDataIngestor, SyntheticDataGenerator
from .enrich import IPEnricher
from .model_server import MLModelServer
from .schemas import AttackEvent, ScoredEvent, SystemMetrics
from .database import Database

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances
db = None
ingestor = None
enricher = None
model_server = None
synthetic_generator = None

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.event_buffer: List[ScoredEvent] = []
        self.buffer_size = 1000
        
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(f"WebSocket connected. Active connections: {len(self.active_connections)}")
        
    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info(f"WebSocket disconnected. Active connections: {len(self.active_connections)}")
        
    async def send_event(self, event: ScoredEvent):
        """Send event to all connected clients"""
        if not self.active_connections:
            return
            
        event_data = {
            "id": event.id,
            "timestamp": event.timestamp.isoformat(),
            "src_ip": event.src_ip,
            "dst_ip": event.dst_ip,
            "src_country": event.src_country,
            "dst_country": event.dst_country,
            "src_lat": event.src_lat,
            "src_lon": event.src_lon,
            "dst_lat": event.dst_lat,
            "dst_lon": event.dst_lon,
            "ml_score": event.ml_score,
            "attack_type": event.attack_type,
            "volume_rps": event.volume_rps,
            "volume_bps": event.volume_bps,
            "shap_features": event.shap_features,
            "threat_intel": event.threat_intel
        }
        
        message = json.dumps(event_data)
        
        # Send to all connections, remove failed ones
        disconnected = set()
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.warning(f"Failed to send to WebSocket: {e}")
                disconnected.add(connection)
                
        # Clean up disconnected clients
        self.active_connections -= disconnected
        
    def add_to_buffer(self, event: ScoredEvent):
        """Add event to buffer for new connections"""
        self.event_buffer.append(event)
        if len(self.event_buffer) > self.buffer_size:
            self.event_buffer.pop(0)


manager = ConnectionManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    global db, ingestor, enricher, model_server, synthetic_generator
    
    # Startup
    logger.info("🚀 Starting Live DDoS Attack Map...")
    
    # Initialize database
    db = Database()
    await db.initialize()
    
    # Initialize components
    enricher = IPEnricher()
    model_server = MLModelServer()
    await model_server.load_model()
    
    ingestor = AttackDataIngestor()
    synthetic_generator = SyntheticDataGenerator()
    
    # Start background tasks
    asyncio.create_task(event_processing_loop())
    asyncio.create_task(synthetic_data_loop())
    
    logger.info("✅ Application started successfully")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down...")
    if db:
        await db.close()

# Create FastAPI app with lifespan
app = FastAPI(
    title="Live DDoS Attack Map API",
    description="Real-time DDoS attack visualization with ML-powered threat scoring",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for requests
class ScoreRequest(BaseModel):
    src_ip: str
    dst_ip: str
    rps: float
    packet_size_avg: float
    duration: Optional[float] = 60.0
    path_entropy: Optional[float] = 0.0

class SystemStatus(BaseModel):
    status: str
    uptime: str
    active_connections: int
    events_processed: int
    ml_model_loaded: bool

# Background event processing
async def event_processing_loop():
    """Main event processing loop"""
    logger.info("Starting event processing loop...")
    
    while True:
        try:
            # Fetch new events from APIs (if available)
            raw_events = await ingestor.fetch_recent_events()
            
            # Process each event
            for raw_event in raw_events:
                # Enrich with geolocation
                enriched_event = await enricher.enrich_event(raw_event)
                
                # Score with ML model
                scored_event = await model_server.score_event(enriched_event)
                
                # Store in database
                await db.store_event(scored_event)
                
                # Add to buffer and send to WebSocket clients
                manager.add_to_buffer(scored_event)
                await manager.send_event(scored_event)
                
        except Exception as e:
            logger.error(f"Error in event processing loop: {e}")
            
        # Wait before next iteration
        await asyncio.sleep(5)

async def synthetic_data_loop():
    """Generate synthetic data when no real data is available"""
    logger.info("Starting synthetic data generator...")
    
    while True:
        try:
            # Generate synthetic events
            synthetic_events = await synthetic_generator.generate_events(batch_size=2)
            
            for raw_event in synthetic_events:
                # Enrich with geolocation
                enriched_event = await enricher.enrich_event(raw_event)
                
                # Score with ML model
                scored_event = await model_server.score_event(enriched_event)
                
                # Store and broadcast
                await db.store_event(scored_event)
                manager.add_to_buffer(scored_event)
                await manager.send_event(scored_event)
                
        except Exception as e:
            logger.error(f"Error in synthetic data loop: {e}")
            
        # Generate events every 2 seconds
        await asyncio.sleep(2)

# REST Endpoints from main.py
@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Live DDoS Attack Map API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "components": {
            "database": "connected" if db else "disconnected",
            "ml_model": "loaded" if model_server and model_server.model else "not_loaded",
            "enricher": "ready" if enricher else "not_ready"
        }
    }

@app.get("/metrics")
async def get_metrics():
    """System metrics endpoint"""
    if not db:
        raise HTTPException(status_code=503, detail="Database not available")
        
    metrics = await db.get_metrics()
    return {
        "events_total": metrics.get("total_events", 0),
        "events_last_hour": metrics.get("events_last_hour", 0),
        "avg_ml_score": metrics.get("avg_ml_score", 0.0),
        "top_attack_types": metrics.get("top_attack_types", []),
        "top_countries": metrics.get("top_countries", []),
        "active_websockets": len(manager.active_connections)
    }

@app.post("/score")
async def score_attack(request: ScoreRequest):
    """Manual attack scoring endpoint"""
    if not model_server or not model_server.model:
        raise HTTPException(status_code=503, detail="ML model not available")
        
    # Create attack event from request
    attack_event = AttackEvent(
        id=str(uuid.uuid4()),
        timestamp=datetime.utcnow(),
        src_ip=request.src_ip,
        dst_ip=request.dst_ip,
        volume_rps=request.rps,
        packet_size_avg=request.packet_size_avg,
        duration=request.duration,
        path_entropy=request.path_entropy,
        attack_type="manual_test",
        raw_data={}
    )
    
    # Enrich and score
    enriched_event = await enricher.enrich_event(attack_event)
    scored_event = await model_server.score_event(enriched_event)
    
    return {
        "ml_score": scored_event.ml_score,
        "prediction": "attack" if scored_event.ml_score > 0.5 else "benign",
        "confidence": abs(scored_event.ml_score - 0.5) * 2,
        "shap_features": scored_event.shap_features,
        "geolocation": {
            "src_country": scored_event.src_country,
            "dst_country": scored_event.dst_country
        }
    }

@app.get("/events/recent")
async def get_recent_events(limit: int = 100):
    """Get recent events from database"""
    if not db:
        raise HTTPException(status_code=503, detail="Database not available")
        
    events = await db.get_recent_events(limit=limit)
    return {
        "events": events,
        "count": len(events)
    }

@app.get("/events/stats")
async def get_event_stats(hours: int = 24):
    """Get event statistics for specified time period"""
    if not db:
        raise HTTPException(status_code=503, detail="Database not available")
        
    stats = await db.get_event_stats(hours=hours)
    return stats

@app.get("/model/info")
async def get_model_info():
    """Get ML model information"""
    if not model_server or not model_server.model:
        raise HTTPException(status_code=503, detail="ML model not available")
        
    return await model_server.get_model_info()

# WebSocket endpoint
@app.websocket("/ws/events")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time events"""
    await manager.connect(websocket)
    
    try:
        # Send recent events to new connection
        for event in manager.event_buffer[-50:]:  # Last 50 events
            await websocket.send_text(json.dumps({
                "id": event.id,
                "timestamp": event.timestamp.isoformat(),
                "src_ip": event.src_ip,
                "dst_ip": event.dst_ip,
                "src_country": event.src_country,
                "dst_country": event.dst_country,
                "src_lat": event.src_lat,
                "src_lon": event.src_lon,
                "dst_lat": event.dst_lat,
                "dst_lon": event.dst_lon,
                "ml_score": event.ml_score,
                "attack_type": event.attack_type,
                "volume_rps": event.volume_rps,
                "volume_bps": event.volume_bps,
                "shap_features": event.shap_features,
                "threat_intel": event.threat_intel
            }))
            await asyncio.sleep(0.1)  # Small delay to prevent overwhelming
        
        # Keep connection alive
        while True:
            # Receive any client messages (ping/pong)
            try:
                message = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                if message == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                # No message received, continue
                pass
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)

# Mount static files (if serving frontend)
# app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )