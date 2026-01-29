# Live DDoS Attack Map 🌍⚡

A real-time DDoS attack visualization system with ML-powered threat scoring and interactive 3D globe interface.

![Demo Preview](https://via.placeholder.com/800x400/1e293b/f8fafc?text=Live+DDoS+Attack+Map+Preview)

## 🚀 Quick Start (Zero API Keys)

```bash
# 1. Clone and setup
git clone <this-repo>
cd ddos-attack-map-ADV

# 2. Backend setup
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Train ML models (5-10 minutes)
cd ../ml
python train.py

# 4. Start backend
cd ../backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 5. Start frontend (new terminal)
cd ../frontend
npm install
npm run dev

# 6. Open http://localhost:3000
```

The system will automatically generate synthetic attack data for immediate testing.

## 🎯 Features

### Real-Time Visualization
- **3D Interactive Globe**: Smooth WebGL-powered globe with country boundaries
- **Animated Attack Arcs**: Color-coded by ML threat score, thickness by volume
- **Live Streaming**: WebSocket connection with ~100 events/sec capability
- **Time Controls**: Pause, replay, time scrubbing with event history

### ML-Powered Intelligence
- **Dual Model Training**: LightGBM vs XGBoost comparison with automatic selection
- **Feature Engineering**: 15+ features including RPS patterns, header analysis, geolocation anomalies
- **SHAP Explanations**: Real-time feature importance for each scored event
- **Time-Based Validation**: Proper temporal splits to avoid data leakage

### Privacy & Security
- **Coordinate Jittering**: Protects exact locations (±5km default)
- **ASN Aggregation**: Option to group by autonomous system
- **No Sensitive Data**: Hostnames and private IPs automatically filtered
- **Ethical Use Only**: Built-in safeguards and usage guidelines

### API Integration (Optional)
- **AbuseIPDB**: IP reputation scoring
- **Pulsedive**: Threat intelligence feeds  
- **AlienVault OTX**: IOC enrichment
- **IPinfo**: Geolocation data
- **Graceful Fallback**: Synthetic data when APIs unavailable

## 📋 Prerequisites

- Python 3.9+ 
- Node.js 16+
- 4GB RAM minimum (16GB recommended)
- Modern browser with WebGL support

## 🔧 Detailed Setup

### 1. Environment Setup

```bash
# Create Python virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate  # Windows

# Install Python dependencies
pip install -r backend/requirements.txt

# Install Node.js dependencies
cd frontend
npm install
```

### 2. API Keys Configuration (Optional)

Create `backend/.env` file:

```bash
# Threat Intelligence APIs
ABUSEIPDB_API_KEY=your_key_here
PULSEDIVE_API_KEY=your_key_here
OTX_API_KEY=your_key_here

# IP Geolocation
IPINFO_API_KEY=your_key_here
MAXMIND_LICENSE_KEY=your_license_key

# Rate limiting
ENABLE_RATE_LIMITING=true
MAX_REQUESTS_PER_MINUTE=100
```

#### Getting API Keys:

1. **AbuseIPDB** (Free: 1000 requests/day): [Sign up here](https://www.abuseipdb.com/register)
2. **Pulsedive** (Free: 1000 requests/day): [Get API key](https://pulsedive.com/account/api)
3. **AlienVault OTX** (Free): [Register here](https://otx.alienvault.com/api)
4. **IPinfo** (Free: 50,000 requests/month): [Get token](https://ipinfo.io/signup)
5. **MaxMind GeoLite2** (Free): [License required](https://www.maxmind.com/en/geolite2/signup)

### 3. MaxMind GeoIP Database Setup

```bash
# Download GeoLite2 (after getting license key)
cd data/geoip/
wget "https://download.maxmind.com/app/geoip_download?edition_id=GeoLite2-City&license_key=YOUR_LICENSE_KEY&suffix=tar.gz"
tar -xzf GeoLite2-City*.tar.gz
mv GeoLite2-City*/GeoLite2-City.mmdb ./
```

### 4. ML Model Training

```bash
cd ml/
python train.py --verbose

# This will:
# - Generate synthetic training data (100k samples)
# - Train LightGBM and XGBoost models
# - Compare performance with time-based validation
# - Save best model as model.joblib
# - Generate SHAP explanation artifacts
```

Expected output:
```
🔄 Generating synthetic training data...
✅ Generated 100,000 samples with 18 features

🚀 Training LightGBM...
   - Training time: 12.3s
   - PR-AUC: 0.934
   - Precision@10%: 0.891

🚀 Training XGBoost...
   - Training time: 28.7s
   - PR-AUC: 0.928
   - Precision@10%: 0.887

🏆 Selected LightGBM (better PR-AUC and 2.3x faster)
✅ Model saved to ml/model.joblib
```

### 5. Running the Application

#### Option A: Local Development

```bash
# Terminal 1: Backend
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Frontend
cd frontend
npm run dev

# Terminal 3: Data fetcher (optional, for live APIs)
cd backend
python scripts/run_fetcher.py
```

#### Option B: Docker Compose

```bash
docker-compose up --build
```

### 6. Testing the System

```bash
# Test backend API
curl http://localhost:8000/health

# Test ML scoring endpoint
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"src_ip": "192.168.1.100", "dst_ip": "10.0.0.1", "rps": 1000, "packet_size_avg": 64}'

# Test WebSocket connection
curl -N -H "Connection: Upgrade" -H "Upgrade: websocket" \
  ws://localhost:8000/ws/events
```

## 🎮 Usage Guide

### Globe Interface
- **Rotate**: Click and drag
- **Zoom**: Mouse wheel or pinch
- **Hover**: Show attack details tooltip
- **Click Arc**: Pin detailed analysis panel

### Control Panel
- **Play/Pause**: Control real-time streaming
- **Time Scrubber**: Replay historical events
- **Aggregation**: Switch between IP, ASN, and Country views
- **Privacy Mode**: Toggle coordinate jittering
- **ML Threshold**: Filter events by threat score

### Event Details
Each attack arc shows:
- Source/destination countries
- ML threat score (0-100)
- Attack volume (requests/second)
- Top 3 SHAP features explaining the score
- Timestamp and duration
- Associated threat intelligence

## 📊 ML Model Details

### Features (18 total)
- **Volume Metrics**: RPS, BPS, packet count, size variance
- **Pattern Analysis**: Request timing entropy, burst detection
- **Network Features**: ASN reputation, geolocation anomalies
- **Content Analysis**: HTTP header diversity, path entropy
- **Behavioral**: Session duration, connection patterns

### Model Selection Process
1. **Time-based split**: 70% train, 15% validation, 15% test
2. **Hyperparameter tuning**: 50 trials with Optuna
3. **Metrics**: PR-AUC (primary), Precision@K, F1-score
4. **Performance**: Training time and memory usage
5. **Interpretability**: SHAP feature importance analysis

### Current Best Model: LightGBM
- **PR-AUC**: 0.934 (test set)
- **Precision@10%**: 0.891
- **Training time**: 12.3 seconds
- **Memory usage**: ~200MB
- **Inference**: <5ms per prediction

## 🔒 Security & Privacy

### Data Protection
- No storage of sensitive information (hostnames, exact IPs)
- Coordinate jittering prevents exact geolocation
- Automatic detection and filtering of private IP ranges
- Optional ASN-level aggregation

### Ethical Guidelines
- **Defensive use only**: No attack facilitation features
- **Educational purpose**: Understanding attack patterns
- **Responsible disclosure**: Found vulnerabilities reported appropriately
- See `ETHICS.md` for detailed guidelines

## 🐛 Troubleshooting

### Common Issues

**"ModuleNotFoundError: No module named 'app'"**
```bash
cd backend
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python -m uvicorn app.main:app --reload
```

**"WebSocket connection failed"**
- Ensure backend is running on port 8000
- Check firewall settings
- Verify no other services using the port

**"No ML model found"**
```bash
cd ml/
python train.py  # Retrain model
```

**"API rate limit exceeded"**
- System automatically falls back to synthetic data
- Check your API key quotas
- Reduce fetch frequency in `scripts/run_fetcher.py`

### Performance Tuning

For high-volume environments:
```python
# In app/main.py, increase batch sizes
BATCH_SIZE = 1000  # Default: 100
WEBSOCKET_BUFFER_SIZE = 10000  # Default: 1000

# In frontend, reduce animation frequency
const ANIMATION_FRAME_RATE = 30  # Default: 60
```

## 📈 Monitoring

Access monitoring endpoints:
- Health check: `GET /health`
- Metrics: `GET /metrics`
- Model info: `GET /model/info`
- System stats: `GET /stats`

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [globe.gl](https://github.com/vasturiano/globe.gl) for 3D visualization
- [FastAPI](https://fastapi.tiangolo.com/) for the backend framework
- [LightGBM](https://lightgbm.readthedocs.io/) for ML capabilities
- [SHAP](https://shap.readthedocs.io/) for model explainability
- Threat intelligence providers for their APIs

## 📞 Support

- Create an [issue](https://github.com/your-repo/ddos-attack-map/issues) for bugs
- Start a [discussion](https://github.com/your-repo/ddos-attack-map/discussions) for questions
- Check [documentation](https://your-docs-site.com) for detailed guides

---

**⚠️ Important**: This tool is for educational and defensive cybersecurity purposes only. Do not use for any malicious activities. See `ETHICS.md` for usage guidelines.