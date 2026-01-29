import React, { useState, useEffect, useCallback, useRef, useMemo, Suspense } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, Stats } from '@react-three/drei';
import * as THREE from 'three';
import { gsap } from 'gsap'; // Add this line
import {
  ChevronRight, Play, Pause, Settings, RotateCcw,
  Shield, Wifi, WifiOff, Activity, Target, Clock,
  Info, AlertTriangle, Database, Cpu, Globe2,
  TrendingUp, Users, Server, Zap, Eye, EyeOff
} from 'lucide-react';
import { Html, useProgress } from '@react-three/drei';
import { motion, AnimatePresence } from 'framer-motion';
// import React, { useEffect, useRef, useState } from "react";
import LoaderOverlay from "./LoaderOverlay";


// Enhanced WebSocket service with better API integration
class EnhancedWebSocketService {
  constructor() {
    this.ws = null;
    this.handlers = {};
    this.isConnected = false;
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 2;
    this.reconnectTimer = null;
    this.eventIdCounter = 0;
    this.isFallbackMode = false; // Add this flag
    this.mockInterval = null;
  }

  async connect() {
    try {
      console.log('🔗 Attempting WebSocket connection...');

      // Try to connect to real WebSocket first
      const wsUrl = process.env.NODE_ENV === 'development'
        ? 'ws://localhost:8000/ws/events'
        : `ws://${window.location.host}/ws/events`;

      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        console.log('✅ WebSocket connected successfully');
        this.isConnected = true;
        this.isFallbackMode = false; // Real connection
        this.reconnectAttempts = 0;
        this.handlers.connect?.();
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.handlers.event?.(data);
        } catch (error) {
          console.error('Error parsing WebSocket message:', error);
        }
      };

      this.ws.onclose = () => {
        console.log('❌ WebSocket disconnected');
        this.isConnected = false;
        this.handlers.disconnect?.();
        this._scheduleReconnect();
      };

      this.ws.onerror = (error) => {
        console.error('⚠️ WebSocket error:', error);
        this.isConnected = false;
        this.handlers.error?.(error);
        this._fallbackToMockData();
      };

    } catch (error) {
      console.error('Failed to establish WebSocket connection:', error);
      this._fallbackToMockData();
    }
  }


  _scheduleReconnect() {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      this.reconnectAttempts++;
      const delay = Math.min(1000 * Math.pow(2, this.reconnectAttempts), 30000);

      console.log(`🔄 Scheduling reconnect attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts} in ${delay}ms`);

      this.reconnectTimer = setTimeout(() => {
        this.connect();
      }, delay);
    } else {
      console.log('💀 Max reconnect attempts reached, falling back to mock data');
      this._fallbackToMockData();
    }
  }

  _fallbackToMockData() {
    console.log('🎭 Starting mock data fallback...');
    this.isFallbackMode = true; // Set fallback mode

    setTimeout(() => {
      this.isConnected = false; // Keep this false for mock data
      this.handlers.connect?.(); // This just triggers UI updates
      this._startMockData();
    }, 300);
  }

  // Add method to check if in real connection mode
  isRealConnection() {
    return this.isConnected && !this.isFallbackMode;
  }

  // Add method to get connection status
  getConnectionStatus() {
    if (this.isRealConnection()) return 'Live';
    if (this.isFallbackMode) return 'Mock Data';
    if (this.reconnectAttempts > 0) return 'Reconnecting...';
    return 'Disconnected';
  }

  _startMockData() {
    // Generate first event immediately
    const firstEvent = this._generateMockEvent();
    setTimeout(() => this.handlers.event?.(firstEvent), 200);

    // Then start regular interval
    const mockInterval = setInterval(() => {
      const mockEvent = this._generateMockEvent();
      this.handlers.event?.(mockEvent);
    }, 1000 + Math.random() * 1500); // Faster generation: 1-2.5 seconds

    this.mockInterval = mockInterval;
  }

  _generateMockEvent() {
    const countries = [
      { name: 'China', code: 'CN', lat: 35.8617, lon: 104.1954 },
      { name: 'Russia', code: 'RU', lat: 61.5240, lon: 105.3188 },
      { name: 'United States', code: 'US', lat: 37.0902, lon: -95.7129 },
      { name: 'Brazil', code: 'BR', lat: -14.2350, lon: -51.9253 },
      { name: 'India', code: 'IN', lat: 20.5937, lon: 78.9629 },
      { name: 'Germany', code: 'DE', lat: 51.1657, lon: 10.4515 },
      { name: 'Japan', code: 'JP', lat: 36.2048, lon: 138.2529 },
      { name: 'Australia', code: 'AU', lat: -25.2744, lon: 133.7751 },
      { name: 'France', code: 'FR', lat: 46.6032, lon: 1.8883 },
      { name: 'United Kingdom', code: 'GB', lat: 55.3781, lon: -3.4360 }
    ];

    const src = countries[Math.floor(Math.random() * countries.length)];
    let dst = countries[Math.floor(Math.random() * countries.length)];
    while (dst.code === src.code) {
      dst = countries[Math.floor(Math.random() * countries.length)];
    }

    this.eventIdCounter++;
    return {
      id: `attack_${Date.now()}_${this.eventIdCounter}`,
      timestamp: new Date().toISOString(),
      src_ip: `${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`,
      dst_ip: `${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`,
      src_lat: src.lat + (Math.random() - 0.5) * 8,
      src_lon: src.lon + (Math.random() - 0.5) * 8,
      dst_lat: dst.lat + (Math.random() - 0.5) * 8,
      dst_lon: dst.lon + (Math.random() - 0.5) * 8,
      src_country: src.name,
      dst_country: dst.name,
      src_country_code: src.code,
      dst_country_code: dst.code,
      ml_score: Math.random(),
      attack_type: ['volumetric', 'protocol', 'application', 'reflection'][Math.floor(Math.random() * 4)],
      volume_rps: Math.floor(Math.random() * 15000) + 500
    };
  }

  onConnect(handler) { this.handlers.connect = handler; }
  onDisconnect(handler) { this.handlers.disconnect = handler; }
  onEvent(handler) { this.handlers.event = handler; }
  onError(handler) { this.handlers.error = handler; }

  disconnect() {
    console.log('🔌 Disconnecting WebSocket...');

    if (this.mockInterval) {
      clearInterval(this.mockInterval);
      this.mockInterval = null;
    }

    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }

    this.isConnected = false;
  }
}

// Enhanced API Service
class EnhancedApiService {
  constructor() {
    this.baseUrl = process.env.NODE_ENV === 'development'
      ? 'http://localhost:8000'
      : `http://${window.location.host}`;
    this.cache = new Map();
    this.cacheTimeout = 30000;
    this.isHealthy = null; // Track actual API health
  }

  async _request(endpoint, options = {}) {
    const url = `${this.baseUrl}${endpoint}`;
    const cacheKey = `${options.method || 'GET'}:${url}`;

    // Check cache for GET requests
    if ((!options.method || options.method === 'GET') && this.cache.has(cacheKey)) {
      const cached = this.cache.get(cacheKey);
      if (Date.now() - cached.timestamp < this.cacheTimeout) {
        return cached.data;
      }
      this.cache.delete(cacheKey);
    }

    try {
      const response = await fetch(url, {
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        ...options
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }

      const data = await response.json();
      this.isHealthy = true; // API is working

      // Cache successful GET requests
      if ((!options.method || options.method === 'GET') && cacheKey) {
        this.cache.set(cacheKey, {
          data,
          timestamp: Date.now()
        });
      }

      return data;
    } catch (error) {
      this.isHealthy = false; // API is not working
      console.warn(`API request failed: ${url}`, error);
      return this._getMockData(endpoint);
    }
  }

  _getMockData(endpoint) {
    // Return mock data based on endpoint
    if (endpoint === '/health') {
      return {
        status: this.isHealthy === false ? 'mock' : 'unknown',
        timestamp: new Date().toISOString(),
        components: {
          database: this.isHealthy === false ? 'unavailable' : 'unknown',
          ml_model: this.isHealthy === false ? 'unavailable' : 'unknown',
          enricher: this.isHealthy === false ? 'unavailable' : 'unknown'
        }
      };
    }

    if (endpoint === '/metrics') {
      return {
        events_total: Math.floor(Math.random() * 10000),
        events_last_hour: Math.floor(Math.random() * 500),
        avg_ml_score: Math.random(),
        top_attack_types: [
          { type: 'volumetric', count: Math.floor(Math.random() * 100) },
          { type: 'protocol', count: Math.floor(Math.random() * 80) },
          { type: 'application', count: Math.floor(Math.random() * 60) }
        ],
        top_countries: [
          { country: 'China', count: Math.floor(Math.random() * 200) },
          { country: 'Russia', count: Math.floor(Math.random() * 150) },
          { country: 'United States', count: Math.floor(Math.random() * 100) }
        ],
        active_websockets: this.isHealthy === false ? 0 : 1
      };
    }

    return {};
  }

  async testConnection() {
    try {
      const response = await fetch(`${this.baseUrl}/health`, {
        method: 'GET',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        timeout: 5000
      });

      if (response.ok) {
        const health = await response.json();
        this.isHealthy = true;
        return health.status === 'healthy';
      } else {
        this.isHealthy = false;
        return false;
      }
    } catch (error) {
      this.isHealthy = false;
      return false;
    }
  }

  async getHealth() {
    return this._request('/health');
  }

  async getMetrics() {
    return this._request('/metrics');
  }
}



// Utility functions for coordinates and great circle paths (unchanged)
// Utility functions for coordinates and great circle paths
function latLonToVec3(lat, lon, radius = 100) {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lon + 180) * (Math.PI / 180);
  const x = -radius * Math.sin(phi) * Math.cos(theta);
  const z = radius * Math.sin(phi) * Math.sin(theta);
  const y = radius * Math.cos(phi);
  return new THREE.Vector3(x, y, z);
}

function createGreatCirclePath(srcLat, srcLon, dstLat, dstLon, radius = 100, segments = 120, altitudeFactor = 0.18) {
  const start = latLonToVec3(srcLat, srcLon, radius);
  const end = latLonToVec3(dstLat, dstLon, radius);


  const distance = start.distanceTo(end);
  const altitude = Math.min(distance * altitudeFactor, radius * 0.45);


  const points = [];
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    // Interpolate on the chord then push out to the sphere surface and add arc bump
    const point = new THREE.Vector3().lerpVectors(start, end, t);
    point.normalize();
    const arcHeight = Math.sin(Math.PI * t) * altitude;
    point.multiplyScalar(radius + arcHeight);
    points.push(point);
  }


  // Guarantee first point exactly matches emitter tip (avoid tiny mismatch)
  points[0].copy(start.clone().normalize().multiplyScalar(radius + Math.sin(0) * altitude));
  points[points.length - 1].copy(end.clone().normalize().multiplyScalar(radius + Math.sin(Math.PI) * altitude));


  return points;
}

// Color schemes for different threat levels
const threatColors = {
  critical: { primary: '#ff1744', secondary: '#ff5722', trail: '#ffeb3b', glow: '#ff4081' },
  high: { primary: '#ff6d00', secondary: '#ff9800', trail: '#ffc107', glow: '#ff8a50' },
  medium: { primary: '#ffc107', secondary: '#ffeb3b', trail: '#fff59d', glow: '#ffca28' },
  low: { primary: '#4caf50', secondary: '#8bc34a', trail: '#c8e6c9', glow: '#66bb6a' },
  minimal: { primary: '#2196f3', secondary: '#03a9f4', trail: '#b3e5fc', glow: '#42a5f5' }
};
function getThreatLevel(score) {
  if (score >= 0.8) return 'critical';
  if (score >= 0.6) return 'high';
  if (score >= 0.4) return 'medium';
  if (score >= 0.2) return 'low';
  return 'minimal';
}


const trailVertexShader = `
varying float vDistance;
varying vec2 vUv;
void main(){
vUv = uv;
vDistance = uv.x;
gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;


const trailFragmentShader = `
precision highp float;
uniform float time;
uniform float progress;
uniform float fadeOut;
uniform vec3 colorPrimary;
uniform vec3 colorSecondary;
uniform vec3 colorTrail;
uniform float intensity;
uniform float trailLength;
varying float vDistance;


void main(){
// head glow (narrow gaussian)
float headGlow = exp(-60.0 * pow((vDistance - progress), 2.0));
// the trail area
float trailStart = max(0.0, progress - trailLength);
float inTrail = smoothstep(trailStart, progress, vDistance);
// taper the trail (so tail fades)
float taper = pow(1.0 - (progress - vDistance) / trailLength, 2.0);
taper = clamp(taper, 0.0, 1.0);
// small animated shimmer
float pulse = 0.5 + 0.5 * sin(time * 20.0 + vDistance * 50.0);
float trailIntensity = inTrail * (0.6 + 0.4 * pulse) * taper;


vec3 col = mix(colorTrail, colorSecondary, vDistance);
col = mix(col, colorPrimary, headGlow);
float alpha = (headGlow * 1.6 + trailIntensity) * intensity * fadeOut;
if (alpha < 0.001) discard;
gl_FragColor = vec4(col * (1.5 + headGlow * 8.0), alpha * 3.5);
}
`;

// Improved Comet Trail Component
// Replace your existing createRibbonGeometry and CometTrail with this code.

// === Replace createRibbonGeometry with this (tube-like ribbon, 3D cross-section) ===
function createRibbonGeometry(points, baseWidth = 0.5) {
  const n = points.length;
  const sides = 4; // hexagonal cross-section -> good perf vs roundness
  const positions = new Float32Array(n * sides * 3);
  const uvs = new Float32Array(n * sides * 2);
  const indices = new (n * sides * 6 > 65535 ? Uint32Array : Uint16Array)((n - 1) * sides * 6);

  for (let i = 0; i < n; i++) {
    const p = points[i];
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(n - 1, i + 1)];
    let tangent = new THREE.Vector3().subVectors(next, prev);
    if (tangent.lengthSq() < 1e-8) tangent = new THREE.Vector3(0, 1, 0);
    tangent.normalize();

    const radial = p.clone().normalize();

    // stable side vector
    let side = new THREE.Vector3().crossVectors(tangent, radial);
    if (side.lengthSq() < 1e-6) {
      side = new THREE.Vector3().crossVectors(tangent, new THREE.Vector3(0, 1, 0));
      if (side.lengthSq() < 1e-6) {
        side = new THREE.Vector3().crossVectors(tangent, new THREE.Vector3(1, 0, 0));
      }
    }
    side.normalize();

    // second axis to build ring in plane perpendicular to tangent
    const n2 = new THREE.Vector3().crossVectors(tangent, side).normalize();

    const t = i / (n - 1);
    const taper = Math.pow(1.0 - t, 1.35);
    // radius of cross-section (smaller near tail) - multiply baseWidth so the "core" is visible
    const radius = baseWidth * (0.35 + 0.85 * taper);

    // small upward offset from globe surface so the ribbon doesn't z-fight
    const radialOffset = radial.clone().multiplyScalar(0.22 + 0.18 * taper);

    for (let k = 0; k < sides; k++) {
      const ang = (k / sides) * Math.PI * 2;
      const cos = Math.cos(ang);
      const sin = Math.sin(ang);
      const offset = side.clone().multiplyScalar(cos).add(n2.clone().multiplyScalar(sin)).multiplyScalar(radius);

      const vert = p.clone().add(offset).add(radialOffset);
      const vi = (i * sides + k) * 3;
      positions[vi + 0] = vert.x;
      positions[vi + 1] = vert.y;
      positions[vi + 2] = vert.z;

      // UV: u = along length; v = around cross-section (0..1)
      const uvi = (i * sides + k) * 2;
      uvs[uvi + 0] = t;
      uvs[uvi + 1] = k / sides;
    }
  }

  let ii = 0;
  for (let i = 0; i < n - 1; i++) {
    for (let k = 0; k < sides; k++) {
      const a = i * sides + k;
      const b = i * sides + ((k + 1) % sides);
      const c = (i + 1) * sides + k;
      const d = (i + 1) * sides + ((k + 1) % sides);

      indices[ii++] = a; indices[ii++] = c; indices[ii++] = b;
      indices[ii++] = c; indices[ii++] = d; indices[ii++] = b;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  geo.computeBoundingSphere();
  // normals for lighting/rim effects
  geo.computeVertexNormals();

  return geo;
}

// === Replace CometTrail with this upgraded version (smaller head, thicker 3D ribbon, stronger glow + rim) ===
// --- REPLACE the existing CometTrail with this upgraded component ---
function CometTrail({ event, settings, onComplete }) {
  const headRef = useRef();
  const impactRef = useRef();
  const startTimeRef = useRef(performance.now());
  const impacted = useRef(false);
  const duration = settings.cometDuration || 3.5;

  const points = useMemo(() =>
    createGreatCirclePath(event.src_lat, event.src_lon, event.dst_lat, event.dst_lon, 100, 260, 0.18),
    [event]
  );

  const ml = event.ml_score || 0;

  // sizes tuned for anime/comet — core narrow, glow larger, both scale with ml & arcIntensity
  const baseCoreWidth = Math.max(0.28, 0.28 * (settings.arcIntensity || 1.0) * (0.9 + ml * 0.6));
  const baseGlowWidth = Math.max(0.9, 0.9 * (settings.arcIntensity || 1.0) * (1.0 + ml * 0.95));

  const coreGeo = useMemo(() => createRibbonGeometry(points, baseCoreWidth), [points, baseCoreWidth]);
  const glowGeo = useMemo(() => createRibbonGeometry(points, baseGlowWidth), [points, baseGlowWidth]);

  const colors = threatColors[getThreatLevel(ml)];

  // --- CORE FRAGMENT (reduced pulse amplitude to reduce flicker but retain motion) ---
  const coreFragment = `
    precision highp float;
    varying vec2 vUv;
    uniform float time;
    uniform float progress;
    uniform float fadeOut;
    uniform vec3 colorPrimary;
    uniform vec3 colorTrail;
    uniform vec3 colorSecondary;
    uniform float mlScore;
    uniform float intensity;
    uniform float trailLength;

    float hash(float x){ return fract(sin(x*127.1)*43758.5453); }

    void main(){
      float vDistance = vUv.x;
      float ringPos = vUv.y;

      float trailStart = max(0.0, progress - trailLength);
      float eps = 0.004;
      if (vDistance < trailStart - eps || vDistance > progress + eps) discard;

      const float EPSP = 0.0002;
      if (progress <= EPSP) {
        float headGlow = exp(-220.0 * pow(vDistance - progress, 2.0));
        vec3 baseCol = mix(colorTrail, colorSecondary, vDistance * 0.85);
        vec3 col = mix(baseCol, mix(colorTrail, colorPrimary, mlScore), mlScore * 0.55);
        float rim = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
        float alpha = headGlow * intensity * fadeOut * (1.6 + rim * 1.8);
        if (alpha < 0.0007) discard;
        gl_FragColor = vec4(col * (1.0 + headGlow * 3.2 + rim * 0.45), alpha);
        return;
      }

      float denom = max(1e-5, progress - trailStart);
      float local = clamp((vDistance - trailStart) / denom, 0.0, 1.0);

      float headGlow = exp(-200.0 * pow(vDistance - progress, 2.0));

      // gentler streaks to avoid popping
      float streakPhase = fract(vDistance * 6.0 - time * 1.3);
      float streak = smoothstep(0.0, 0.06, 0.06 - abs(streakPhase - 0.03));
      streak *= local * 0.8;

      float sparkSeed = hash(vDistance * 310.0 + floor(time * 6.0));
      float spark = step(0.987, sparkSeed) * local * (0.35 + 0.65 * fract(sin(time*9.0 + vDistance*70.0)));

      vec3 dangerous = mix(colorTrail, colorPrimary, mlScore);
      vec3 baseCol = mix(colorTrail, colorSecondary, vDistance * 0.85);
      vec3 col = mix(baseCol, dangerous, mlScore * 0.5);

      float taper = pow(1.0 - local, 2.0);
      float pulse = 0.45 + 0.45 * sin(time * 12.0 + vDistance * 40.0); // lower amplitude
      float trailIntensity = (0.32 + 0.58 * pulse) * taper;

      float rimEdge = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
      rimEdge = rimEdge * rimEdge;

      float alpha = (headGlow * 2.0 + trailIntensity + streak * 1.0 + spark * 1.2) * intensity * fadeOut;
      alpha *= (1.0 + rimEdge * 1.5 + mlScore * 0.7);
      if (alpha < 0.0007) discard;

      vec3 final = col + (streak * colorPrimary * 0.9) + (spark * colorPrimary * 1.1) + rimEdge * colorPrimary * 0.28;
      gl_FragColor = vec4(final * (1.0 + headGlow * 3.2), alpha * 2.5);
    }
  `;

  // --- GLOW FRAGMENT (softer, less flicker) ---
  const glowFragment = `
    precision highp float;
    varying vec2 vUv;
    uniform float time;
    uniform float progress;
    uniform float fadeOut;
    uniform vec3 colorGlow;
    uniform float mlScore;
    uniform float intensity;
    uniform float trailLength;

    void main(){
      float vDistance = vUv.x;
      float ringPos = vUv.y;

      float trailStart = max(0.0, progress - trailLength);
      float eps = 0.004;
      if (vDistance < trailStart - eps || vDistance > progress + eps) discard;

      const float EPSP = 0.002;
      if (progress <= EPSP){
        float headGlow = exp(-110.0 * pow(vDistance - progress, 2.0));
        vec3 col = mix(colorGlow, vec3(1.0, 0.85, 0.6), mlScore * 0.55);
        float rim = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
        float alpha = headGlow * intensity * fadeOut * (1.4 + rim * 1.8);
        if(alpha < 0.0005) discard;
        gl_FragColor = vec4(col * (1.0 + (1.0 - vDistance) * 0.5 + rim * 0.45), alpha);
        return;
      }

      float denom = max(1e-5, progress - trailStart);
      float local = clamp((vDistance - trailStart) / denom, 0.0, 1.0);
      float taper = pow(1.0 - local, 2.2);
      float pulse = 0.55 + 0.45 * sin(time * 10.0 + vDistance * 40.0);
      float trailIntensity = local * pulse * taper;

      float rimEdge = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
      rimEdge = rimEdge * rimEdge;

      vec3 col = mix(colorGlow, vec3(1.0, 0.85, 0.6), mlScore * 0.55);
      float alpha = trailIntensity * intensity * fadeOut * (1.0 + rimEdge * 1.4 + mlScore * 0.5);
      if(alpha < 0.0005) discard;
      gl_FragColor = vec4(col * (1.0 + (1.0 - vDistance) * 0.5 + rimEdge * 0.4), alpha * 1.6);
    }
  `;

  const coreMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      progress: { value: 0 },
      fadeOut: { value: 1 },
      colorPrimary: { value: new THREE.Color(colors.primary) },
      colorTrail: { value: new THREE.Color(colors.trail) },
      colorSecondary: { value: new THREE.Color(colors.secondary) },
      mlScore: { value: ml },
      intensity: { value: Math.max(1.1, (settings.arcIntensity || 1.0) * (1.0 + ml * 0.7)) },
      trailLength: { value: 0.30 }
    },
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);} `,
    fragmentShader: coreFragment,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    alphaTest: 0.0005,
  }), [colors, settings.arcIntensity, ml]);

  const glowMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      progress: { value: 0 },
      fadeOut: { value: 1 },
      colorGlow: { value: new THREE.Color(colors.glow) },
      mlScore: { value: ml },
      intensity: { value: Math.max(1.0, (settings.arcIntensity || 1.0) * (0.6 + ml * 1.05)) },
      trailLength: { value: 0.34 }
    },
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: glowFragment,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    alphaTest: 0.0005,
  }), [colors, settings.arcIntensity, ml]);

  // --- SMALL FRESNEL HEAD SHADER (replaces meshBasicMaterial for the head) ---
  const headMat = useMemo(() => new THREE.ShaderMaterial({
    uniforms: {
      time: { value: 0 },
      color: { value: new THREE.Color(colors.glow) },
      rimColor: { value: new THREE.Color('#ffffff') },
      ml: { value: ml },
      cameraPos: { value: new THREE.Vector3() },
      intensity: { value: Math.max(0.9, 0.8 + ml * 1.4) }
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      void main(){
        vNormal = normalize(normalMatrix * normal);
        vec4 wpos = modelMatrix * vec4(position, 1.0);
        vWorldPos = wpos.xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float;
      varying vec3 vNormal;
      varying vec3 vWorldPos;
      uniform vec3 color;
      uniform vec3 rimColor;
      uniform float time;
      uniform float ml;
      uniform vec3 cameraPos;
      uniform float intensity;

      void main(){
        vec3 viewDir = normalize(cameraPos - vWorldPos);
        float fresnel = pow(1.0 - max(0.0, dot(vNormal, viewDir)), 2.0);
        // animated corona (subtle)
        float corona = 0.4 + 0.6 * sin(time * 6.0 + length(vWorldPos) * 0.12);
        float rim = smoothstep(0.0, 1.0, fresnel * (0.6 + ml * 1.2) * corona);
        vec3 base = color * (0.6 + 0.6 * rim * intensity);
        vec3 rimCol = mix(base, rimColor, 0.9 * rim * ml);
        float alpha = clamp(0.6 + rim * 0.9 * intensity, 0.0, 1.0);
        gl_FragColor = vec4(rimCol, alpha);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  }), [colors.glow, ml]);

  // --- PARTICLE SPARKS (light CPU-driven pool, small / cheap) ---
  const maxParticles = 5;
  const particlesRef = useRef();
  const particlesGeom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(maxParticles * 3);
    for (let i = 0; i < maxParticles; i++) { pos[i * 3 + 0] = 1e6; pos[i * 3 + 1] = 1e6; pos[i * 3 + 2] = 1e6; }
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    return g;
  }, []);

  // per-particle state allocated once
  const particleState = useRef(new Array(maxParticles).fill(null).map(() => ({ life: 0, vel: new THREE.Vector3(), pos: new THREE.Vector3() })));
  const lastFrame = useRef(performance.now());

  const samplePointExact = useCallback((t) => {
    const n = points.length;
    if (n === 0) return new THREE.Vector3();
    const f = THREE.MathUtils.clamp(t, 0, 1) * (n - 1);
    const i = Math.floor(f);
    const frac = f - i;
    if (i >= n - 1) return points[n - 1].clone();
    return points[i].clone().lerp(points[i + 1], frac);
  }, [points]);

  useFrame((state) => {
    const now = performance.now();
    const dt = Math.min(0.06, (now - lastFrame.current) / 1000);
    lastFrame.current = now;

    const elapsed = (now - startTimeRef.current) / 1000;
    const tRaw = Math.min(elapsed / duration, 1.0);

    // easing preserved
    let eased;
    if (tRaw < 0.12) eased = Math.pow(tRaw / 0.12, 0.62) * 0.12;
    else if (tRaw > 0.88) eased = 0.88 + Math.pow((tRaw - 0.88) / 0.12, 2.0) * 0.12;
    else {
      const mid = (tRaw - 0.12) / 0.76;
      eased = 0.12 + 0.76 * (0.5 - 0.5 * Math.cos(Math.PI * mid));
    }

    coreMat.uniforms.time.value = state.clock.elapsedTime;
    coreMat.uniforms.progress.value = eased;
    glowMat.uniforms.time.value = state.clock.elapsedTime;
    glowMat.uniforms.progress.value = eased;
    headMat.uniforms.time.value = state.clock.elapsedTime;
    headMat.uniforms.ml.value = ml;
    headMat.uniforms.cameraPos.value.copy(state.camera.position);

    // HEAD: precise placement and small outward offset
    if (headRef.current) {
      const snapThreshold = 0.007;
      let p;
      if (eased <= snapThreshold) p = points[0].clone();
      else p = samplePointExact(THREE.MathUtils.clamp(eased, 0, 1));
      const outward = p.clone().normalize().multiplyScalar(0.28 + 0.22 * ml);
      headRef.current.position.copy(p.clone().add(outward));

      const headDir = p.clone().normalize();
      const camDir = state.camera.position.clone().normalize();
      const visible = headDir.dot(camDir) > 0.01;
      headRef.current.visible = visible;

      // very small head: just slightly bigger than the ribbon radius
      const headBase = 0.48;
      const headScale = headBase * (1.0 + ml * 0.5) * Math.max(0.9, (settings.arcIntensity || 1.0) * 0.95);
      headRef.current.scale.setScalar(headScale);
    }

    // PARTICLES: emit tied to ml (higher ml -> more lively)
    if (particlesRef.current) {
      const positions = particlesGeom.attributes.position.array;
      const emitRate = Math.round(4 * ml * (settings.arcIntensity || 1.0)); // 0..6-ish
      // position to spawn from (the head)
      let spawnPos = points[0].clone();
      if (eased > 0.03) spawnPos = samplePointExact(eased);

      // emit a few particles this frame
      for (let e = 0; e < emitRate; e++) {
        // find free slot
        for (let i = 0; i < maxParticles; i++) {
          const s = particleState.current[i];
          if (s.life <= 0) {
            s.life = 0.35 + Math.random() * 0.6; // short life
            // random velocity roughly tangent/outward
            const dir = new THREE.Vector3(
              (Math.random() - 0.5) * 0.8,
              (Math.random() - 0.5) * 0.8,
              (Math.random() - 0.5) * 0.8
            ).normalize();
            // bias away from globe center
            const bias = spawnPos.clone().normalize().multiplyScalar(0.5 + ml * 2.2);
            s.vel.copy(dir.multiplyScalar(12 * (0.5 + ml * 1.8))).add(bias);
            s.pos.copy(spawnPos).add(spawnPos.clone().normalize().multiplyScalar(0.22 + ml * 0.2));
            // set initial position into buffer and break
            positions[i * 3 + 0] = s.pos.x;
            positions[i * 3 + 1] = s.pos.y;
            positions[i * 3 + 2] = s.pos.z;
            break;
          }
        }
      }

      // update existing particles
      for (let i = 0; i < maxParticles; i++) {
        const s = particleState.current[i];
        if (s.life > 0) {
          // simple Euler integration
          s.pos.addScaledVector(s.vel, dt * 0.85);
          // slight drag and gravity-ish pull away
          s.vel.multiplyScalar(0.98);
          s.life -= dt;
          positions[i * 3 + 0] = s.pos.x;
          positions[i * 3 + 1] = s.pos.y;
          positions[i * 3 + 2] = s.pos.z;
        } else {
          // hide offscreen
          positions[i * 3 + 0] = 1e6;
          positions[i * 3 + 1] = 1e6;
          positions[i * 3 + 2] = 1e6;
        }
      }

      particlesGeom.attributes.position.needsUpdate = true;
      // particles material intensity might animate with time — update below if required
    }

    // impact animation preserved
    if (tRaw >= 1 && !impacted.current) {
      impacted.current = true;
      if (impactRef.current) {
        impactRef.current.visible = true;
        impactRef.current.scale.setScalar(0.2);
        const imMat = impactRef.current.material;
        if (imMat) imMat.opacity = 0.95;
        gsap.to(impactRef.current.scale, { x: 4.2, y: 4.2, z: 4.2, duration: 0.7, ease: 'power2.out' });
        if (imMat) gsap.to(imMat, {
          opacity: 0, duration: 0.9, ease: 'power2.out', onComplete: () => {
            // Add null check before setting visible
            if (impactRef.current && !impactRef.current.disposed) {
              impactRef.current.visible = false;
            }
          }
        });
      }
    }

    // fadeout and finish
    if (tRaw >= 1.0) {
      coreMat.uniforms.fadeOut.value = Math.max(0, coreMat.uniforms.fadeOut.value - 0.025);
      glowMat.uniforms.fadeOut.value = Math.max(0, glowMat.uniforms.fadeOut.value - 0.025);
      if (coreMat.uniforms.fadeOut.value <= 0.0001 && glowMat.uniforms.fadeOut.value <= 0.0001) {
        onComplete?.(event.id);
      }
    }
  });

  // Points material for sparks: lightweight and additive
  const particleMat = useMemo(() => new THREE.PointsMaterial({
    size: Math.max(0.3, 0.2 * (0.3 + ml * 0.2)),
    sizeAttenuation: true,
    color: new THREE.Color(colors.glow),
    transparent: true,
    opacity: 0.5,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  }), [colors.glow, ml]);

  return (
    <group>
      <mesh geometry={glowGeo} renderOrder={9}>
        <primitive object={glowMat} attach="material" />
      </mesh>

      <mesh geometry={coreGeo} renderOrder={11}>
        <primitive object={coreMat} attach="material" />
      </mesh>

      {/* Fresnel + animated corona head */}
      <mesh ref={headRef} renderOrder={20}>
        <sphereGeometry args={[0.35, 24, 16]} />
        <primitive object={headMat} attach="material" />
      </mesh>

      {/* particle sparks */}
      <points ref={particlesRef} geometry={particlesGeom} renderOrder={22}>
        <primitive object={particleMat} attach="material" />
      </points>

      <mesh ref={impactRef} position={latLonToVec3(event.dst_lat, event.dst_lon, 100)} visible={false} renderOrder={21}>
        <ringGeometry args={[1.2, 2.2, 64]} />
        <meshBasicMaterial color={colors.glow} transparent opacity={0.0} side={THREE.DoubleSide} depthTest={true} />
      </mesh>
    </group>
  );
}




// Main Earth Globe
function Globe({ settings }) {
  const meshRef = useRef();
  const loader = useMemo(() => new THREE.TextureLoader(), []);
  const earthTexture = useMemo(() => loader.load('//unpkg.com/three-globe/example/img/earth-blue-marble.jpg'), [loader]);
  const nightTexture = useMemo(() => loader.load('//unpkg.com/three-globe/example/img/earth-night.jpg'), [loader]);


  useFrame(() => { if (meshRef.current && settings.autoRotate) meshRef.current.rotation.y += 0.0005 * settings.rotationSpeed; });


  return (
    <group>
      <mesh ref={meshRef}>
        <sphereGeometry args={[100, 64, 64]} />
        <meshStandardMaterial map={earthTexture} metalness={0.1} roughness={0.7} />
      </mesh>
      <mesh>
        <sphereGeometry args={[100.2, 64, 64]} />
        <meshBasicMaterial map={nightTexture} transparent opacity={0.24} blending={THREE.AdditiveBlending} />
      </mesh>
    </group>
  );
}


function SourceEmitter({ lat, lon, radius = 100, color = "#ffffff", pulseTrigger }) {
  const groupRef = useRef();
  const tipRef = useRef();
  const auraRef = useRef();
  const ringRef = useRef();

  // compute the world position once (no allocations per-frame)
  const pos = useMemo(() => latLonToVec3(lat, lon, radius + 0.6), [lat, lon, radius]);

  // pulse animation when pulseTrigger changes
  useEffect(() => {
    if (!tipRef.current) return;

    // small tip pulse
    gsap.fromTo(
      tipRef.current.scale,
      { x: 0.6, y: 0.6, z: 0.6 },
      { x: 1.12, y: 1.12, z: 1.12, duration: 0.28, yoyo: true, repeat: 1, ease: "power2.out" }
    );

    // ring flash: only visible during pulse so we don't show unwanted bubbles
    if (ringRef.current) {
      ringRef.current.visible = true;
      ringRef.current.scale.setScalar(1.0);
      if (ringRef.current.material) ringRef.current.material.opacity = 0.6;
      gsap.to(ringRef.current.scale, { x: 3.2, y: 3.2, z: 3.2, duration: 0.9, ease: "power2.out" });
      gsap.to(ringRef.current.material, {
        opacity: 0,
        duration: 0.9,
        ease: "power2.out",
        onComplete: () => (ringRef.current.visible = false),
      });
    }
  }, [pulseTrigger]);

  // subtle aura animation (per-frame)
  useFrame((state) => {
    const t = state.clock.elapsedTime;
    if (auraRef.current) {
      const s = 1.8 + Math.sin(t * 2.0) * 0.18;
      auraRef.current.scale.setScalar(s);
      // keep opacity small and stable
      if (auraRef.current.material) auraRef.current.material.opacity = 0.22 + Math.sin(t * 1.7) * 0.04;
    }
  });

  return (
    <group position={pos} ref={groupRef} dispose={null}>
      {/* small vertical emitter tip */}
      <mesh ref={tipRef} rotation={[0, 0, 0]}>
        <cylinderGeometry args={[0.24, 0.34, 1.05, 12]} />
        <meshStandardMaterial
          emissive={new THREE.Color(color)}
          color={new THREE.Color(color)}
          metalness={0.4}
          roughness={0.25}
        />
      </mesh>

      {/* soft aura below the tip */}
      <mesh ref={auraRef} position={[0, -0.12, 0]}>
        <sphereGeometry args={[1.08, 16, 16]} />
        <meshBasicMaterial color={new THREE.Color(color)} transparent opacity={0.22} depthWrite={false} />
      </mesh>

      {/* expanding ring pulse: visible only during pulse animation */}
      <mesh ref={ringRef} rotation={[Math.PI / 2, 0, 0]} visible={false}>
        <ringGeometry args={[0.9, 1.4, 48]} />
        <meshBasicMaterial color={new THREE.Color(color)} transparent opacity={0.0} side={THREE.DoubleSide} depthWrite={false} depthTest={false} />
      </mesh>
    </group>
  );
}


// Comet Manager - handles lifecycle properly
function CometManager({ events, settings, isPaused, timelapseSpeed }) {
  const [activeComets, setActiveComets] = useState(new Map());
  const processed = useRef(new Set());

  const dynamicSettings = useMemo(() => ({
    ...settings,
    cometDuration: Math.max(1.0, settings.cometDuration / Math.sqrt(timelapseSpeed)),
    arcIntensity: settings.arcIntensity * (timelapseSpeed > 1 ? Math.sqrt(timelapseSpeed) : 1)
  }), [settings, timelapseSpeed]);


  useEffect(() => {
    if (isPaused || events.length === 0) return;
    const latest = events[0];
    if (!latest || processed.current.has(latest.id)) return;
    if (activeComets.size >= settings.maxActiveArcs) return;


    processed.current.add(latest.id);
    const comet = { id: latest.id, event: latest, startTime: Date.now() };
    setActiveComets(prev => new Map(prev).set(latest.id, comet));
    // prune processed set occasionally
    if (processed.current.size > 2000) {
      processed.current = new Set(events.slice(0, 500).map(e => e.id));
    }
  }, [events, settings.maxActiveArcs, isPaused, activeComets.size]);


  const handleComplete = useCallback((id) => {
    setActiveComets(prev => {
      const next = new Map(prev);
      next.delete(id);
      return next;
    });
    processed.current.delete(id);
  }, []);


  // cleanup stuck comets
  useEffect(() => {
    const timer = setInterval(() => {
      const now = Date.now();
      setActiveComets(prev => {
        const next = new Map();
        prev.forEach((c, k) => { if (now - c.startTime < 15000) next.set(k, c); else processed.current.delete(k); });
        return next;
      });
    }, 5000);
    return () => clearInterval(timer);
  }, []);


  return (
    <group>
      {Array.from(activeComets.values()).map(({ id, event }) => (
        <group key={id}>
          {/* Source emitter sits at source */}
          {settings.showEmitters && (
            <SourceEmitter lat={event.src_lat} lon={event.src_lon} radius={100} color={threatColors[getThreatLevel(event.ml_score)].glow} pulseTrigger={event.id} />
          )}


          {/* Comet trail */}
          <CometTrail key={`trail-${id}`} event={event} settings={settings} onComplete={handleComplete} />
        </group>
      ))}
    </group>
  );
}

// Main Scene
function Scene({ events, settings, isPaused, isDynamicCamera }) {
  return (
    <group>
      <Globe settings={settings} />
      <CometManager events={events} settings={settings} isPaused={isPaused} />
      <DynamicCameraController
        events={events}
        isDynamicCamera={isDynamicCamera}
        settings={settings}
      />
      <ambientLight intensity={0.4} />
      <directionalLight position={[10, 10, 5]} intensity={1.2} />
      <pointLight position={[-10, -10, -5]} intensity={0.5} color="#4080ff" />
    </group>
  );
}

function CustomSlider({
  value,
  onChange,
  min,
  max,
  step = 0.1,
  label,
  unit = '',
  color = 'blue',
  showValue = true
}) {
  const [isDragging, setIsDragging] = useState(false);
  const sliderRef = useRef(null);

  const percentage = ((value - min) / (max - min)) * 100;

  const colorClasses = {
    blue: 'from-blue-500/60 to-cyan-400/60',
    green: 'from-green-500/60 to-emerald-400/60',
    purple: 'from-purple-500/60 to-pink-400/60',
    orange: 'from-orange-500/60 to-red-400/60'
  };

  const handleMouseDown = useCallback((e) => {
    setIsDragging(true);
    e.preventDefault();
  }, []);

  const handleMouseMove = useCallback((e) => {
    if (!isDragging || !sliderRef.current) return;

    const rect = sliderRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const newPercentage = Math.max(0, Math.min(100, (x / rect.width) * 100));
    const newValue = min + (newPercentage / 100) * (max - min);
    const steppedValue = Math.round(newValue / step) * step;

    onChange(steppedValue);
  }, [isDragging, min, max, step, onChange]);

  const handleMouseUp = useCallback(() => {
    setIsDragging(false);
  }, []);

  useEffect(() => {
    if (isDragging) {
      document.addEventListener('mousemove', handleMouseMove);
      document.addEventListener('mouseup', handleMouseUp);
      return () => {
        document.removeEventListener('mousemove', handleMouseMove);
        document.removeEventListener('mouseup', handleMouseUp);
      };
    }
  }, [isDragging, handleMouseMove, handleMouseUp]);

  return (
    <div className="space-y-3">
      <div className="flex justify-between items-center">
        <span className="text-sm text-gray-300 font-medium">{label}</span>
        {showValue && (
          <span className={`text-sm font-bold px-2 py-1 rounded bg-gradient-to-r ${colorClasses[color]} text-white shadow-lg`}>
            {typeof value === 'number' ? value.toFixed(step < 1 ? 1 : 0) : value}{unit}
          </span>
        )}
      </div>

      <div
        ref={sliderRef}
        className={`relative h-3 bg-gray-700/50 rounded-full cursor-pointer group transition-all duration-300 ${isDragging ? 'scale-105' : ''}`}
        onMouseDown={handleMouseDown}
      >
        {/* Track fill */}
        <div
          className={`absolute top-0 left-0 h-full bg-gradient-to-r ${colorClasses[color]} rounded-full transition-all duration-200 shadow-lg`}
          style={{ width: `${percentage}%` }}
        />

        {/* Thumb */}
        <div
          className={`absolute top-1/2 -translate-y-1/2 w-6 h-6 bg-white rounded-full shadow-xl border-2 border-gray-300 cursor-pointer transition-all duration-200 ${isDragging ? 'scale-125 shadow-2xl' : 'group-hover:scale-110'}`}
          style={{ left: `calc(${percentage}% - 12px)` }}
        >
          <div className={`absolute inset-0.5 bg-gradient-to-br ${colorClasses[color]} rounded-full opacity-80`} />
        </div>

        {/* Glow effect when dragging */}
        {isDragging && (
          <div
            className={`absolute top-1/2 -translate-y-1/2 w-8 h-8 bg-gradient-to-r ${colorClasses[color]} rounded-full opacity-40 blur-sm`}
            style={{ left: `calc(${percentage}% - 16px)` }}
          />
        )}
      </div>

      <div className="flex justify-between text-xs text-gray-500">
        <span>{min}{unit}</span>
        <span>{max}{unit}</span>
      </div>
    </div>
  );
}

// Enhanced Control Header with better styling and API status
function ControlHeader({
  stats, isConnected, isPaused, onPlayPause, onClear,
  onToggleSidebar, timelapseSpeed, onTimelapseChange,
  connectionStatus, systemHealth, isDynamicCamera, onToggleDynamicCamera
}) {
  return (
    <div className="fixed top-0 left-0 right-0 z-50 bg-gradient-to-r from-gray-900/95 via-black/90 to-gray-900/95 backdrop-blur-xl border-b border-gray-700/30 shadow-2xl">
      <div className="flex items-center justify-between px-6 py-2">
        {/* Left: Brand */}
        <div className="flex items-center gap-4">
          <div className="relative group">
            <div className="w-10 h-10 bg-gradient-to-br from-red-500 via-red-600 to-red-700 rounded-xl flex items-center justify-center shadow-lg group-hover:shadow-red-500/30 transition-all duration-300">
              <Shield className="w-5 h-5 text-white" />
            </div>
            {isConnected && (
              <div className="absolute -top-1 -right-1 w-4 h-4 bg-green-400 rounded-full animate-pulse shadow-lg"></div>
            )}
          </div>
          <div>
            <h1 className="text-xl font-bold bg-gradient-to-r from-white to-gray-300 bg-clip-text text-transparent">
              Cinematic DDoS Comet Tracker
            </h1>
            <p className="text-sm text-gray-400">Real-time Attack Visualization</p>
          </div>
        </div>

        {/* Center: Status Cards */}
        <div className="hidden lg:flex items-center gap-4">
          <div className="flex items-center gap-2 px-4 py-2 bg-gray-800/60 rounded-xl border border-gray-700/50">
            <div className={`w-3 h-3 rounded-full ${isConnected ? 'bg-green-400 animate-pulse' : 'bg-red-400'} shadow-lg`}></div>
            <span className="text-sm text-gray-300 flex items-center gap-1">
              {isConnected ? <Wifi size={14} /> : <WifiOff size={14} />}
              {connectionStatus}
            </span>
          </div>

          <div className="flex items-center gap-2 px-4 py-2 bg-gray-800/60 rounded-xl border border-gray-700/50">
            <Activity className="w-4 h-4 text-blue-400" />
            <span className="text-sm text-gray-300">Events:</span>
            <span className="font-mono text-green-400 font-bold">{stats.totalEvents}</span>
          </div>

          <div className="flex items-center gap-2 px-4 py-2 bg-gray-800/60 rounded-xl border border-gray-700/50">
            <Target className="w-4 h-4 text-red-400" />
            <span className="text-sm text-gray-300">Active:</span>
            <span className="font-mono text-red-400 font-bold">{stats.activeComets}</span>
          </div>

          {systemHealth && (
            <div className="flex items-center gap-2 px-4 py-2 bg-gray-800/60 rounded-xl border border-gray-700/50">
              <Database className={`w-4 h-4 ${systemHealth.components?.database === 'connected' ? 'text-green-400' : 'text-red-400'}`} />
              <span className="text-sm text-gray-300">DB:</span>
              <span className={`text-xs font-bold ${systemHealth.components?.database === 'connected' ? 'text-green-400' : 'text-red-400'}`}>
                {systemHealth.components?.database || 'Unknown'}
              </span>
            </div>
          )}
        </div>

        {/* Right: Controls */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 px-3 py-2 bg-gray-800/60 rounded-xl border border-gray-700/50">
            <Clock className="w-4 h-4 text-gray-400" />
            <div className="w-20">
              <CustomSlider
                value={timelapseSpeed}
                onChange={onTimelapseChange}
                min={0.1}
                max={3.0}
                step={0.1}
                label=""
                unit="x"
                color="orange"
                showValue={false}
              />
            </div>
            <span className="text-xs text-gray-400 font-mono w-12 text-center">
              {timelapseSpeed.toFixed(1)}x
            </span>
          </div>

          <button
            onClick={onPlayPause}
            className={`p-3 rounded-xl transition-all duration-300 transform hover:scale-105 shadow-lg ${isPaused
                ? 'bg-green-600/20 hover:bg-green-600/30 text-green-400 border border-green-600/50'
                : 'bg-red-600/20 hover:bg-red-600/30 text-red-400 border border-red-600/50'
              }`}
            title={isPaused ? 'Resume' : 'Pause'}
          >
            {isPaused ? <Play size={18} /> : <Pause size={18} />}
          </button>

          <button
            onClick={onToggleDynamicCamera}
            className={`p-3 rounded-xl transition-all duration-300 transform hover:scale-105 shadow-lg border ${isDynamicCamera
                ? 'bg-purple-600/20 hover:bg-purple-600/30 text-purple-400 border-purple-600/50'
                : 'bg-gray-800/60 hover:bg-gray-700/70 text-gray-400 border-gray-700/50'
              }`}
            title={isDynamicCamera ? 'Disable Dynamic Camera' : 'Enable Dynamic Camera'}
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
              <circle cx="12" cy="13" r="3"></circle>
            </svg>
          </button>

          <button
            onClick={onClear}
            className="p-3 hover:bg-gray-800/80 rounded-xl text-gray-300 hover:text-white transition-all duration-300 border border-gray-700/50 hover:border-gray-600"
            title="Clear All Events"
          >
            <RotateCcw size={18} />
          </button>

          <button
            onClick={onToggleSidebar}
            className="p-3 hover:bg-gray-800/80 rounded-xl text-gray-300 hover:text-white transition-all duration-300 border border-gray-700/50 hover:border-gray-600"
            title="Settings & Analytics"
          >
            <Settings size={18} />
          </button>
        </div>
      </div>
    </div>
  );
}

// Enhanced System Status Panel
function SystemStatusPanel({ stats, systemHealth, metrics, isVisible, onToggle }) {
  if (!isVisible) {
    return (
      <div className="fixed top-24 left-6 z-40">
        <button
          onClick={onToggle}
          className="p-3 bg-gray-900/80 hover:bg-gray-800/90 rounded-full border border-gray-700/50 hover:border-blue-500/50 transition-all duration-300 shadow-lg"
          title="Show System Status"
        >
          <Eye size={16} className="text-gray-400 hover:text-blue-400" />
        </button>
      </div>
    );
  }

  // Determine actual status based on API and WebSocket
  const getActualConnectionStatus = () => {
    if (window.wsServiceRef?.current) {
      return window.wsServiceRef.current.getConnectionStatus();
    }
    return 'Unknown';
  };

  const actualStatus = getActualConnectionStatus();

  return (
    <div className="fixed top-24 left-6 z-40">
      <div className="bg-gradient-to-br from-gray-900/90 via-black/80 to-gray-900/90 backdrop-blur-xl rounded-xl p-3 border border-gray-700/50 w-80 shadow-2xl" style={{ height: '265px' }}>
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Info size={14} className="text-blue-400" />
            <h3 className="text-xs font-semibold text-white">System Status</h3>
          </div>
          <button
            onClick={onToggle}
            className="p-1 hover:bg-gray-800/60 rounded-lg transition-all text-gray-400 hover:text-white"
          >
            <EyeOff size={12} />
          </button>
        </div>

        <div className="space-y-2 text-xs overflow-y-auto" style={{ maxHeight: '240px' }}>
          {/* Connection Status */}
          <div className="bg-gray-800/40 rounded-lg p-2">
            <div className="flex justify-between items-center mb-1">
              <span className="text-gray-400">Connection</span>
              <span className={`text-xs px-2 py-0.5 rounded font-mono ${actualStatus === 'Live'
                  ? 'bg-green-900/30 text-green-400'
                  : actualStatus === 'Mock Data'
                    ? 'bg-yellow-900/30 text-yellow-400'
                    : 'bg-red-900/30 text-red-400'
                }`}>
                {actualStatus}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="bg-gray-800/40 rounded-lg p-2">
              <div className="text-gray-400 mb-1 text-xs">Active Comets</div>
              <div className="text-lg font-bold text-blue-400">{stats.activeComets}</div>
            </div>
            <div className="bg-gray-800/40 rounded-lg p-2">
              <div className="text-gray-400 mb-1 text-xs">Total Events</div>
              <div className="text-lg font-bold text-green-400">{stats.totalEvents}</div>
            </div>
          </div>

          <div className="space-y-1">
            <div className="flex justify-between items-center">
              <span className="text-gray-400">Database</span>
              <span className={`font-mono text-xs px-1.5 py-0.5 rounded ${systemHealth?.components?.database === 'connected'
                  ? 'bg-green-900/30 text-green-400'
                  : systemHealth?.components?.database === 'unavailable'
                    ? 'bg-red-900/30 text-red-400'
                    : 'bg-gray-900/30 text-gray-400'
                }`}>
                {systemHealth?.components?.database || 'Unknown'}
              </span>
            </div>

            <div className="flex justify-between items-center">
              <span className="text-gray-400">ML Model</span>
              <span className={`font-mono text-xs px-1.5 py-0.5 rounded ${systemHealth?.components?.ml_model === 'loaded'
                  ? 'bg-green-900/30 text-green-400'
                  : systemHealth?.components?.ml_model === 'unavailable'
                    ? 'bg-red-900/30 text-red-400'
                    : 'bg-yellow-900/30 text-yellow-400'
                }`}>
                {systemHealth?.components?.ml_model || 'Unknown'}
              </span>
            </div>

            {metrics && (
              <>
                <div className="flex justify-between items-center">
                  <span className="text-gray-400">Avg Threat</span>
                  <span className="font-mono text-orange-400 text-xs">
                    {((metrics.avg_ml_score || 0) * 100).toFixed(0)}%
                  </span>
                </div>

                <div className="flex justify-between items-center">
                  <span className="text-gray-400">Last Hour</span>
                  <span className="font-mono text-purple-400 text-xs">
                    {metrics.events_last_hour || 0}
                  </span>
                </div>
              </>
            )}
          </div>

          <div className="pt-2 border-t border-gray-700/50">
            <div className="text-gray-500 text-xs">
              Updated: {new Date().toLocaleTimeString()}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// Enhanced Sidebar with better API data visualization
function EnhancedSidebar({
  isOpen, onToggle, events, settings, onSettingsChange,
  stats, metrics, systemHealth
}) {

const calculateCurrentThreatScore = useCallback(() => {
  if (!events || events.length === 0) return 0;
  
  // Use recent events (last 10) for more responsive threat assessment
  const recentEvents = events.slice(0, 10);
  const validScores = recentEvents
    .map(e => e.ml_score)
    .filter(score => typeof score === 'number' && !isNaN(score));
  
  if (validScores.length === 0) return 0;
  
  // Calculate weighted average (more recent events have higher weight)
  let weightedSum = 0;
  let totalWeight = 0;
  
  validScores.forEach((score, index) => {
    const weight = Math.pow(0.8, index); // Exponential decay for older events
    weightedSum += score * weight;
    totalWeight += weight;
  });
  
  return totalWeight > 0 ? weightedSum / totalWeight : 0;
}, [events]);

  return (
    <div className={`fixed top-20 right-0 bottom-0 w-96 bg-gradient-to-br from-gray-900/95 via-black/90 to-gray-900/95 backdrop-blur-xl border-l border-gray-700/50 transition-transform duration-300 z-30 shadow-2xl ${isOpen ? 'translate-x-0' : 'translate-x-full'
      }`}>
      {/* Header unchanged */}
      <div className="flex items-center justify-between p-6 border-b border-gray-700/50">
        <h3 className="text-xl font-semibold text-white">Control Center</h3>
        <button
          onClick={onToggle}
          className="p-2 hover:bg-white/10 rounded-lg text-gray-400 hover:text-white transition-all"
        >
          <ChevronRight size={20} className="transform rotate-180" />
        </button>
      </div>

      <div className="overflow-y-auto h-full pb-20 p-6 space-y-8">
        {/* Visual Settings section unchanged */}
        <div>
          <h4 className="text-lg font-medium text-gray-200 mb-4 flex items-center gap-2">
            <Settings size={18} className="text-blue-400" />
            Visual Settings
          </h4>

          {/* Visual settings sliders unchanged */}
          <div className="space-y-5">
            <CustomSlider
              value={settings.arcIntensity}
              onChange={(value) => onSettingsChange('arcIntensity', value)}
              min={0.5}
              max={3.0}
              step={0.1}
              label="Arc Intensity"
              unit="x"
              color="blue"
            />

            <CustomSlider
              value={settings.maxActiveArcs}
              onChange={(value) => onSettingsChange('maxActiveArcs', value)}
              min={5}
              max={50}
              step={5}
              label="Max Active Comets"
              unit=" comets"
              color="green"
            />

            <CustomSlider
              value={settings.rotationSpeed}
              onChange={(value) => onSettingsChange('rotationSpeed', value)}
              min={0}
              max={2}
              step={0.1}
              label="Globe Rotation Speed"
              unit="x"
              color="purple"
            />

          </div>
        </div>

        {/* Live Analytics - Using AnimatedThreatBar */}
        <div>
          <h4 className="text-lg font-medium text-gray-200 mb-4 flex items-center gap-2">
            <TrendingUp size={18} className="text-green-400" />
            Live Analytics
          </h4>

          <div className="grid grid-cols-2 gap-3 mb-4">
            <div className="bg-gradient-to-br from-blue-900/20 to-blue-800/10 rounded-xl p-4 border border-blue-800/30">
              <div className="text-xs text-blue-300 mb-1">Active Comets</div>
              <div className="text-2xl font-bold text-blue-400">{stats.activeComets}</div>
            </div>
          </div>

          <div className="space-y-3">
            {metrics && (
              <>
                {/* Replace the old threat score display with AnimatedThreatBar */}
                <AnimatedThreatBar
                  score={calculateCurrentThreatScore()}
                  isVisible={isOpen}
                />

                {/* Rest of metrics unchanged */}
                <div className="bg-gray-800/40 rounded-lg p-3">
                  <div className="text-xs text-gray-400 mb-2">Events Last Hour</div>
                  <div className="text-lg font-bold text-purple-400">{metrics.events_last_hour || 0}</div>
                </div>

                {metrics.top_countries && metrics.top_countries.length > 0 && (
                  <div className="bg-gray-800/40 rounded-lg p-3">
                    <div className="text-xs text-gray-400 mb-2">Top Source Countries</div>
                    <div className="space-y-1">
                      {metrics.top_countries.slice(0, 3).map((country, index) => (
                        <div key={country.country} className="flex justify-between items-center">
                          <span className="text-xs text-gray-300">{country.country}</span>
                          <span className="text-xs font-mono text-red-400">{country.count}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {metrics.top_attack_types && metrics.top_attack_types.length > 0 && (
                  <div className="bg-gray-800/40 rounded-lg p-3">
                    <div className="text-xs text-gray-400 mb-2">Attack Types</div>
                    <div className="space-y-1">
                      {metrics.top_attack_types.slice(0, 3).map((type, index) => (
                        <div key={type.type} className="flex justify-between items-center">
                          <span className="text-xs text-gray-300 capitalize">{type.type}</span>
                          <span className="text-xs font-mono text-yellow-400">{type.count}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {/* Recent Events */}
        <div>
          <h4 className="text-lg font-medium text-gray-200 mb-4 flex items-center gap-2">
            <Activity size={18} className="text-red-400" />
            Recent Attacks
          </h4>

          <div className="space-y-3 max-h-96 overflow-y-auto">
            {events.slice(0, 15).map((event, index) => {
              const threatScore = event.ml_score || 0;
              const getThreatColor = (score) => {
                if (score >= 0.8) return 'text-red-400 bg-red-900/20 border-red-800/50';
                if (score >= 0.6) return 'text-orange-400 bg-orange-900/20 border-orange-800/50';
                if (score >= 0.4) return 'text-yellow-400 bg-yellow-900/20 border-yellow-800/50';
                if (score >= 0.2) return 'text-green-400 bg-green-900/20 border-green-800/50';
                return 'text-blue-400 bg-blue-900/20 border-blue-800/50';
              };

              const colorClasses = getThreatColor(threatScore);

              return (
                <div key={event.id} className={`rounded-xl p-3 border transition-all duration-300 hover:scale-102 ${colorClasses}`}>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs text-gray-400">#{index + 1}</span>
                    <span className="text-xs text-gray-500">
                      {new Date(event.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  <div className="text-sm text-white mb-2 font-medium">
                    {event.src_country} → {event.dst_country}
                  </div>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-gray-400 capitalize">
                        {(event.attack_type || 'unknown').replace(/_/g, ' ')}
                      </span>
                      {event.volume_rps && (
                        <span className="text-xs text-gray-500">
                          {(event.volume_rps / 1000).toFixed(1)}k RPS
                        </span>
                      )}
                    </div>
                    <span className={`text-xs font-mono font-bold px-2 py-1 rounded ${colorClasses.split(' ')[0]}`}>
                      {(threatScore * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>
              );
            })}

            {events.length === 0 && (
              <div className="text-center text-gray-500 text-sm py-8">
                <Activity size={32} className="mx-auto mb-2 opacity-50" />
                <p>No attacks detected yet...</p>
                <p className="text-xs mt-1">Waiting for incoming threats</p>
              </div>
            )}
          </div>
        </div>

        {/* System Health */}
        {systemHealth && (
          <div>
            <h4 className="text-lg font-medium text-gray-200 mb-4 flex items-center gap-2">
              <Server size={18} className="text-blue-400" />
              System Health
            </h4>

            <div className="space-y-2">
              <div className="flex items-center justify-between p-3 bg-gray-800/40 rounded-lg">
                <div className="flex items-center gap-2">
                  <Database size={16} className={systemHealth.components?.database === 'connected' ? 'text-green-400' : 'text-red-400'} />
                  <span className="text-sm text-gray-300">Database</span>
                </div>
                <span className={`text-xs px-2 py-1 rounded font-mono ${systemHealth.components?.database === 'connected'
                    ? 'bg-green-900/30 text-green-400'
                    : 'bg-red-900/30 text-red-400'
                  }`}>
                  {systemHealth.components?.database || 'Unknown'}
                </span>
              </div>

              <div className="flex items-center justify-between p-3 bg-gray-800/40 rounded-lg">
                <div className="flex items-center gap-2">
                  <Cpu size={16} className={systemHealth.components?.ml_model === 'loaded' ? 'text-green-400' : 'text-yellow-400'} />
                  <span className="text-sm text-gray-300">ML Model</span>
                </div>
                <span className={`text-xs px-2 py-1 rounded font-mono ${systemHealth.components?.ml_model === 'loaded'
                    ? 'bg-green-900/30 text-green-400'
                    : 'bg-yellow-900/30 text-yellow-400'
                  }`}>
                  {systemHealth.components?.ml_model || 'Unknown'}
                </span>
              </div>

              <div className="flex items-center justify-between p-3 bg-gray-800/40 rounded-lg">
                <div className="flex items-center gap-2">
                  <Globe2 size={16} className={systemHealth.components?.enricher === 'ready' ? 'text-green-400' : 'text-gray-400'} />
                  <span className="text-sm text-gray-300">Enricher</span>
                </div>
                <span className={`text-xs px-2 py-1 rounded font-mono ${systemHealth.components?.enricher === 'ready'
                    ? 'bg-green-900/30 text-green-400'
                    : 'bg-gray-900/30 text-gray-400'
                  }`}>
                  {systemHealth.components?.enricher || 'Unknown'}
                </span>
              </div>

              <div className="text-xs text-gray-500 text-center pt-2">
                Status: {systemHealth.status || 'Unknown'} • Updated: {new Date().toLocaleTimeString()}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function AnimatedThreatBar({ score, isVisible }) {
  const [animatedScore, setAnimatedScore] = useState(0);
  const [displayScore, setDisplayScore] = useState(0);
  const animationRef = useRef(null);
  const lastScore = useRef(0);

  // Initialize with first score
  useEffect(() => {
    if (animatedScore === 0 && score > 0) {
      setAnimatedScore(score);
      setDisplayScore(score);
      lastScore.current = score;
    }
  }, [score, animatedScore]);

  useEffect(() => {
    if (!isVisible || score === undefined || score === null) return;

    // Cancel any existing animation
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
    }

    const targetScore = Math.max(0, Math.min(1, score)); // Clamp between 0 and 1
    const startScore = lastScore.current;
    const scoreDiff = Math.abs(targetScore - startScore);

    // Only animate if there's a meaningful change
    if (scoreDiff < 0.001) {
      setAnimatedScore(targetScore);
      setDisplayScore(targetScore);
      lastScore.current = targetScore;
      return;
    }

    const startTime = performance.now();
    // Adjust duration based on score difference for more responsive feel
    const baseDuration = 1200;
    const duration = Math.max(400, Math.min(baseDuration, baseDuration * scoreDiff * 2));

    const animate = (currentTime) => {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);

      // Smooth easing function with better responsiveness
      const easeOutCubic = 1 - Math.pow(1 - progress, 3);
      
      const currentScore = startScore + (targetScore - startScore) * easeOutCubic;
      setAnimatedScore(currentScore);
      setDisplayScore(currentScore);

      if (progress < 1) {
        animationRef.current = requestAnimationFrame(animate);
      } else {
        lastScore.current = targetScore;
      }
    };

    animationRef.current = requestAnimationFrame(animate);

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [score, isVisible]);

  // Use displayScore for all calculations to ensure consistency
  const percentage = displayScore * 100;

  const getColorByScore = (score) => {
    if (score >= 0.8) return {
      bg: 'from-red-600 via-red-500 to-red-400',
      text: 'text-red-400',
      accent: 'text-red-300',
      glow: 'shadow-red-400/30'
    };
    if (score >= 0.6) return {
      bg: 'from-orange-600 via-orange-500 to-orange-400',
      text: 'text-orange-400',
      accent: 'text-orange-300',
      glow: 'shadow-orange-400/30'
    };
    if (score >= 0.4) return {
      bg: 'from-yellow-600 via-yellow-500 to-yellow-400',
      text: 'text-yellow-400',
      accent: 'text-yellow-300',
      glow: 'shadow-yellow-400/30'
    };
    if (score >= 0.2) return {
      bg: 'from-green-600 via-green-500 to-green-400',
      text: 'text-green-400',
      accent: 'text-green-300',
      glow: 'shadow-green-400/30'
    };
    return {
      bg: 'from-blue-600 via-blue-500 to-blue-400',
      text: 'text-blue-400',
      accent: 'text-blue-300',
      glow: 'shadow-blue-400/30'
    };
  };

  const getThreatLabel = (score) => {
    if (score >= 0.8) return 'CRITICAL';
    if (score >= 0.6) return 'HIGH';
    if (score >= 0.4) return 'MEDIUM';
    if (score >= 0.2) return 'LOW';
    return 'MINIMAL';
  };

  const colors = getColorByScore(displayScore);

  return (
    <div className="bg-gradient-to-br from-gray-800/60 to-gray-900/40 rounded-xl p-4 border border-gray-700/30 hover:border-gray-600/50 transition-all duration-300">
      <div className="flex justify-between items-center mb-3">
        <span className="text-sm font-medium text-gray-200 flex items-center gap-2">
          <div 
            className={`w-2 h-2 rounded-full bg-gradient-to-r ${colors.bg} transition-all duration-300`}
            style={{
              animation: displayScore >= 0.7 ? 'pulse 2s ease-in-out infinite' : 'none'
            }}
          ></div>
          Threat Score
        </span>
        <div className="flex items-center gap-2">
          <span className={`text-lg font-bold ${colors.text} transition-all duration-300 drop-shadow-sm tabular-nums`}>
            {percentage.toFixed(1)}%
          </span>
          <div className={`px-2 py-1 rounded-md text-xs font-semibold ${colors.accent} bg-gradient-to-r ${colors.bg} bg-opacity-20 border border-current/20 ${colors.glow} shadow-sm transition-all duration-300`}>
            {getThreatLabel(displayScore)}
          </div>
        </div>
      </div>

      {/* Enhanced progress bar with smoother transitions */}
      <div className="relative w-full bg-gradient-to-r from-gray-700/40 to-gray-600/30 rounded-full h-4 overflow-hidden border border-gray-600/20">
        <div
          className={`h-full bg-gradient-to-r ${colors.bg} relative transition-none ${colors.glow} shadow-lg`}
          style={{ 
            width: `${Math.max(0, Math.min(100, percentage))}%`,
            transition: 'none' // Disable CSS transitions since we're using JS animation
          }}
        >
          {/* Enhanced shimmer effect */}
          <div 
            className="absolute inset-0 bg-gradient-to-r from-transparent via-white/30 to-transparent"
            style={{
              transform: 'translateX(-100%)',
              animation: displayScore > 0.1 ? 'shimmer 2s ease-in-out infinite' : 'none'
            }} 
          />

          {/* Glowing edge */}
          <div className="absolute right-0 top-0 w-1 h-full bg-white/60 blur-sm"></div>
        </div>

        {/* Pulse effect for high threat levels */}
        {displayScore >= 0.7 && (
          <div
            className="absolute top-0 left-0 h-full bg-red-400/20 rounded-full animate-pulse"
            style={{ width: `${percentage}%` }}
          />
        )}

        {/* Gradient overlay for depth */}
        <div className="absolute inset-0 bg-gradient-to-t from-black/10 to-transparent rounded-full pointer-events-none"></div>
      </div>

      {/* Progress indicators with smooth color transitions */}
      <div className="flex justify-between mt-2 text-xs">
        <span className="text-gray-500">0%</span>
        <div className="flex gap-4 text-gray-400 transition-all duration-300">
          <span className={displayScore >= 0.2 ? `${colors.text} font-medium` : 'text-gray-600'}>20%</span>
          <span className={displayScore >= 0.4 ? `${colors.text} font-medium` : 'text-gray-600'}>40%</span>
          <span className={displayScore >= 0.6 ? `${colors.text} font-medium` : 'text-gray-600'}>60%</span>
          <span className={displayScore >= 0.8 ? `${colors.text} font-medium` : 'text-gray-600'}>80%</span>
        </div>
        <span className="text-gray-500">100%</span>
      </div>
    </div>
  );
}


// function LoaderOverlay({ isInitializing }) {
//   const { progress } = useProgress();
//   const [showLoader, setShowLoader] = useState(true);
//   const [simulatedProgress, setSimulatedProgress] = useState(0);
//   const [currentStage, setCurrentStage] = useState(0);
  
//   // Generate random stages with dynamic durations and targets
//   useEffect(() => {
//     const generateRandomStages = () => {
//       const numStages = 4 + Math.floor(Math.random() * 2); // 4-5 stages
//       const stages = [];
//       let currentTarget = 0;

//       for (let i = 0; i < numStages; i++) {
//         const remaining = 100 - currentTarget;
//         const increment = i === numStages - 1 
//           ? remaining // Last stage goes to 100%
//           : Math.min(remaining, 10 + Math.floor(Math.random() * 25)); // Random 10-35% increment
        
//         stages.push({
//           target: currentTarget + increment,
//           duration: 1500 + Math.floor(Math.random() * 2500), // Random 1.5-4s duration
//           // Randomize loading messages
//           message: [
//             "Initializing globe systems...",
//             "Calibrating threat detection...",
//             "Loading particle effects...",
//             "Preparing attack vectors...",
//             "Configuring defense grid...",
//             "Synchronizing data streams..."
//           ][Math.floor(Math.random() * 6)]
//         });

//         currentTarget += increment;
//       }
//       return stages;
//     };

//     const stages = generateRandomStages();

//     let currentTimeout;
    
//     const animateStage = (stageIndex) => {
//       if (stageIndex >= stages.length) return;

//       const stage = stages[stageIndex];
//       const startProgress = stageIndex > 0 ? stages[stageIndex - 1].target : 0;
//       const startTime = Date.now();

//       const animate = () => {
//         const elapsed = Date.now() - startTime;
//         const progress = Math.min(1, elapsed / stage.duration);
        
//         // Easing function for smoother progression
//         const eased = 1 - Math.pow(1 - progress, 3);
//         const currentProgress = startProgress + (stage.target - startProgress) * eased;
        
//         setSimulatedProgress(Math.floor(currentProgress));

//         if (progress < 1) {
//           currentTimeout = requestAnimationFrame(animate);
//         } else {
//           setCurrentStage(stageIndex + 1);
//           // Small pause between stages
//           setTimeout(() => animateStage(stageIndex + 1), 400);
//         }
//       };

//       animate();
//     };

//     // Start the animation sequence
//     animateStage(0);

//     return () => {
//       if (currentTimeout) {
//         cancelAnimationFrame(currentTimeout);
//       }
//     };
//   }, []);

//   // Force minimum display time
//   useEffect(() => {
//     const timer = setTimeout(() => {
//       if (simulatedProgress >= 100) {
//         setShowLoader(false);
//       }
//     }, 1000); // Extra second after reaching 100%

//     return () => clearTimeout(timer);
//   }, [simulatedProgress]);

//   // Loading stages with more detailed messages
//   const stages = [
//     { 
//       message: "Initializing globe visualization...",
//       details: "Loading textures and 3D models"
//     },
//     { 
//       message: "Preparing particle systems...",
//       details: "Setting up comet effects"
//     },
//     { 
//       message: "Connecting to APIs and ML models...",
//       details: "Establishing data streams"
//     },
//     { 
//       message: "Finalizing DDoS monitoring system...",
//       details: "Calibrating threat detection"
//     }
//   ];

//   return (
//     <AnimatePresence>
//       {(showLoader || isInitializing) && (
//         <motion.div
//           key="loader"
//           className="absolute inset-0 bg-black/95 backdrop-blur-md flex items-center justify-center z-50"
//           initial={{ opacity: 0 }}
//           animate={{ opacity: 1 }}
//           exit={{ 
//             opacity: 0,
//             transition: { duration: 0.8, ease: "easeInOut" }
//           }}
//         >
//           <div className="text-center space-y-8 relative max-w-md mx-auto px-6">
//             {/* Complex animated loader */}
//             <div className="relative w-32 h-32 mx-auto">
//               {/* Outer rotating ring */}
//               <motion.div
//                 className="absolute inset-0 rounded-full border-4 border-blue-500/30 border-t-blue-500"
//                 animate={{ 
//                   rotate: 360,
//                   scale: [1, 1.05, 1],
//                 }}
//                 transition={{ 
//                   rotate: { repeat: Infinity, duration: 3, ease: "linear" },
//                   scale: { repeat: Infinity, duration: 2, ease: "easeInOut" }
//                 }}
//               />
              
//               {/* Stage progress indicators */}
//               <div className="absolute inset-3 rounded-full overflow-hidden">
//                 {[0, 1, 2, 3].map((stage) => (
//                   <motion.div
//                     key={stage}
//                     className="absolute inset-0 origin-bottom"
//                     initial={{ opacity: 0.3, scale: 0.8 }}
//                     animate={{ 
//                       opacity: currentStage > stage ? 1 : 0.3,
//                       scale: currentStage > stage ? 1 : 0.8
//                     }}
//                     style={{
//                       transform: `rotate(${stage * 90}deg)`,
//                       borderLeft: '2px solid rgba(59, 130, 246, 0.5)'
//                     }}
//                   />
//                 ))}
//               </div>
              
//               {/* Inner pulsing circle */}
//               <motion.div
//                 className="absolute inset-4 rounded-full bg-gradient-to-br from-blue-600/20 to-blue-400/40"
//                 animate={{ 
//                   scale: [0.8, 1.1, 0.8],
//                   opacity: [0.5, 0.8, 0.5],
//                 }}
//                 transition={{
//                   duration: 2,
//                   repeat: Infinity,
//                   ease: "easeInOut"
//                 }}
//               />
//             </div>

//             {/* Progress percentage */}
//             <motion.div 
//               className="text-4xl font-bold bg-gradient-to-r from-blue-400 to-cyan-300 bg-clip-text text-transparent"
//               animate={{
//                 scale: simulatedProgress === 100 ? [1, 1.1, 1] : 1
//               }}
//             >
//               {simulatedProgress}%
//             </motion.div>

//             {/* Current stage message */}
//             <div className="space-y-2">
//               <AnimatePresence mode="wait">
//                 <motion.div
//                   key={currentStage}
//                   initial={{ y: 20, opacity: 0 }}
//                   animate={{ y: 0, opacity: 1 }}
//                   exit={{ y: -20, opacity: 0 }}
//                   transition={{ duration: 0.3 }}
//                   className="h-16"
//                 >
//                   <div className="text-lg text-white font-medium">
//                     {stages[currentStage]?.message}
//                   </div>
//                   <div className="text-sm text-gray-400 mt-1">
//                     {stages[currentStage]?.details}
//                   </div>
//                 </motion.div>
//               </AnimatePresence>
//             </div>

//             {/* Stage indicators */}
//             <div className="flex justify-center gap-2">
//               {[0, 1, 2, 3].map((stage) => (
//                 <motion.div
//                   key={stage}
//                   className="w-2 h-2 rounded-full bg-blue-500/30"
//                   animate={{
//                     backgroundColor: currentStage >= stage ? 'rgb(59, 130, 246)' : 'rgba(59, 130, 246, 0.3)',
//                     scale: currentStage === stage ? [1, 1.3, 1] : 1
//                   }}
//                   transition={{ duration: 0.3 }}
//                 />
//               ))}
//             </div>

//             {/* Bottom decorative line */}
//             <motion.div
//               className="h-0.5 bg-gradient-to-r from-transparent via-blue-500/50 to-transparent"
//               animate={{
//                 scaleX: [0, 1, 0],
//                 opacity: [0, 1, 0],
//               }}
//               transition={{
//                 duration: 2,
//                 repeat: Infinity,
//                 ease: "easeInOut"
//               }}
//             />
//           </div>
//         </motion.div>
//       )}
//     </AnimatePresence>
//   );
// }

function DynamicCameraController({ events, isDynamicCamera, settings }) {
  const { camera, scene } = useThree();
  const controlsRef = useRef();
  const [currentTarget, setCurrentTarget] = useState(null);
  const [isTracking, setIsTracking] = useState(false);
  const lastTargetTime = useRef(0);
  const targetCooldown = 8000; // 8 seconds between targets

  // Get OrbitControls ref
  useEffect(() => {
    const controls = scene.getObjectByName('orbit-controls');
    if (controls) {
      controlsRef.current = controls;
    }
  }, [scene]);

  // Dynamic camera logic - improved to track actual hotspots
  useFrame(() => {
    if (!isDynamicCamera || !events.length || isTracking) return;

    const now = Date.now();
    if (now - lastTargetTime.current < targetCooldown) return;

    // Find clusters of high-threat events in recent timeframe
    const recentEvents = events.slice(0, 20); // Last 20 events
    const highThreatEvents = recentEvents.filter(e => e.ml_score > 0.5);
    
    if (highThreatEvents.length === 0) return;

    // Group events by geographic proximity (within ~500km)
    const clusters = findEventClusters(highThreatEvents);
    
    // Find the most intense cluster
    const hotspotCluster = clusters.reduce((best, cluster) => {
      const intensity = cluster.events.reduce((sum, e) => sum + e.ml_score, 0);
      const avgThreat = intensity / cluster.events.length;
      const clusterScore = avgThreat * cluster.events.length; // Weighted by event count
      
      return clusterScore > best.score ? { cluster, score: clusterScore } : best;
    }, { cluster: null, score: 0 });

    if (hotspotCluster.cluster && hotspotCluster.score > 2.0) { // Minimum threshold
      animateToHotspot(hotspotCluster.cluster);
      lastTargetTime.current = now;
    }
  });

  // Group events by geographic proximity
  const findEventClusters = useCallback((events) => {
    const clusters = [];
    const processed = new Set();

    events.forEach((event, index) => {
      if (processed.has(index)) return;

      const cluster = { center: { lat: event.dst_lat, lon: event.dst_lon }, events: [event] };
      processed.add(index);

      // Find nearby events (within ~5 degrees lat/lon ≈ 500km)
      events.forEach((otherEvent, otherIndex) => {
        if (processed.has(otherIndex) || index === otherIndex) return;

        const distance = Math.sqrt(
          Math.pow(event.dst_lat - otherEvent.dst_lat, 2) +
          Math.pow(event.dst_lon - otherEvent.dst_lon, 2)
        );

        if (distance < 5) { // Cluster threshold
          cluster.events.push(otherEvent);
          processed.add(otherIndex);
          
          // Update cluster center to centroid
          const avgLat = cluster.events.reduce((sum, e) => sum + e.dst_lat, 0) / cluster.events.length;
          const avgLon = cluster.events.reduce((sum, e) => sum + e.dst_lon, 0) / cluster.events.length;
          cluster.center = { lat: avgLat, lon: avgLon };
        }
      });

      if (cluster.events.length > 0) {
        clusters.push(cluster);
      }
    });

    return clusters;
  }, []);

  const animateToHotspot = useCallback((cluster) => {
    if (!cluster || isTracking) return;

    setIsTracking(true);
    setCurrentTarget(cluster);

    const centerPos = latLonToVec3(cluster.center.lat, cluster.center.lon, 100);
    
    // Calculate optimal viewing position based on cluster spread
    const maxDistance = Math.max(
      ...cluster.events.map(e => {
        const eventPos = latLonToVec3(e.dst_lat, e.dst_lon, 100);
        return centerPos.distanceTo(eventPos);
      })
    );

    // Position camera for optimal viewing of the cluster
    const viewDistance = Math.max(180, maxDistance * 3 + 50);
    
    // Add some randomness to avoid repetitive movements
    const angle = Math.random() * Math.PI * 2;
    const elevation = (Math.random() - 0.5) * 0.3; // Slight elevation variation
    
    const cameraPos = centerPos.clone().normalize().multiplyScalar(viewDistance);
    
    // Add orbital variation
    const tangent = new THREE.Vector3(-cameraPos.z, 0, cameraPos.x).normalize();
    const binormal = cameraPos.clone().cross(tangent).normalize();
    
    cameraPos.add(tangent.multiplyScalar(Math.cos(angle) * 40));
    cameraPos.add(binormal.multiplyScalar(Math.sin(angle) * 40));
    cameraPos.add(centerPos.clone().normalize().multiplyScalar(elevation * 30));

    const duration = 4 + Math.random() * 2; // 4-6 seconds
    const holdDuration = 3000 + Math.random() * 2000; // 3-5 seconds

    console.log(`🎥 Camera tracking hotspot: ${cluster.events.length} events, avg threat: ${(cluster.events.reduce((sum, e) => sum + e.ml_score, 0) / cluster.events.length * 100).toFixed(0)}%`);

    // Smooth approach animation
    gsap.to(camera.position, {
      x: cameraPos.x,
      y: cameraPos.y,
      z: cameraPos.z,
      duration: duration,
      ease: "power2.inOut",
      onUpdate: () => {
        camera.lookAt(centerPos);
        if (controlsRef.current) {
          controlsRef.current.target.copy(centerPos);
          controlsRef.current.update();
        }
      },
      onComplete: () => {
        // Hold position to observe the hotspot
        setTimeout(() => {
          // Smooth return to default overview
          const returnDuration = 3 + Math.random() * 1;
          
          gsap.to(camera.position, {
            x: 250 + (Math.random() - 0.5) * 100, // Add slight randomness to default position
            y: 50 + (Math.random() - 0.5) * 100,
            z: 150 + (Math.random() - 0.5) * 50,
            duration: returnDuration,
            ease: "power2.inOut",
            onUpdate: () => {
              camera.lookAt(0, 0, 0);
              if (controlsRef.current) {
                controlsRef.current.target.set(0, 0, 0);
                controlsRef.current.update();
              }
            },
            onComplete: () => {
              setIsTracking(false);
              setCurrentTarget(null);
            }
          });
        }, holdDuration);
      }
    });

    // Add subtle camera shake during tracking for drama
    if (cluster.events.some(e => e.ml_score > 0.8)) {
      const shakeTimeline = gsap.timeline({ repeat: 3 });
      shakeTimeline.to(camera.position, {
        x: cameraPos.x + Math.random() * 4 - 2,
        y: cameraPos.y + Math.random() * 4 - 2,
        z: cameraPos.z + Math.random() * 4 - 2,
        duration: 0.1,
        ease: "power2.inOut"
      });
    }

  }, [camera, isTracking]);

  return null;
}

// Enhanced Threat Level Legend with better styling
function ThreatLevelLegend() {
  return (
    <>
      {/* Main threat legend */}
      <div className="fixed bottom-6 left-6 z-40 bg-gradient-to-br from-gray-900/90 via-black/80 to-gray-900/90 backdrop-blur-xl rounded-2xl p-5 border border-gray-700/50 shadow-2xl">
        <div className="text-sm font-semibold mb-4 text-white flex items-center gap-2">
          <Target size={18} className="text-red-400" />
          Threat Levels
        </div>
        <div className="space-y-3">
          {[
            { level: 'Critical', color: 'bg-red-500', range: '80-100%', textColor: 'text-red-400' },
            { level: 'High', color: 'bg-orange-500', range: '60-80%', textColor: 'text-orange-400' },
            { level: 'Medium', color: 'bg-yellow-500', range: '40-60%', textColor: 'text-yellow-400' },
            { level: 'Low', color: 'bg-green-500', range: '20-40%', textColor: 'text-green-400' },
            { level: 'Minimal', color: 'bg-blue-500', range: '0-20%', textColor: 'text-blue-400' }
          ].map(item => (
            <div key={item.level} className="flex items-center gap-3 group hover:bg-gray-800/30 rounded-lg p-2 transition-all">
              <div className={`w-4 h-2 rounded-full ${item.color} shadow-lg group-hover:shadow-xl`}></div>
              <span className={`text-sm flex-1 font-medium ${item.textColor}`}>{item.level}</span>
              <span className="text-xs text-gray-500 font-mono">{item.range}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Stats component positioned to the right of threat levels */}
      <div className="fixed bottom-6 left-80 z-40">
        <div className="bg-gray-900/80 backdrop-blur-lg rounded-lg p-2 border border-gray-700/50">
          {process.env.NODE_ENV === 'development' && (
            <Suspense fallback={null}>
              {/* Custom Stats positioning */}
              <primitive object={{
                update: () => {
                  const statsContainer = document.getElementById('stats-container');
                  if (statsContainer && window.stats) {
                    statsContainer.appendChild(window.stats.dom);
                  }
                }
              }} />
            </Suspense>
          )}
        </div>
      </div>
    </>
  );
}
// Main Application Component
export default function AdvancedCometDDoSMap() {
  // State management
  const [events, setEvents] = useState([]);
  const [isConnected, setIsConnected] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [statusPanelVisible, setStatusPanelVisible] = useState(false);
  const [timelapseSpeed, setTimelapseSpeed] = useState(1.0);
  const [connectionAttempts, setConnectionAttempts] = useState(0);
  const [systemHealth, setSystemHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [isInitializing, setIsInitializing] = useState(true);
  const [connectionType, setConnectionType] = useState('disconnected'); // Add this
  const [timelapseMultiplier, setTimelapseMultiplier] = useState(1.0);
  const [lastEventTime, setLastEventTime] = useState(Date.now());
  const [isDynamicCamera, setIsDynamicCamera] = useState(false);

  // Enhanced settings
  const [settings, setSettings] = useState({
    arcIntensity: 0.7,
    maxActiveArcs: 200,
    rotationSpeed: 0.3,
    autoRotate: false,
    showEmitters: true,
    performanceMode: false,
    cometDuration: 3.5
  });

  const wsServiceRef = useRef(null);
  const apiServiceRef = useRef(null);

  // Helper functions
  const addEvent = useCallback((newEvent) => {
    setEvents(prev => [newEvent, ...prev.slice(0, 999)]);
    setLastEventTime(Date.now());
  }, []);

  const getCometDuration = useCallback(() => {
    return Math.max(1.0, settings.cometDuration / Math.sqrt(timelapseSpeed));
  }, [settings.cometDuration, timelapseSpeed]);

  const handleClear = useCallback(() => {
    setEvents([]);
  }, []);

  const handleSettingsChange = useCallback((key, value) => {
    setSettings(prev => ({ ...prev, [key]: value }));
  }, []);

  // Computed stats
  const stats = useMemo(() => {
    const activeComets = events.length > 0 ? Math.min(events.length, settings.maxActiveArcs) : 0;
    return {
      totalEvents: events.length,
      activeComets,
      averageScore: events.length > 0 ? events.reduce((acc, e) => acc + (e.ml_score || 0), 0) / events.length : 0
    };
  }, [events.length, settings.maxActiveArcs]);



  useEffect(() => {
    let timelapseInterval = null;

    if (process.env.NODE_ENV === 'development') {
      import('@react-three/drei').then(({ Stats }) => {
        const stats = new Stats();
        stats.showPanel(0); // 0: fps, 1: ms, 2: mb, 3+: custom
        stats.dom.style.position = 'static';
        stats.dom.style.left = 'auto';
        stats.dom.style.top = 'auto';
        window.stats = stats;

        const container = document.getElementById('stats-container');
        if (container) {
          container.appendChild(stats.dom);
        }

        function animate() {
          stats.begin();
          // monitored code goes here
          stats.end();
          requestAnimationFrame(animate);
        }
        animate();
      });
    }

    if (timelapseSpeed > 1.0 && events.length > 0) {
      // Calculate the delay based on timelapse speed
      const baseDelay = 2000; // Base delay of 2 seconds
      const adjustedDelay = baseDelay / timelapseSpeed;

      timelapseInterval = setInterval(() => {
        const now = Date.now();
        if (now - lastEventTime > adjustedDelay && !isPaused) {
          // Trigger events faster by reducing the effective time between events
          setTimelapseMultiplier(timelapseSpeed);
        }
      }, adjustedDelay);
    } else {
      setTimelapseMultiplier(1.0);
    }

    return () => {
      if (timelapseInterval) {
        clearInterval(timelapseInterval);
      }
    };
  }, [timelapseSpeed, events.length, lastEventTime, isPaused]);

  useEffect(() => {
  // Update metrics more frequently for better real-time feel
  const updateInterval = setInterval(() => {
    if (events.length > 0) {
      // Trigger a re-render of metrics-dependent components
      const currentTime = Date.now();
      // This will cause components that depend on events to recalculate
    }
  }, 1000); // Update every second

  return () => clearInterval(updateInterval);
}, [events]);

  // Make wsServiceRef available globally for status checking
  useEffect(() => {
    window.wsServiceRef = wsServiceRef;
    return () => {
      delete window.wsServiceRef;
    };
  }, []);

  // Initialize services
  useEffect(() => {
    console.log('🚀 Initializing Enhanced Services with instant connection...');
    setIsInitializing(true);

    // Initialize API service
    apiServiceRef.current = new EnhancedApiService();

    // Initialize WebSocket service  
    wsServiceRef.current = new EnhancedWebSocketService();
    const enhancedWS = wsServiceRef.current;
    const apiService = apiServiceRef.current;

    let isMounted = true;

    const initializeServicesInstantly = async () => {
      try {
        // Immediately show connecting status
        setConnectionType('connecting');

        // Test API connection with very short timeout for instant feedback
        const apiHealthPromise = Promise.race([
          apiService.testConnection(),
          new Promise(resolve => setTimeout(() => resolve(false), 1000)) // 1 second max
        ]);

        // Setup WebSocket handlers before connecting
        enhancedWS.onConnect(() => {
          if (isMounted) {
            console.log('✅ WebSocket connected instantly');
            const isReal = enhancedWS.isRealConnection();
            setIsConnected(isReal);
            setConnectionType(isReal ? 'live' : 'mock');
            setConnectionAttempts(0);
            setIsInitializing(false);
          }
        });

        enhancedWS.onDisconnect(() => {
          if (isMounted) {
            console.log('❌ WebSocket disconnected');
            setIsConnected(false);
            setConnectionType('disconnected');
          }
        });

        enhancedWS.onEvent((event) => {
          if (isMounted && !isPaused) {
            console.log('📡 New event received:', event.id);
            addEvent(event);
          }
        });

        enhancedWS.onError((error) => {
          if (isMounted) {
            console.error('⚠️ WebSocket error:', error);
            setIsConnected(false);
            setConnectionType('error');
            setConnectionAttempts(prev => prev + 1);
          }
        });

        // Start both API health check and WebSocket connection simultaneously
        const [isApiHealthy] = await Promise.allSettled([
          apiHealthPromise,
          enhancedWS.connect()
        ]);

        // Get initial data immediately regardless of API status
        const [healthResult, metricsResult] = await Promise.allSettled([
          apiService.getHealth(),
          apiService.getMetrics()
        ]);

        if (isMounted) {
          // Set health data (will be mock if API unavailable)
          if (healthResult.status === 'fulfilled') {
            setSystemHealth(healthResult.value);
          }
          if (metricsResult.status === 'fulfilled') {
            setMetrics(metricsResult.value);
          }

          // Always set initialization as complete
          setIsInitializing(false);

          // Log connection status
          const wsStatus = enhancedWS.getConnectionStatus();
          console.log(`🔗 Services initialized - WS: ${wsStatus}, API: ${isApiHealthy.value ? 'Healthy' : 'Mock'}`);
        }

        // Set up rapid periodic updates for better real-time feel
        const rapidUpdateInterval = setInterval(async () => {
          if (isMounted) {
            try {
              const [health, metricsData] = await Promise.allSettled([
                apiService.getHealth(),
                apiService.getMetrics()
              ]);

              if (health.status === 'fulfilled') setSystemHealth(health.value);
              if (metricsData.status === 'fulfilled') setMetrics(metricsData.value);
            } catch (error) {
              console.warn('Failed to update system status:', error);
            }
          }
        }, 5000); // Update every 5 seconds for more responsive UI

        // Cleanup function
        return () => {
          clearInterval(rapidUpdateInterval);
        };

      } catch (error) {
        console.error('❌ Failed to initialize services:', error);
        if (isMounted) {
          setConnectionAttempts(prev => prev + 1);
          setConnectionType('error');
          setIsInitializing(false);

          // Even on error, ensure we have some data (mock)
          setTimeout(() => {
            if (isMounted && wsServiceRef.current) {
              wsServiceRef.current._fallbackToMockData();
            }
          }, 1000);
        }
      }
    };

    // Start initialization immediately
    const cleanupPromise = initializeServicesInstantly();

    // Cleanup function
    return () => {
      isMounted = false;

      cleanupPromise.then(cleanup => {
        if (cleanup && typeof cleanup === 'function') {
          cleanup();
        }
      });

      if (wsServiceRef.current) {
        wsServiceRef.current.disconnect();
      }
    };
  }, []);

  useEffect(() => {
    const handleVisibilityChange = () => {
      if (!document.hidden && wsServiceRef.current) {
        // Page became visible, try to reconnect immediately if disconnected
        const status = wsServiceRef.current.getConnectionStatus();
        if (status === 'Disconnected' || status === 'Mock Data') {
          console.log('🔄 Page visible - attempting instant reconnection...');
          wsServiceRef.current.connect();
        }
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => document.removeEventListener('visibilitychange', handleVisibilityChange);
  }, []);

  // Connection status
  const connectionStatus = useMemo(() => {
    if (wsServiceRef.current) {
      return wsServiceRef.current.getConnectionStatus();
    }
    if (isInitializing) return 'Initializing...';
    return 'Disconnected';
  }, [isConnected, connectionAttempts, isInitializing, connectionType]);

  return (
    <div className="relative w-full h-screen bg-black overflow-hidden">
      {/* Control Header */}
      <ControlHeader
        stats={stats}
        isConnected={isConnected}
        isPaused={isPaused}
        onPlayPause={() => setIsPaused(!isPaused)}
        onClear={handleClear}
        onToggleSidebar={() => setSidebarOpen(!sidebarOpen)}
        timelapseSpeed={timelapseSpeed}
        onTimelapseChange={setTimelapseSpeed}
        connectionStatus={connectionStatus}
        systemHealth={systemHealth}
        isDynamicCamera={isDynamicCamera}
        onToggleDynamicCamera={() => setIsDynamicCamera(!isDynamicCamera)}
      />

      {/* Main 3D Canvas */}
      <div className="absolute inset-0 pt-16">
        <Canvas
          camera={{ position: [0, 0, 250], fov: 50 }}
          gl={{
            antialias: true,
            alpha: true,
            powerPreference: "high-performance"
          }}
          style={{
            background: 'radial-gradient(ellipse at center, #0a0a23 0%, #000000 70%, #0a0a0a 100%)'
          }}
          dpr={Math.min(window.devicePixelRatio, 2)}
        >
          <React.Suspense fallback={null}>
            <Scene
              events={events}
              settings={settings}
              isPaused={isPaused}
              timelapseMultiplier={timelapseMultiplier}
              isDynamicCamera={isDynamicCamera}
            />
            <OrbitControls
              enableDamping
              dampingFactor={0.05}
              rotateSpeed={0.5}
              zoomSpeed={0.8}
              minDistance={150}
              maxDistance={600}
              autoRotate={false}
              enablePan={true}
            />
            {process.env.NODE_ENV === 'development' && <Stats />}
          </React.Suspense>
        </Canvas>
      </div>

      {/* System Status Panel */}
      <SystemStatusPanel
        stats={stats}
        systemHealth={systemHealth}
        metrics={metrics}
        isVisible={statusPanelVisible}
        onToggle={() => setStatusPanelVisible(!statusPanelVisible)}
      />

      {/* Enhanced Sidebar */}
      <EnhancedSidebar
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
        events={events}
        settings={settings}
        onSettingsChange={handleSettingsChange}
        stats={stats}
        metrics={metrics}
        systemHealth={systemHealth}
      />

      {/* Threat Level Legend */}
      <ThreatLevelLegend />

      {/* Connection Status Toast */}
      {!isConnected && !isInitializing && (
        <div className="absolute top-24 left-1/2 transform -translate-x-1/2 z-50">
          <div className="bg-yellow-600/20 backdrop-blur-xl border border-yellow-600/50 rounded-xl px-4 py-3 flex items-center gap-3">
            <div className="w-3 h-3 bg-yellow-400 rounded-full animate-pulse"></div>
            <span className="text-yellow-200 text-sm font-medium">{connectionStatus}</span>
          </div>
        </div>
      )}

      {/* Pause Overlay */}
      {isPaused && (
        <div className="absolute inset-0 bg-black/40 backdrop-blur-sm flex items-center justify-center z-50 pointer-events-none">
          <div className="bg-gradient-to-br from-gray-900/95 via-black/90 to-gray-900/95 backdrop-blur-xl rounded-3xl p-10 text-center border border-gray-700/50 pointer-events-auto shadow-2xl">
            <div className="text-6xl mb-6">⏸️</div>
            <div className="text-2xl font-bold text-white mb-3">Comet Stream Paused</div>
            <div className="text-gray-300 mb-6">Real-time monitoring suspended</div>
            <button
              onClick={() => setIsPaused(false)}
              className="px-8 py-3 bg-green-600/20 hover:bg-green-600/30 text-green-400 border border-green-600/50 rounded-xl transition-all transform hover:scale-105 flex items-center gap-3 mx-auto font-semibold"
            >
              <Play size={20} />
              Resume Monitoring
            </button>
          </div>
        </div>
      )}

      <LoaderOverlay isInitializing={isInitializing} />

      {/* Custom CSS for enhanced sliders */}
      <style jsx="true">{`
        .slider-enhanced {
          background: linear-gradient(to right, 
            rgba(59, 130, 246, 0.3) 0%,
            rgba(139, 92, 246, 0.3) 50%,
            rgba(236, 72, 153, 0.3) 100%
          );
        }
          @keyframes shimmer {
          0% { 
            transform: translateX(-100%);
            opacity: 0;
          }
          50% {
            opacity: 1;
          }
          100% { 
            transform: translateX(100%);
            opacity: 0;
          }
        }
        .animate-shimmer {
          animation: shimmer 2s ease-in-out infinite;
        }
        
        .slider-enhanced::-webkit-slider-thumb {
          appearance: none;
          width: 20px;
          height: 20px;
          border-radius: 50%;
          background: linear-gradient(135deg, #3b82f6, #8b5cf6);
          cursor: pointer;
          border: 2px solid rgba(255, 255, 255, 0.3);
          box-shadow: 
            0 0 0 3px rgba(59, 130, 246, 0.3),
            0 4px 12px rgba(0, 0, 0, 0.4);
          transition: all 0.2s ease;
        }
        
        .slider-enhanced::-webkit-slider-thumb:hover {
          transform: scale(1.2);
          box-shadow: 
            0 0 0 5px rgba(59, 130, 246, 0.4),
            0 6px 16px rgba(0, 0, 0, 0.5);
        }
        
        .hover\\:scale-102:hover {
          transform: scale(1.02);
        }
      `}</style>
    </div>
  );
}




























// import React, { useState, useEffect, useCallback, useRef, useMemo } from 'react';
// import { Canvas, useFrame, useThree } from '@react-three/fiber';
// import { OrbitControls, Stats } from '@react-three/drei';
// import * as THREE from 'three';
// import { gsap } from 'gsap';
// import {
//   ChevronRight, Play, Pause, Settings, RotateCcw,
//   Shield, Wifi, WifiOff, Activity, Target, Clock,
//   Info
// } from 'lucide-react';
// import SourceEmitter from './SourceEmmiter';
// // Enhanced WebSocket service with better mock data
// class EnhancedWebSocketService {
//   constructor() {
//     this.handlers = {};
//     this.isConnected = false;
//     this.mockDataInterval = null;
//     this.eventIdCounter = 0;

//     this.handleConnect = this.handleConnect.bind(this);
//     this.handleDisconnect = this.handleDisconnect.bind(this);
//     this.handleEvent = this.handleEvent.bind(this);
//     this.handleError = this.handleError.bind(this);
//   }

//   handleConnect() {
//     this.isConnected = true;
//     console.log('Enhanced WebSocket connected');
//     this.handlers.connect?.();
//   }

//   handleDisconnect() {
//     this.isConnected = false;
//     console.log('Enhanced WebSocket disconnected');
//     this.handlers.disconnect?.();
//   }

//   handleEvent(event) {
//     console.log('Enhanced WebSocket event:', event.id);
//     this.handlers.event?.(event);
//   }

//   handleError(error) {
//     console.error('Enhanced WebSocket error:', error);
//     this.isConnected = false;
//     this.handlers.error?.(error);
//     this._startMockDataFallback();
//   }

//   onConnect(handler) { this.handlers.connect = handler; }
//   onDisconnect(handler) { this.handlers.disconnect = handler; }
//   onEvent(handler) { this.handlers.event = handler; }
//   onError(handler) { this.handlers.error = handler; }

//   async connect() {
//     try {
//       console.log('Enhanced WebSocket: Starting connection...');
//       this._startMockDataFallback();
//     } catch (error) {
//       console.error('Enhanced WebSocket connection error:', error);
//       this._startMockDataFallback();
//     }
//   }

//   _startMockDataFallback() {
//     console.log('Enhanced WebSocket: Starting mock data...');

//     if (this.mockDataInterval) {
//       clearInterval(this.mockDataInterval);
//     }

//     setTimeout(() => {
//       this.isConnected = true;
//       this.handlers.connect?.();
//       this._startMockData();
//     }, 1000);
//   }

//   _startMockData() {
//     console.log('Enhanced WebSocket: Mock data generation active');

//     this.mockDataInterval = setInterval(() => {
//       const mockEvent = this._generateMockEvent();
//       this.handlers.event?.(mockEvent);
//     }, 1500 + Math.random() * 2500); // 1.5-4 second intervals
//   }

//   _generateMockEvent() {
//     const countries = [
//       { name: 'China', code: 'CN', lat: 35.8617, lon: 104.1954 },
//       { name: 'Russia', code: 'RU', lat: 61.5240, lon: 105.3188 },
//       { name: 'United States', code: 'US', lat: 37.0902, lon: -95.7129 },
//       { name: 'Brazil', code: 'BR', lat: -14.2350, lon: -51.9253 },
//       { name: 'India', code: 'IN', lat: 20.5937, lon: 78.9629 },
//       { name: 'Germany', code: 'DE', lat: 51.1657, lon: 10.4515 },
//       { name: 'Japan', code: 'JP', lat: 36.2048, lon: 138.2529 },
//       { name: 'Australia', code: 'AU', lat: -25.2744, lon: 133.7751 },
//       { name: 'France', code: 'FR', lat: 46.6032, lon: 1.8883 },
//       { name: 'United Kingdom', code: 'GB', lat: 55.3781, lon: -3.4360 }
//     ];

//     const src = countries[Math.floor(Math.random() * countries.length)];
//     let dst = countries[Math.floor(Math.random() * countries.length)];
//     while (dst.code === src.code) {
//       dst = countries[Math.floor(Math.random() * countries.length)];
//     }

//     this.eventIdCounter++;
//     return {
//       id: `attack_${Date.now()}_${this.eventIdCounter}`,
//       timestamp: new Date().toISOString(),
//       src_ip: `${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`,
//       dst_ip: `${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}.${Math.floor(Math.random() * 256)}`,
//       src_lat: src.lat + (Math.random() - 0.5) * 8,
//       src_lon: src.lon + (Math.random() - 0.5) * 8,
//       dst_lat: dst.lat + (Math.random() - 0.5) * 8,
//       dst_lon: dst.lon + (Math.random() - 0.5) * 8,
//       src_country: src.name,
//       dst_country: dst.name,
//       src_country_code: src.code,
//       dst_country_code: dst.code,
//       ml_score: Math.random(),
//       attack_type: ['volumetric', 'protocol', 'application', 'reflection'][Math.floor(Math.random() * 4)],
//       volume_rps: Math.floor(Math.random() * 15000) + 500
//     };
//   }

//   disconnect() {
//     console.log('Enhanced WebSocket: Disconnecting...');

//     if (this.mockDataInterval) {
//       clearInterval(this.mockDataInterval);
//       this.mockDataInterval = null;
//     }

//     this.isConnected = false;
//   }
// }

// // Utility functions for coordinates and great circle paths
// function latLonToVec3(lat, lon, radius = 100) {
//   const phi = (90 - lat) * (Math.PI / 180);
//   const theta = (lon + 180) * (Math.PI / 180);
//   const x = -radius * Math.sin(phi) * Math.cos(theta);
//   const z = radius * Math.sin(phi) * Math.sin(theta);
//   const y = radius * Math.cos(phi);
//   return new THREE.Vector3(x, y, z);
// }

// function createGreatCirclePath(srcLat, srcLon, dstLat, dstLon, radius = 100, segments = 120, altitudeFactor = 0.18) {
//   const start = latLonToVec3(srcLat, srcLon, radius);
//   const end = latLonToVec3(dstLat, dstLon, radius);


//   const distance = start.distanceTo(end);
//   const altitude = Math.min(distance * altitudeFactor, radius * 0.45);


//   const points = [];
//   for (let i = 0; i <= segments; i++) {
//     const t = i / segments;
//     // Interpolate on the chord then push out to the sphere surface and add arc bump
//     const point = new THREE.Vector3().lerpVectors(start, end, t);
//     point.normalize();
//     const arcHeight = Math.sin(Math.PI * t) * altitude;
//     point.multiplyScalar(radius + arcHeight);
//     points.push(point);
//   }


//   // Guarantee first point exactly matches emitter tip (avoid tiny mismatch)
//   points[0].copy(start.clone().normalize().multiplyScalar(radius + Math.sin(0) * altitude));
//   points[points.length - 1].copy(end.clone().normalize().multiplyScalar(radius + Math.sin(Math.PI) * altitude));


//   return points;
// }

// // Color schemes for different threat levels
// const threatColors = {
//   critical: { primary: '#ff1744', secondary: '#ff5722', trail: '#ffeb3b', glow: '#ff4081' },
//   high: { primary: '#ff6d00', secondary: '#ff9800', trail: '#ffc107', glow: '#ff8a50' },
//   medium: { primary: '#ffc107', secondary: '#ffeb3b', trail: '#fff59d', glow: '#ffca28' },
//   low: { primary: '#4caf50', secondary: '#8bc34a', trail: '#c8e6c9', glow: '#66bb6a' },
//   minimal: { primary: '#2196f3', secondary: '#03a9f4', trail: '#b3e5fc', glow: '#42a5f5' }
// };
// function getThreatLevel(score) {
//   if (score >= 0.8) return 'critical';
//   if (score >= 0.6) return 'high';
//   if (score >= 0.4) return 'medium';
//   if (score >= 0.2) return 'low';
//   return 'minimal';
// }


// const trailVertexShader = `
// varying float vDistance;
// varying vec2 vUv;
// void main(){
// vUv = uv;
// vDistance = uv.x;
// gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
// }
// `;


// const trailFragmentShader = `
// precision highp float;
// uniform float time;
// uniform float progress;
// uniform float fadeOut;
// uniform vec3 colorPrimary;
// uniform vec3 colorSecondary;
// uniform vec3 colorTrail;
// uniform float intensity;
// uniform float trailLength;
// varying float vDistance;


// void main(){
// // head glow (narrow gaussian)
// float headGlow = exp(-60.0 * pow((vDistance - progress), 2.0));
// // the trail area
// float trailStart = max(0.0, progress - trailLength);
// float inTrail = smoothstep(trailStart, progress, vDistance);
// // taper the trail (so tail fades)
// float taper = pow(1.0 - (progress - vDistance) / trailLength, 2.0);
// taper = clamp(taper, 0.0, 1.0);
// // small animated shimmer
// float pulse = 0.5 + 0.5 * sin(time * 20.0 + vDistance * 50.0);
// float trailIntensity = inTrail * (0.6 + 0.4 * pulse) * taper;


// vec3 col = mix(colorTrail, colorSecondary, vDistance);
// col = mix(col, colorPrimary, headGlow);
// float alpha = (headGlow * 1.6 + trailIntensity) * intensity * fadeOut;
// if (alpha < 0.001) discard;
// gl_FragColor = vec4(col * (1.5 + headGlow * 8.0), alpha * 3.5);
// }
// `;

// // Improved Comet Trail Component
// // Replace your existing createRibbonGeometry and CometTrail with this code.

// // === Replace createRibbonGeometry with this (tube-like ribbon, 3D cross-section) ===
// function createRibbonGeometry(points, baseWidth = 0.5) {
//   const n = points.length;
//   const sides = 4; // hexagonal cross-section -> good perf vs roundness
//   const positions = new Float32Array(n * sides * 3);
//   const uvs = new Float32Array(n * sides * 2);
//   const indices = new (n * sides * 6 > 65535 ? Uint32Array : Uint16Array)((n - 1) * sides * 6);

//   for (let i = 0; i < n; i++) {
//     const p = points[i];
//     const prev = points[Math.max(0, i - 1)];
//     const next = points[Math.min(n - 1, i + 1)];
//     let tangent = new THREE.Vector3().subVectors(next, prev);
//     if (tangent.lengthSq() < 1e-8) tangent = new THREE.Vector3(0, 1, 0);
//     tangent.normalize();

//     const radial = p.clone().normalize();

//     // stable side vector
//     let side = new THREE.Vector3().crossVectors(tangent, radial);
//     if (side.lengthSq() < 1e-6) {
//       side = new THREE.Vector3().crossVectors(tangent, new THREE.Vector3(0, 1, 0));
//       if (side.lengthSq() < 1e-6) {
//         side = new THREE.Vector3().crossVectors(tangent, new THREE.Vector3(1, 0, 0));
//       }
//     }
//     side.normalize();

//     // second axis to build ring in plane perpendicular to tangent
//     const n2 = new THREE.Vector3().crossVectors(tangent, side).normalize();

//     const t = i / (n - 1);
//     const taper = Math.pow(1.0 - t, 1.35);
//     // radius of cross-section (smaller near tail) - multiply baseWidth so the "core" is visible
//     const radius = baseWidth * (0.35 + 0.85 * taper);

//     // small upward offset from globe surface so the ribbon doesn't z-fight
//     const radialOffset = radial.clone().multiplyScalar(0.22 + 0.18 * taper);

//     for (let k = 0; k < sides; k++) {
//       const ang = (k / sides) * Math.PI * 2;
//       const cos = Math.cos(ang);
//       const sin = Math.sin(ang);
//       const offset = side.clone().multiplyScalar(cos).add(n2.clone().multiplyScalar(sin)).multiplyScalar(radius);

//       const vert = p.clone().add(offset).add(radialOffset);
//       const vi = (i * sides + k) * 3;
//       positions[vi + 0] = vert.x;
//       positions[vi + 1] = vert.y;
//       positions[vi + 2] = vert.z;

//       // UV: u = along length; v = around cross-section (0..1)
//       const uvi = (i * sides + k) * 2;
//       uvs[uvi + 0] = t;
//       uvs[uvi + 1] = k / sides;
//     }
//   }

//   let ii = 0;
//   for (let i = 0; i < n - 1; i++) {
//     for (let k = 0; k < sides; k++) {
//       const a = i * sides + k;
//       const b = i * sides + ((k + 1) % sides);
//       const c = (i + 1) * sides + k;
//       const d = (i + 1) * sides + ((k + 1) % sides);

//       indices[ii++] = a; indices[ii++] = c; indices[ii++] = b;
//       indices[ii++] = c; indices[ii++] = d; indices[ii++] = b;
//     }
//   }

//   const geo = new THREE.BufferGeometry();
//   geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
//   geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
//   geo.setIndex(new THREE.BufferAttribute(indices, 1));
//   geo.computeBoundingSphere();
//   // normals for lighting/rim effects
//   geo.computeVertexNormals();

//   return geo;
// }

// // === Replace CometTrail with this upgraded version (smaller head, thicker 3D ribbon, stronger glow + rim) ===
// // --- REPLACE the existing CometTrail with this upgraded component ---
// function CometTrail({ event, settings, onComplete }) {
//   const headRef = useRef();
//   const impactRef = useRef();
//   const startTimeRef = useRef(performance.now());
//   const impacted = useRef(false);
//   const duration = settings.cometDuration || 3.5;

//   const points = useMemo(() =>
//     createGreatCirclePath(event.src_lat, event.src_lon, event.dst_lat, event.dst_lon, 100, 260, 0.18),
//     [event]
//   );

//   const ml = event.ml_score || 0;

//   // sizes tuned for anime/comet — core narrow, glow larger, both scale with ml & arcIntensity
//   const baseCoreWidth = Math.max(0.28, 0.28 * (settings.arcIntensity || 1.0) * (0.9 + ml * 0.6));
//   const baseGlowWidth = Math.max(0.9, 0.9 * (settings.arcIntensity || 1.0) * (1.0 + ml * 0.95));

//   const coreGeo = useMemo(() => createRibbonGeometry(points, baseCoreWidth), [points, baseCoreWidth]);
//   const glowGeo = useMemo(() => createRibbonGeometry(points, baseGlowWidth), [points, baseGlowWidth]);

//   const colors = threatColors[getThreatLevel(ml)];

//   // --- CORE FRAGMENT (reduced pulse amplitude to reduce flicker but retain motion) ---
//   const coreFragment = `
//     precision highp float;
//     varying vec2 vUv;
//     uniform float time;
//     uniform float progress;
//     uniform float fadeOut;
//     uniform vec3 colorPrimary;
//     uniform vec3 colorTrail;
//     uniform vec3 colorSecondary;
//     uniform float mlScore;
//     uniform float intensity;
//     uniform float trailLength;

//     float hash(float x){ return fract(sin(x*127.1)*43758.5453); }

//     void main(){
//       float vDistance = vUv.x;
//       float ringPos = vUv.y;

//       float trailStart = max(0.0, progress - trailLength);
//       float eps = 0.004;
//       if (vDistance < trailStart - eps || vDistance > progress + eps) discard;

//       const float EPSP = 0.0002;
//       if (progress <= EPSP) {
//         float headGlow = exp(-220.0 * pow(vDistance - progress, 2.0));
//         vec3 baseCol = mix(colorTrail, colorSecondary, vDistance * 0.85);
//         vec3 col = mix(baseCol, mix(colorTrail, colorPrimary, mlScore), mlScore * 0.55);
//         float rim = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
//         float alpha = headGlow * intensity * fadeOut * (1.6 + rim * 1.8);
//         if (alpha < 0.0007) discard;
//         gl_FragColor = vec4(col * (1.0 + headGlow * 3.2 + rim * 0.45), alpha);
//         return;
//       }

//       float denom = max(1e-5, progress - trailStart);
//       float local = clamp((vDistance - trailStart) / denom, 0.0, 1.0);

//       float headGlow = exp(-200.0 * pow(vDistance - progress, 2.0));

//       // gentler streaks to avoid popping
//       float streakPhase = fract(vDistance * 6.0 - time * 1.3);
//       float streak = smoothstep(0.0, 0.06, 0.06 - abs(streakPhase - 0.03));
//       streak *= local * 0.8;

//       float sparkSeed = hash(vDistance * 310.0 + floor(time * 6.0));
//       float spark = step(0.987, sparkSeed) * local * (0.35 + 0.65 * fract(sin(time*9.0 + vDistance*70.0)));

//       vec3 dangerous = mix(colorTrail, colorPrimary, mlScore);
//       vec3 baseCol = mix(colorTrail, colorSecondary, vDistance * 0.85);
//       vec3 col = mix(baseCol, dangerous, mlScore * 0.5);

//       float taper = pow(1.0 - local, 2.0);
//       float pulse = 0.45 + 0.45 * sin(time * 12.0 + vDistance * 40.0); // lower amplitude
//       float trailIntensity = (0.32 + 0.58 * pulse) * taper;

//       float rimEdge = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
//       rimEdge = rimEdge * rimEdge;

//       float alpha = (headGlow * 2.0 + trailIntensity + streak * 1.0 + spark * 1.2) * intensity * fadeOut;
//       alpha *= (1.0 + rimEdge * 1.5 + mlScore * 0.7);
//       if (alpha < 0.0007) discard;

//       vec3 final = col + (streak * colorPrimary * 0.9) + (spark * colorPrimary * 1.1) + rimEdge * colorPrimary * 0.28;
//       gl_FragColor = vec4(final * (1.0 + headGlow * 3.2), alpha * 2.5);
//     }
//   `;

//   // --- GLOW FRAGMENT (softer, less flicker) ---
//   const glowFragment = `
//     precision highp float;
//     varying vec2 vUv;
//     uniform float time;
//     uniform float progress;
//     uniform float fadeOut;
//     uniform vec3 colorGlow;
//     uniform float mlScore;
//     uniform float intensity;
//     uniform float trailLength;

//     void main(){
//       float vDistance = vUv.x;
//       float ringPos = vUv.y;

//       float trailStart = max(0.0, progress - trailLength);
//       float eps = 0.004;
//       if (vDistance < trailStart - eps || vDistance > progress + eps) discard;

//       const float EPSP = 0.002;
//       if (progress <= EPSP){
//         float headGlow = exp(-110.0 * pow(vDistance - progress, 2.0));
//         vec3 col = mix(colorGlow, vec3(1.0, 0.85, 0.6), mlScore * 0.55);
//         float rim = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
//         float alpha = headGlow * intensity * fadeOut * (1.4 + rim * 1.8);
//         if(alpha < 0.0005) discard;
//         gl_FragColor = vec4(col * (1.0 + (1.0 - vDistance) * 0.5 + rim * 0.45), alpha);
//         return;
//       }

//       float denom = max(1e-5, progress - trailStart);
//       float local = clamp((vDistance - trailStart) / denom, 0.0, 1.0);
//       float taper = pow(1.0 - local, 2.2);
//       float pulse = 0.55 + 0.45 * sin(time * 10.0 + vDistance * 40.0);
//       float trailIntensity = local * pulse * taper;

//       float rimEdge = smoothstep(0.02, 0.18, min(ringPos, 1.0 - ringPos));
//       rimEdge = rimEdge * rimEdge;

//       vec3 col = mix(colorGlow, vec3(1.0, 0.85, 0.6), mlScore * 0.55);
//       float alpha = trailIntensity * intensity * fadeOut * (1.0 + rimEdge * 1.4 + mlScore * 0.5);
//       if(alpha < 0.0005) discard;
//       gl_FragColor = vec4(col * (1.0 + (1.0 - vDistance) * 0.5 + rimEdge * 0.4), alpha * 1.6);
//     }
//   `;

//   const coreMat = useMemo(() => new THREE.ShaderMaterial({
//     uniforms: {
//       time: { value: 0 },
//       progress: { value: 0 },
//       fadeOut: { value: 1 },
//       colorPrimary: { value: new THREE.Color(colors.primary) },
//       colorTrail: { value: new THREE.Color(colors.trail) },
//       colorSecondary: { value: new THREE.Color(colors.secondary) },
//       mlScore: { value: ml },
//       intensity: { value: Math.max(1.1, (settings.arcIntensity || 1.0) * (1.0 + ml * 0.7)) },
//       trailLength: { value: 0.30 }
//     },
//     vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);} `,
//     fragmentShader: coreFragment,
//     transparent: true,
//     blending: THREE.AdditiveBlending,
//     depthWrite: false,
//     depthTest: true,
//     side: THREE.DoubleSide,
//     alphaTest: 0.0005,
//   }), [colors, settings.arcIntensity, ml]);

//   const glowMat = useMemo(() => new THREE.ShaderMaterial({
//     uniforms: {
//       time: { value: 0 },
//       progress: { value: 0 },
//       fadeOut: { value: 1 },
//       colorGlow: { value: new THREE.Color(colors.glow) },
//       mlScore: { value: ml },
//       intensity: { value: Math.max(1.0, (settings.arcIntensity || 1.0) * (0.6 + ml * 1.05)) },
//       trailLength: { value: 0.34 }
//     },
//     vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
//     fragmentShader: glowFragment,
//     transparent: true,
//     blending: THREE.AdditiveBlending,
//     depthWrite: false,
//     depthTest: true,
//     side: THREE.DoubleSide,
//     alphaTest: 0.0005,
//   }), [colors, settings.arcIntensity, ml]);

//   // --- SMALL FRESNEL HEAD SHADER (replaces meshBasicMaterial for the head) ---
//   const headMat = useMemo(() => new THREE.ShaderMaterial({
//     uniforms: {
//       time: { value: 0 },
//       color: { value: new THREE.Color(colors.glow) },
//       rimColor: { value: new THREE.Color('#ffffff') },
//       ml: { value: ml },
//       cameraPos: { value: new THREE.Vector3() },
//       intensity: { value: Math.max(0.9, 0.8 + ml * 1.4) }
//     },
//     vertexShader: `
//       varying vec3 vNormal;
//       varying vec3 vWorldPos;
//       void main(){
//         vNormal = normalize(normalMatrix * normal);
//         vec4 wpos = modelMatrix * vec4(position, 1.0);
//         vWorldPos = wpos.xyz;
//         gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
//       }
//     `,
//     fragmentShader: `
//       precision highp float;
//       varying vec3 vNormal;
//       varying vec3 vWorldPos;
//       uniform vec3 color;
//       uniform vec3 rimColor;
//       uniform float time;
//       uniform float ml;
//       uniform vec3 cameraPos;
//       uniform float intensity;

//       void main(){
//         vec3 viewDir = normalize(cameraPos - vWorldPos);
//         float fresnel = pow(1.0 - max(0.0, dot(vNormal, viewDir)), 2.0);
//         // animated corona (subtle)
//         float corona = 0.4 + 0.6 * sin(time * 6.0 + length(vWorldPos) * 0.12);
//         float rim = smoothstep(0.0, 1.0, fresnel * (0.6 + ml * 1.2) * corona);
//         vec3 base = color * (0.6 + 0.6 * rim * intensity);
//         vec3 rimCol = mix(base, rimColor, 0.9 * rim * ml);
//         float alpha = clamp(0.6 + rim * 0.9 * intensity, 0.0, 1.0);
//         gl_FragColor = vec4(rimCol, alpha);
//       }
//     `,
//     transparent: true,
//     blending: THREE.AdditiveBlending,
//     depthWrite: false
//   }), [colors.glow, ml]);

//   // --- PARTICLE SPARKS (light CPU-driven pool, small / cheap) ---
//   const maxParticles = 5;
//   const particlesRef = useRef();
//   const particlesGeom = useMemo(() => {
//     const g = new THREE.BufferGeometry();
//     const pos = new Float32Array(maxParticles * 3);
//     for (let i = 0; i < maxParticles; i++) { pos[i*3+0]=1e6; pos[i*3+1]=1e6; pos[i*3+2]=1e6; }
//     g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
//     return g;
//   }, []);

//   // per-particle state allocated once
//   const particleState = useRef(new Array(maxParticles).fill(null).map(() => ({ life: 0, vel: new THREE.Vector3(), pos: new THREE.Vector3() })));
//   const lastFrame = useRef(performance.now());

//   const samplePointExact = useCallback((t) => {
//     const n = points.length;
//     if (n === 0) return new THREE.Vector3();
//     const f = THREE.MathUtils.clamp(t, 0, 1) * (n - 1);
//     const i = Math.floor(f);
//     const frac = f - i;
//     if (i >= n - 1) return points[n - 1].clone();
//     return points[i].clone().lerp(points[i + 1], frac);
//   }, [points]);

//   useFrame((state) => {
//     const now = performance.now();
//     const dt = Math.min(0.06, (now - lastFrame.current) / 1000);
//     lastFrame.current = now;

//     const elapsed = (now - startTimeRef.current) / 1000;
//     const tRaw = Math.min(elapsed / duration, 1.0);

//     // easing preserved
//     let eased;
//     if (tRaw < 0.12) eased = Math.pow(tRaw / 0.12, 0.62) * 0.12;
//     else if (tRaw > 0.88) eased = 0.88 + Math.pow((tRaw - 0.88) / 0.12, 2.0) * 0.12;
//     else {
//       const mid = (tRaw - 0.12) / 0.76;
//       eased = 0.12 + 0.76 * (0.5 - 0.5 * Math.cos(Math.PI * mid));
//     }

//     coreMat.uniforms.time.value = state.clock.elapsedTime;
//     coreMat.uniforms.progress.value = eased;
//     glowMat.uniforms.time.value = state.clock.elapsedTime;
//     glowMat.uniforms.progress.value = eased;
//     headMat.uniforms.time.value = state.clock.elapsedTime;
//     headMat.uniforms.ml.value = ml;
//     headMat.uniforms.cameraPos.value.copy(state.camera.position);

//     // HEAD: precise placement and small outward offset
//     if (headRef.current) {
//       const snapThreshold = 0.007;
//       let p;
//       if (eased <= snapThreshold) p = points[0].clone();
//       else p = samplePointExact(THREE.MathUtils.clamp(eased, 0, 1));
//       const outward = p.clone().normalize().multiplyScalar(0.28 + 0.22 * ml);
//       headRef.current.position.copy(p.clone().add(outward));

//       const headDir = p.clone().normalize();
//       const camDir = state.camera.position.clone().normalize();
//       const visible = headDir.dot(camDir) > 0.01;
//       headRef.current.visible = visible;

//       // very small head: just slightly bigger than the ribbon radius
//       const headBase = 0.48;
//       const headScale = headBase * (1.0 + ml * 0.5) * Math.max(0.9, (settings.arcIntensity || 1.0) * 0.95);
//       headRef.current.scale.setScalar(headScale);
//     }

//     // PARTICLES: emit tied to ml (higher ml -> more lively)
//     if (particlesRef.current) {
//       const positions = particlesGeom.attributes.position.array;
//       const emitRate = Math.round(4 * ml * (settings.arcIntensity || 1.0)); // 0..6-ish
//       // position to spawn from (the head)
//       let spawnPos = points[0].clone();
//       if (eased > 0.03) spawnPos = samplePointExact(eased);

//       // emit a few particles this frame
//       for (let e = 0; e < emitRate; e++) {
//         // find free slot
//         for (let i = 0; i < maxParticles; i++) {
//           const s = particleState.current[i];
//           if (s.life <= 0) {
//             s.life = 0.35 + Math.random() * 0.6; // short life
//             // random velocity roughly tangent/outward
//             const dir = new THREE.Vector3(
//               (Math.random() - 0.5) * 0.8,
//               (Math.random() - 0.5) * 0.8,
//               (Math.random() - 0.5) * 0.8
//             ).normalize();
//             // bias away from globe center
//             const bias = spawnPos.clone().normalize().multiplyScalar(0.5 + ml * 2.2);
//             s.vel.copy(dir.multiplyScalar(12 * (0.5 + ml * 1.8))).add(bias);
//             s.pos.copy(spawnPos).add(spawnPos.clone().normalize().multiplyScalar(0.22 + ml * 0.2));
//             // set initial position into buffer and break
//             positions[i*3 + 0] = s.pos.x;
//             positions[i*3 + 1] = s.pos.y;
//             positions[i*3 + 2] = s.pos.z;
//             break;
//           }
//         }
//       }

//       // update existing particles
//       for (let i = 0; i < maxParticles; i++) {
//         const s = particleState.current[i];
//         if (s.life > 0) {
//           // simple Euler integration
//           s.pos.addScaledVector(s.vel, dt * 0.85);
//           // slight drag and gravity-ish pull away
//           s.vel.multiplyScalar(0.98);
//           s.life -= dt;
//           positions[i*3 + 0] = s.pos.x;
//           positions[i*3 + 1] = s.pos.y;
//           positions[i*3 + 2] = s.pos.z;
//         } else {
//           // hide offscreen
//           positions[i*3 + 0] = 1e6;
//           positions[i*3 + 1] = 1e6;
//           positions[i*3 + 2] = 1e6;
//         }
//       }

//       particlesGeom.attributes.position.needsUpdate = true;
//       // particles material intensity might animate with time — update below if required
//     }

//     // impact animation preserved
//     if (tRaw >= 1 && !impacted.current) {
//       impacted.current = true;
//       if (impactRef.current) {
//         impactRef.current.visible = true;
//         impactRef.current.scale.setScalar(0.2);
//         const imMat = impactRef.current.material;
//         if (imMat) imMat.opacity = 0.95;
//         gsap.to(impactRef.current.scale, { x: 4.2, y: 4.2, z: 4.2, duration: 0.7, ease: 'power2.out' });
//         if (imMat) gsap.to(imMat, { opacity: 0, duration: 0.9, ease: 'power2.out', onComplete: () => { if (impactRef.current) impactRef.current.visible = false; }});
//       }
//     }

//     // fadeout and finish
//     if (tRaw >= 1.0) {
//       coreMat.uniforms.fadeOut.value = Math.max(0, coreMat.uniforms.fadeOut.value - 0.025);
//       glowMat.uniforms.fadeOut.value = Math.max(0, glowMat.uniforms.fadeOut.value - 0.025);
//       if (coreMat.uniforms.fadeOut.value <= 0.0001 && glowMat.uniforms.fadeOut.value <= 0.0001) {
//         onComplete?.(event.id);
//       }
//     }
//   });

//   // Points material for sparks: lightweight and additive
//   const particleMat = useMemo(() => new THREE.PointsMaterial({
//     size: Math.max(0.3, 0.2 * (0.3 + ml * 0.2)),
//     sizeAttenuation: true,
//     color: new THREE.Color(colors.glow),
//     transparent: true,
//     opacity: 0.5,
//     blending: THREE.AdditiveBlending,
//     depthWrite: false
//   }), [colors.glow, ml]);

//   return (
//     <group>
//       <mesh geometry={glowGeo} renderOrder={9}>
//         <primitive object={glowMat} attach="material" />
//       </mesh>

//       <mesh geometry={coreGeo} renderOrder={11}>
//         <primitive object={coreMat} attach="material" />
//       </mesh>

//       {/* Fresnel + animated corona head */}
//       <mesh ref={headRef} renderOrder={20}>
//         <sphereGeometry args={[0.35, 24, 16]} />
//         <primitive object={headMat} attach="material" />
//       </mesh>

//       {/* particle sparks */}
//       <points ref={particlesRef} geometry={particlesGeom} renderOrder={22}>
//         <primitive object={particleMat} attach="material" />
//       </points>

//       <mesh ref={impactRef} position={latLonToVec3(event.dst_lat, event.dst_lon, 100)} visible={false} renderOrder={21}>
//         <ringGeometry args={[1.2, 2.2, 64]} />
//         <meshBasicMaterial color={colors.glow} transparent opacity={0.0} side={THREE.DoubleSide} depthTest={true} />
//       </mesh>
//     </group>
//   );
// }




// // Main Earth Globe
// function Globe({ settings }) {
//   const meshRef = useRef();
//   const loader = useMemo(() => new THREE.TextureLoader(), []);
//   const earthTexture = useMemo(() => loader.load('//unpkg.com/three-globe/example/img/earth-blue-marble.jpg'), [loader]);
//   const nightTexture = useMemo(() => loader.load('//unpkg.com/three-globe/example/img/earth-night.jpg'), [loader]);


//   useFrame(() => { if (meshRef.current && settings.autoRotate) meshRef.current.rotation.y += 0.0005 * settings.rotationSpeed; });


//   return (
//     <group>
//       <mesh ref={meshRef}>
//         <sphereGeometry args={[100, 64, 64]} />
//         <meshStandardMaterial map={earthTexture} metalness={0.1} roughness={0.7} />
//       </mesh>
//       <mesh>
//         <sphereGeometry args={[100.2, 64, 64]} />
//         <meshBasicMaterial map={nightTexture} transparent opacity={0.24} blending={THREE.AdditiveBlending} />
//       </mesh>
//     </group>
//   );
// }

// // Comet Manager - handles lifecycle properly
// function CometManager({ events, settings, isPaused }) {
//   const [activeComets, setActiveComets] = useState(new Map());
//   const processed = useRef(new Set());


//   useEffect(() => {
//     if (isPaused || events.length === 0) return;
//     const latest = events[0];
//     if (!latest || processed.current.has(latest.id)) return;
//     if (activeComets.size >= settings.maxActiveArcs) return;


//     processed.current.add(latest.id);
//     const comet = { id: latest.id, event: latest, startTime: Date.now() };
//     setActiveComets(prev => new Map(prev).set(latest.id, comet));
//     // prune processed set occasionally
//     if (processed.current.size > 2000) {
//       processed.current = new Set(events.slice(0, 500).map(e => e.id));
//     }
//   }, [events, settings.maxActiveArcs, isPaused, activeComets.size]);


//   const handleComplete = useCallback((id) => {
//     setActiveComets(prev => {
//       const next = new Map(prev);
//       next.delete(id);
//       return next;
//     });
//     processed.current.delete(id);
//   }, []);


//   // cleanup stuck comets
//   useEffect(() => {
//     const timer = setInterval(() => {
//       const now = Date.now();
//       setActiveComets(prev => {
//         const next = new Map();
//         prev.forEach((c, k) => { if (now - c.startTime < 15000) next.set(k, c); else processed.current.delete(k); });
//         return next;
//       });
//     }, 5000);
//     return () => clearInterval(timer);
//   }, []);


//   return (
//     <group>
//       {Array.from(activeComets.values()).map(({ id, event }) => (
//         <group key={id}>
//           {/* Source emitter sits at source */}
//           {settings.showEmitters && (
//             <SourceEmitter lat={event.src_lat} lon={event.src_lon} radius={100} color={threatColors[getThreatLevel(event.ml_score)].glow} pulseTrigger={event.id} />
//           )}


//           {/* Comet trail */}
//           <CometTrail key={`trail-${id}`} event={event} settings={settings} onComplete={handleComplete} />
//         </group>
//       ))}
//     </group>
//   );
// }

// // Main Scene
// function Scene({ events, settings, isPaused }) {
//   return (
//     <group>
//       <Globe settings={settings} />
//       <CometManager events={events} settings={settings} isPaused={isPaused} />
//       <ambientLight intensity={0.4} />
//       <directionalLight position={[10, 10, 5]} intensity={1.2} />
//       <pointLight position={[-10, -10, -5]} intensity={0.5} color="#4080ff" />
//     </group>
//   );
// }

// // Control Header Component
// function ControlHeader({
//   stats, isConnected, isPaused, onPlayPause, onClear,
//   onToggleSidebar, timelapseSpeed, onTimelapseChange, connectionStatus
// }) {
//   return (
//     <div className="absolute top-0 left-0 right-0 z-40 bg-gray-900/90 backdrop-blur-xl border-b border-gray-700/30">
//       <div className="flex items-center justify-between px-6 py-3">
//         <div className="flex items-center gap-3">
//           <div className="relative">
//             <div className="w-8 h-8 bg-gradient-to-br from-red-500 to-red-700 rounded-lg flex items-center justify-center">
//               <Shield className="w-4 h-4 text-white" />
//             </div>
//             {isConnected && (
//               <div className="absolute -top-1 -right-1 w-3 h-3 bg-green-400 rounded-full animate-pulse"></div>
//             )}
//           </div>
//           <div>
//             <h1 className="text-lg font-bold text-white">Cinematic DDoS Comet Tracker</h1>
//             <p className="text-xs text-gray-400">Real-time Attack Visualization</p>
//           </div>
//         </div>

//         <div className="flex items-center gap-6">
//           <div className="flex items-center gap-2">
//             <div className={`w-2 h-2 rounded-full ${isConnected ? 'bg-green-400 animate-pulse' : 'bg-red-400'
//               }`}></div>
//             <span className="text-sm text-gray-300 flex items-center gap-1">
//               {isConnected ? <Wifi size={14} /> : <WifiOff size={14} />}
//               {connectionStatus}
//             </span>
//           </div>
//           <div className="text-sm text-gray-300">
//             <Activity className="inline w-4 h-4 mr-1" />
//             <span className="font-mono text-green-400">{stats.totalEvents}</span>
//           </div>
//           <div className="text-sm text-gray-300">
//             <Target className="inline w-4 h-4 mr-1" />
//             <span className="font-mono text-red-400">{stats.activeComets}</span>
//           </div>
//           <div className="flex items-center gap-2">
//             <Clock className="w-4 h-4 text-gray-400" />
//             <input
//               type="range"
//               min="0.1"
//               max="3"
//               step="0.1"
//               value={timelapseSpeed}
//               onChange={(e) => onTimelapseChange(parseFloat(e.target.value))}
//               className="w-24"
//               title="Timelapse Speed"
//             />
//             <span className="text-xs text-gray-400 font-mono w-12">
//               {timelapseSpeed.toFixed(1)}x
//             </span>
//           </div>
//         </div>

//         <div className="flex items-center gap-2">
//           <button
//             onClick={onPlayPause}
//             className={`p-2 rounded-lg transition-all transform hover:scale-105 ${isPaused
//                 ? 'bg-green-600/20 hover:bg-green-600/30 text-green-400'
//                 : 'bg-red-600/20 hover:bg-red-600/30 text-red-400'
//               }`}
//           >
//             {isPaused ? <Play size={16} /> : <Pause size={16} />}
//           </button>

//           <button
//             onClick={onClear}
//             className="p-2 hover:bg-white/10 rounded-lg text-gray-300 hover:text-white transition-all"
//             title="Clear All"
//           >
//             <RotateCcw size={16} />
//           </button>

//           <button
//             onClick={onToggleSidebar}
//             className="p-2 hover:bg-white/10 rounded-lg text-gray-300 hover:text-white transition-all"
//             title="Settings"
//           >
//             <Settings size={16} />
//           </button>
//         </div>
//       </div>
//     </div>
//   );
// }

// // Enhanced Sidebar
// function EnhancedSidebar({ isOpen, onToggle, events, settings, onSettingsChange, stats }) {
//   return (
//     <div className={`fixed top-16 right-0 bottom-0 w-80 bg-gray-900/95 backdrop-blur-xl border-l border-gray-700/50 transition-transform duration-300 z-30 ${isOpen ? 'translate-x-0' : 'translate-x-full'
//       }`}>
//       <div className="flex items-center justify-between p-4 border-b border-gray-700/50">
//         <h3 className="text-lg font-semibold text-white">Comet Settings</h3>
//         <button
//           onClick={onToggle}
//           className="p-1 hover:bg-white/10 rounded text-gray-400 hover:text-white"
//         >
//           <ChevronRight size={16} className="transform rotate-180" />
//         </button>
//       </div>

//       <div className="overflow-y-auto h-full pb-20 p-4 space-y-6">
//         {/* Visual Settings */}
//         <div>
//           <h4 className="text-sm font-medium text-gray-300 mb-3">Visual Settings</h4>

//           <div className="space-y-4">
//             <div>
//               <label className="block text-xs text-gray-400 mb-2">Arc Intensity</label>
//               <input
//                 type="range"
//                 min="0.5"
//                 max="3.0"
//                 step="0.1"
//                 value={settings.arcIntensity}
//                 onChange={(e) => onSettingsChange('arcIntensity', parseFloat(e.target.value))}
//                 className="w-full"
//               />
//               <div className="text-xs text-gray-500">{settings.arcIntensity.toFixed(1)}x</div>
//             </div>

//             <div>
//               <label className="block text-xs text-gray-400 mb-2">Max Active Comets</label>
//               <input
//                 type="range"
//                 min="5"
//                 max="50"
//                 step="5"
//                 value={settings.maxActiveArcs}
//                 onChange={(e) => onSettingsChange('maxActiveArcs', parseInt(e.target.value))}
//                 className="w-full"
//               />
//               <div className="text-xs text-gray-500">{settings.maxActiveArcs} comets</div>
//             </div>

//             <div>
//               <label className="block text-xs text-gray-400 mb-2">Globe Rotation Speed</label>
//               <input
//                 type="range"
//                 min="0"
//                 max="2"
//                 step="0.1"
//                 value={settings.rotationSpeed}
//                 onChange={(e) => onSettingsChange('rotationSpeed', parseFloat(e.target.value))}
//                 className="w-full"
//               />
//               <div className="text-xs text-gray-500">{settings.rotationSpeed.toFixed(1)}x</div>
//             </div>

//             <div className="flex items-center justify-between">
//               <span className="text-xs text-gray-400">Auto Rotate Globe</span>
//               <label className="relative inline-flex items-center cursor-pointer">
//                 <input
//                   type="checkbox"
//                   checked={settings.autoRotate}
//                   onChange={(e) => onSettingsChange('autoRotate', e.target.checked)}
//                   className="sr-only peer"
//                 />
//                 <div className="relative w-9 h-5 bg-gray-600 rounded-full peer peer-checked:after:translate-x-full peer-checked:after:border-white after:content-[''] after:absolute after:top-[2px] after:left-[2px] after:bg-white after:border-gray-300 after:border after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:bg-blue-600"></div>
//               </label>
//             </div>
//           </div>
//         </div>

//         {/* Statistics */}
//         <div>
//           <h4 className="text-sm font-medium text-gray-300 mb-3">Live Statistics</h4>

//           <div className="space-y-3">
//             <div className="bg-gray-800/60 rounded-lg p-3">
//               <div className="text-xs text-gray-400">Total Attacks</div>
//               <div className="text-lg font-bold text-red-400">{stats.totalEvents}</div>
//             </div>

//             <div className="bg-gray-800/60 rounded-lg p-3">
//               <div className="text-xs text-gray-400">Active Comets</div>
//               <div className="text-lg font-bold text-blue-400">{stats.activeComets}</div>
//             </div>

//             <div className="bg-gray-800/60 rounded-lg p-3">
//               <div className="text-xs text-gray-400">Avg Threat</div>
//               <div className="text-lg font-bold text-orange-400">
//                 {((stats.avgThreat || 0) * 100).toFixed(0)}%
//               </div>
//             </div>
//           </div>
//         </div>

//         {/* Recent Events */}
//         <div>
//           <h4 className="text-sm font-medium text-gray-300 mb-3">Recent Attacks</h4>

//           <div className="space-y-2 max-h-60 overflow-y-auto">
//             {events.slice(0, 10).map((event, index) => {
//               const threatScore = event.ml_score || 0;
//               const getThreatColor = (score) => {
//                 if (score >= 0.8) return 'text-red-400';
//                 if (score >= 0.6) return 'text-orange-400';
//                 if (score >= 0.4) return 'text-yellow-400';
//                 return 'text-green-400';
//               };

//               return (
//                 <div key={event.id} className="bg-gray-800/40 rounded-lg p-2 border-l-2 border-red-500/50">
//                   <div className="flex items-center justify-between mb-1">
//                     <span className="text-xs text-gray-400">#{index + 1}</span>
//                     <span className="text-xs text-gray-500">
//                       {new Date(event.timestamp).toLocaleTimeString()}
//                     </span>
//                   </div>
//                   <div className="text-xs text-white mb-1 font-medium">
//                     {event.src_country} → {event.dst_country}
//                   </div>
//                   <div className="flex items-center justify-between">
//                     <span className="text-xs text-gray-400 capitalize">
//                       {(event.attack_type || 'unknown').replace(/_/g, ' ')}
//                     </span>
//                     <span className={`text-xs font-mono font-bold ${getThreatColor(threatScore)}`}>
//                       {(threatScore * 100).toFixed(0)}%
//                     </span>
//                   </div>
//                 </div>
//               );
//             })}

//             {events.length === 0 && (
//               <div className="text-center text-gray-500 text-sm py-4">
//                 No attacks detected yet...
//               </div>
//             )}
//           </div>
//         </div>
//       </div>
//     </div>
//   );
// }

// // Main Application Component
// export default function AdvancedCometDDoSMap() {
//   // State management
//   const [events, setEvents] = useState([]);
//   const [isConnected, setIsConnected] = useState(false);
//   const [isPaused, setIsPaused] = useState(false);
//   const [sidebarOpen, setSidebarOpen] = useState(false);
//   const [timelapseSpeed, setTimelapseSpeed] = useState(1.0);
//   const [connectionAttempts, setConnectionAttempts] = useState(0);

//   // Enhanced settings with better defaults
//   const [settings, setSettings] = useState({
//     arcIntensity: 0.7,
//     maxActiveArcs: 30,
//     rotationSpeed: 0.3,
//     autoRotate: false,
//     showEmitters: true,
//     performanceMode: false
//   });

//   const wsServiceRef = useRef(null);

//   // Initialize WebSocket connection
//   useEffect(() => {
//     console.log('Initializing Enhanced WebSocket...');

//     wsServiceRef.current = new EnhancedWebSocketService();
//     const enhancedWS = wsServiceRef.current;

//     let isMounted = true;

//     const initializeConnection = async () => {
//       try {
//         enhancedWS.onConnect(() => {
//           if (isMounted) {
//             console.log('✅ Connected successfully');
//             setIsConnected(true);
//             setConnectionAttempts(0);
//           }
//         });

//         enhancedWS.onDisconnect(() => {
//           if (isMounted) {
//             console.log('❌ Disconnected');
//             setIsConnected(false);
//           }
//         });

//         enhancedWS.onEvent((event) => {
//           if (isMounted && !isPaused) {
//             console.log('📨 New comet event:', event.id);
//             addEvent(event);
//           }
//         });

//         enhancedWS.onError((error) => {
//           if (isMounted) {
//             console.error('⚠️ Connection error:', error);
//             setIsConnected(false);
//             setConnectionAttempts(prev => prev + 1);
//           }
//         });

//         await enhancedWS.connect();

//       } catch (error) {
//         console.error('❌ Failed to initialize connection:', error);
//         if (isMounted) {
//           setConnectionAttempts(prev => prev + 1);
//         }
//       }
//     };

//     const initTimer = setTimeout(initializeConnection, 500);

//     return () => {
//       isMounted = false;
//       clearTimeout(initTimer);
//       if (wsServiceRef.current) {
//         wsServiceRef.current.disconnect();
//       }
//     };
//   }, [isPaused]);

//   // Add new event handler
//   const addEvent = useCallback((newEvent) => {
//     if (!newEvent || !newEvent.id) {
//       console.warn('Invalid event received:', newEvent);
//       return;
//     }

//     setEvents(prevEvents => {
//       // Prevent duplicates
//       if (prevEvents.some(e => e.id === newEvent.id)) {
//         return prevEvents;
//       }

//       const updated = [newEvent, ...prevEvents];
//       return updated.length > 100 ? updated.slice(0, 100) : updated; // Keep last 100 events
//     });
//   }, []);

//   // Settings handler
//   const handleSettingsChange = useCallback((key, value) => {
//     setSettings(prev => ({ ...prev, [key]: value }));
//   }, []);

//   // Control handlers
//   const handleClear = useCallback(() => {
//     console.log('Clearing all events and comets');
//     setEvents([]);
//   }, []);

//   // Calculate statistics
//   const stats = useMemo(() => {
//     const totalEvents = events.length;
//     const avgThreat = totalEvents > 0 ?
//       events.reduce((sum, e) => sum + (e.ml_score || 0), 0) / totalEvents : 0;

//     return {
//       totalEvents,
//       avgThreat,
//       activeComets: Math.min(totalEvents, settings.maxActiveArcs)
//     };
//   }, [events, settings.maxActiveArcs]);

//   // Connection status
//   const connectionStatus = useMemo(() => {
//     if (isConnected) return 'Live';
//     if (connectionAttempts > 0) return 'Reconnecting...';
//     return 'Initializing...';
//   }, [isConnected, connectionAttempts]);

//   return (
//     <div className="relative w-full h-screen bg-black overflow-hidden">
//       {/* Control Header */}
//       <ControlHeader
//         stats={stats}
//         isConnected={isConnected}
//         isPaused={isPaused}
//         onPlayPause={() => setIsPaused(!isPaused)}
//         onClear={handleClear}
//         onToggleSidebar={() => setSidebarOpen(!sidebarOpen)}
//         timelapseSpeed={timelapseSpeed}
//         onTimelapseChange={setTimelapseSpeed}
//         connectionStatus={connectionStatus}
//       />

//       {/* Main 3D Canvas */}
//       <div className="absolute inset-0 pt-16">
//         <Canvas
//           camera={{ position: [0, 0, 250], fov: 50 }}
//           gl={{
//             antialias: true,
//             alpha: true,
//             powerPreference: "high-performance"
//           }}
//           style={{
//             background: 'radial-gradient(ellipse at center, #0a0a23 0%, #000000 70%, #0a0a0a 100%)'
//           }}
//           dpr={Math.min(window.devicePixelRatio, 2)}
//         >
//           <React.Suspense fallback={null}>
//             <Scene
//               events={events}
//               settings={settings}
//               isPaused={isPaused}
//             />
//             <OrbitControls
//               enableDamping
//               dampingFactor={0.05}
//               rotateSpeed={0.5}
//               zoomSpeed={0.8}
//               minDistance={150}
//               maxDistance={600}
//               autoRotate={false} // Globe handles its own rotation
//               enablePan={true}
//             />
//             {process.env.NODE_ENV === 'development' && <Stats />}
//           </React.Suspense>
//         </Canvas>
//       </div>

//       {/* Enhanced Sidebar */}
//       <EnhancedSidebar
//         isOpen={sidebarOpen}
//         onToggle={() => setSidebarOpen(!sidebarOpen)}
//         events={events}
//         settings={settings}
//         onSettingsChange={handleSettingsChange}
//         stats={stats}
//       />

//       {/* Threat Level Legend */}
//       <div className="absolute bottom-6 left-6 z-40 bg-gray-900/90 backdrop-blur-xl rounded-xl p-4 border border-gray-700/50">
//         <div className="text-sm font-semibold mb-3 text-white flex items-center gap-2">
//           <Target size={16} className="text-red-400" />
//           Threat Levels
//         </div>
//         <div className="space-y-2">
//           {[
//             { level: 'Critical', color: 'bg-red-500', range: '80-100%' },
//             { level: 'High', color: 'bg-orange-500', range: '60-80%' },
//             { level: 'Medium', color: 'bg-yellow-500', range: '40-60%' },
//             { level: 'Low', color: 'bg-green-500', range: '20-40%' },
//             { level: 'Minimal', color: 'bg-blue-500', range: '0-20%' }
//           ].map(item => (
//             <div key={item.level} className="flex items-center gap-3">
//               <div className={`w-3 h-1 rounded-full ${item.color} shadow-lg`}></div>
//               <span className="text-xs text-gray-300 flex-1">{item.level}</span>
//               <span className="text-xs text-gray-500 font-mono">{item.range}</span>
//             </div>
//           ))}
//         </div>
//       </div>

//       {/* Status Info Panel */}
//       {/* System Status (moved to top-left, slimmer, non-blocking) */}
//       <div className="absolute top-16 left-6 z-40">
//         <div className="bg-gradient-to-br from-gray-900/80 to-black/60 backdrop-blur-xl rounded-2xl p-3 border border-gray-700/50 w-56 shadow-2xl">
//           <div className="flex items-center gap-2 mb-2">
//             <Info size={14} className="text-blue-300" />
//             <div>
//               <div className="text-sm font-semibold text-white">System Status</div>
//               <div className="text-xs text-gray-400">Realtime diagnostics</div>
//             </div>
//           </div>

//           <div className="space-y-2 text-xs">
//             <div className="flex justify-between items-center">
//               <span className="text-gray-400">Active Comets</span>
//               <span className="text-white font-mono">{stats.activeComets}</span>
//             </div>
//             <div className="flex justify-between items-center">
//               <span className="text-gray-400">Connection</span>
//               <span className={`font-mono ${isConnected ? 'text-green-400' : 'text-red-400'}`}>{connectionStatus}</span>
//             </div>
//             <div className="flex justify-between items-center">
//               <span className="text-gray-400">Globe</span>
//               <span className="text-white font-mono">{settings.autoRotate ? `${settings.rotationSpeed.toFixed(1)}x` : 'OFF'}</span>
//             </div>
//             <div className="flex justify-between items-center">
//               <span className="text-gray-400">Status</span>
//               <span className={`font-mono ${isPaused ? 'text-yellow-400' : 'text-green-400'}`}>{isPaused ? 'PAUSED' : 'ACTIVE'}</span>
//             </div>
//           </div>
//         </div>
//       </div>


//       {/* Connection Status Toast */}
//       {!isConnected && (
//         <div className="absolute top-20 left-1/2 transform -translate-x-1/2 z-50">
//           <div className="bg-yellow-600/20 backdrop-blur-xl border border-yellow-600/50 rounded-lg px-4 py-2 flex items-center gap-3">
//             <div className="w-2 h-2 bg-yellow-400 rounded-full animate-pulse"></div>
//             <span className="text-yellow-200 text-sm">{connectionStatus}</span>
//           </div>
//         </div>
//       )}

//       {/* Pause Overlay */}
//       {isPaused && (
//         <div className="absolute inset-0 bg-black/30 backdrop-blur-sm flex items-center justify-center z-50 pointer-events-none">
//           <div className="bg-gray-900/95 backdrop-blur-xl rounded-2xl p-8 text-center border border-gray-700/50 pointer-events-auto">
//             <div className="text-4xl mb-4">⏸️</div>
//             <div className="text-xl font-bold text-white mb-2">Comet Stream Paused</div>
//             <div className="text-gray-300 mb-4">Real-time monitoring suspended</div>
//             <button
//               onClick={() => setIsPaused(false)}
//               className="px-6 py-2 bg-green-600/20 hover:bg-green-600/30 text-green-400 border border-green-600/50 rounded-lg transition-all transform hover:scale-105 flex items-center gap-2 mx-auto"
//             >
//               <Play size={16} />
//               Resume
//             </button>
//           </div>
//         </div>
//       )}

//       {/* Loading Screen */}
//       {!isConnected && connectionAttempts === 0 && (
//         <div className="absolute inset-0 bg-black/80 backdrop-blur-sm flex items-center justify-center z-50">
//           <div className="text-center">
//             <div className="w-16 h-16 mx-auto mb-6">
//               <div className="w-16 h-16 border-4 border-blue-500/30 border-t-blue-500 rounded-full animate-spin"></div>
//             </div>
//             <div className="text-xl font-bold text-white mb-2">Initializing Comet System</div>
//             <div className="text-gray-400">Preparing real-time attack visualization...</div>
//           </div>
//         </div>
//       )}
//     </div>
//   );
// }

