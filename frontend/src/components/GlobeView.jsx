import React, { useEffect, useRef, useState } from 'react'
import Globe from 'react-globe.gl'
import * as d3 from 'd3'
import { scaleSequential } from 'd3-scale'
import { interpolateReds, interpolateYlOrRd } from 'd3-scale-chromatic'
import PropTypes from 'prop-types'
import ArcTooltip from './ArcTooltip'

const GlobeView = ({
  events,
  onEventSelect,
  selectedEvent,
  aggregationLevel,
  privacyMode,
  isPaused,
  viewMode
}) => {
  const globeRef = useRef()
  const [arcsData, setArcsData] = useState([])
  const [hoveredArc, setHoveredArc] = useState(null)
  const [tooltip, setTooltip] = useState({ visible: false, x: 0, y: 0, data: null })
  const [globeReady, setGlobeReady] = useState(false)
  
  // Color scales for threat visualization
  const threatColorScale = scaleSequential(interpolateYlOrRd).domain([0, 1])
  const volumeColorScale = scaleSequential(interpolateReds).domain([0, 10000])
  
  useEffect(() => {
    if (!globeReady || !events.length) return
    
    // Process events into arc data based on aggregation level
    const processedArcs = processEventsToArcs(events)
    setArcsData(processedArcs)
    
    // Auto-rotate globe when not paused
    if (globeRef.current && !isPaused) {
      const controls = globeRef.current.controls()
      if (controls) {
        controls.autoRotate = true
        controls.autoRotateSpeed = 0.5
      }
    }
  }, [events, aggregationLevel, privacyMode, globeReady, isPaused])
  
  const processEventsToArcs = (eventList) => {
    const arcMap = new Map()
    
    eventList.forEach(event => {
      // Skip events without proper coordinates
      if (!event.src_lat || !event.src_lon || !event.dst_lat || !event.dst_lon) {
        return
      }
      
      let arcKey
      
      // Generate arc key based on aggregation level
      switch (aggregationLevel) {
        case 'country':
          arcKey = `${event.src_country_code}-${event.dst_country_code}`
          break
        case 'asn':
          arcKey = `${event.src_asn}-${event.dst_asn}`
          break
        case 'ip':
        default:
          arcKey = `${event.src_ip}-${event.dst_ip}`
          break
      }
      
      if (arcMap.has(arcKey)) {
        // Aggregate existing arc
        const existingArc = arcMap.get(arcKey)
        existingArc.events.push(event)
        existingArc.totalVolume += event.volume_rps || 0
        existingArc.maxThreatScore = Math.max(existingArc.maxThreatScore, event.ml_score || 0)
        existingArc.avgThreatScore = existingArc.events.reduce((sum, e) => sum + (e.ml_score || 0), 0) / existingArc.events.length
      } else {
        // Create new arc
        const newArc = {
          id: arcKey,
          startLat: privacyMode ? addJitter(event.src_lat) : event.src_lat,
          startLng: privacyMode ? addJitter(event.src_lon) : event.src_lon,
          endLat: privacyMode ? addJitter(event.dst_lat) : event.dst_lat,
          endLng: privacyMode ? addJitter(event.dst_lon) : event.dst_lon,
          events: [event],
          totalVolume: event.volume_rps || 0,
          maxThreatScore: event.ml_score || 0,
          avgThreatScore: event.ml_score || 0,
          
          // Display properties
          srcCountry: event.src_country || 'Unknown',
          dstCountry: event.dst_country || 'Unknown',
          srcCountryCode: event.src_country_code || 'XX',
          dstCountryCode: event.dst_country_code || 'XX',
          attackType: event.attack_type || 'unknown',
          timestamp: event.timestamp,
          
          // Additional metadata
          srcAsn: event.src_asn || 'Unknown',
          dstAsn: event.dst_asn || 'Unknown',
          shap_features: event.shap_features || {},
          threat_intel: event.threat_intel || {}
        }
        
        arcMap.set(arcKey, newArc)
      }
    })
    
    return Array.from(arcMap.values()).map(arc => {
      // Calculate display properties
      const strokeWidth = Math.max(0.5, Math.min(8, Math.log10(arc.totalVolume + 1) * 2))
      const color = threatColorScale(arc.maxThreatScore)
      const opacity = Math.min(0.9, 0.3 + (arc.maxThreatScore * 0.6))
      
      return {
        ...arc,
        strokeWidth,
        color,
        opacity,
        // Animation properties
        dashLength: arc.maxThreatScore > 0.7 ? 0.9 : 0.6,
        dashGap: arc.maxThreatScore > 0.7 ? 0.1 : 0.4,
        dashAnimateTime: arc.maxThreatScore > 0.8 ? 1000 : 2000
      }
    })
  }
  
  const addJitter = (coord) => {
    // Add small random offset for privacy (±0.5 degrees ≈ ±55km)
    return coord + (Math.random() - 0.5) * 1.0
  }
  
  const handleArcClick = (arc, event) => {
    if (onEventSelect && arc.events.length > 0) {
      onEventSelect(arc.events[0]) // Select the first event for now
    }
  }
  
  const handleArcHover = (arc, prevArc) => {
    if (arc) {
      setHoveredArc(arc)
      // Show tooltip will be handled by mousemove event
    } else {
      setHoveredArc(null)
      setTooltip({ visible: false, x: 0, y: 0, data: null })
    }
  }
  
  const handleMouseMove = (event) => {
    if (hoveredArc) {
      setTooltip({
        visible: true,
        x: event.clientX + 10,
        y: event.clientY + 10,
        data: hoveredArc
      })
    }
  }
  
  const handleGlobeReady = () => {
    setGlobeReady(true)
    
    // Configure initial globe settings
    if (globeRef.current) {
      const globe = globeRef.current
      
      // Set initial camera position
      globe.pointOfView({ altitude: 2.5 })
      
      // Configure controls
      const controls = globe.controls()
      if (controls) {
        controls.enableDamping = true
        controls.dampingFactor = 0.1
        controls.rotateSpeed = 0.5
        controls.zoomSpeed = 0.8
        controls.minDistance = 200
        controls.maxDistance = 1000
        controls.autoRotate = !isPaused
        controls.autoRotateSpeed = 0.5
      }
    }
  }
  
  // Custom arc object for enhanced styling
  const customArcObject = (arc) => {
    const group = new THREE.Group()
    
    // Create main arc
    const points = []
    const startPos = globe.getCoords(arc.startLat, arc.startLng, 1)
    const endPos = globe.getCoords(arc.endLat, arc.endLng, 1)
    
    // Calculate arc height based on distance and threat score
    const distance = Math.sqrt(
      Math.pow(endPos.x - startPos.x, 2) +
      Math.pow(endPos.y - startPos.y, 2) +
      Math.pow(endPos.z - startPos.z, 2)
    )
    const maxHeight = distance * 0.5 * (1 + arc.maxThreatScore)
    
    // Generate arc curve points
    const numPoints = Math.max(20, Math.floor(distance * 10))
    for (let i = 0; i <= numPoints; i++) {
      const t = i / numPoints
      const height = Math.sin(t * Math.PI) * maxHeight
      
      const pos = {
        x: startPos.x + (endPos.x - startPos.x) * t,
        y: startPos.y + (endPos.y - startPos.y) * t,
        z: startPos.z + (endPos.z - startPos.z) * t
      }
      
      // Add height offset
      const normal = new THREE.Vector3(pos.x, pos.y, pos.z).normalize()
      pos.x += normal.x * height
      pos.y += normal.y * height
      pos.z += normal.z * height
      
      points.push(new THREE.Vector3(pos.x, pos.y, pos.z))
    }
    
    // Create curve and geometry
    const curve = new THREE.CatmullRomCurve3(points)
    const geometry = new THREE.TubeGeometry(curve, numPoints, arc.strokeWidth * 0.5, 8)
    
    // Create material with threat-based coloring
    const material = new THREE.MeshBasicMaterial({
      color: arc.color,
      transparent: true,
      opacity: arc.opacity
    })
    
    const mesh = new THREE.Mesh(geometry, material)
    group.add(mesh)
    
    // Add glow effect for high-threat arcs
    if (arc.maxThreatScore > 0.7) {
      const glowGeometry = new THREE.TubeGeometry(curve, numPoints, arc.strokeWidth * 1.5, 8)
      const glowMaterial = new THREE.MeshBasicMaterial({
        color: 0xff0000,
        transparent: true,
        opacity: 0.2
      })
      const glowMesh = new THREE.Mesh(glowGeometry, glowMaterial)
      group.add(glowMesh)
    }
    
    return group
  }
  
  return (
    <div 
      className="relative w-full h-full bg-gray-900"
      onMouseMove={handleMouseMove}
    >
      <Globe
        ref={globeRef}
        globeImageUrl="//unpkg.com/three-globe/example/img/earth-blue-marble.jpg"
        bumpImageUrl="//unpkg.com/three-globe/example/img/earth-topology.png"
        backgroundImageUrl="//unpkg.com/three-globe/example/img/night-sky.png"
        
        // Arc configuration
        arcsData={arcsData}
        arcColor="color"
        arcStroke="strokeWidth"
        arcDashLength="dashLength"
        arcDashGap="dashGap"
        arcDashAnimateTime="dashAnimateTime"
        arcAltitude={d => Math.max(0.1, d.maxThreatScore * 0.5)}
        
        // Interaction handlers
        onArcClick={handleArcClick}
        onArcHover={handleArcHover}
        
        // Globe settings
        animateIn={true}
        waitForGlobeReady={true}
        onGlobeReady={handleGlobeReady}
        
        // Visual enhancements
        atmosphereColor="rgba(255, 0, 0, 0.15)"
        atmosphereAltitude={0.25}
        
        // Performance settings
        rendererConfig={{
          antialias: true,
          alpha: true,
          powerPreference: "high-performance"
        }}
        
        width={window.innerWidth}
        height={window.innerHeight}
      />
      
      {/* Tooltip */}
      {tooltip.visible && tooltip.data && (
        <div 
          className="fixed z-50 pointer-events-none"
          style={{ left: tooltip.x, top: tooltip.y }}
        >
          <ArcTooltip arc={tooltip.data} />
        </div>
      )}
      
      {/* Legend */}
      <div className="absolute bottom-4 left-4 bg-gray-800 bg-opacity-90 rounded-lg p-4 backdrop-blur-sm">
        <div className="text-sm font-semibold mb-3 text-white">Threat Level</div>
        <div className="space-y-2">
          {[
            { level: 'Critical', color: '#8B0000', range: '80-100%' },
            { level: 'High', color: '#DC143C', range: '60-80%' },
            { level: 'Medium', color: '#FF6347', range: '40-60%' },
            { level: 'Low', color: '#FFA07A', range: '20-40%' },
            { level: 'Minimal', color: '#FFE4E1', range: '0-20%' }
          ].map(item => (
            <div key={item.level} className="flex items-center space-x-2">
              <div 
                className="w-4 h-2 rounded"
                style={{ backgroundColor: item.color }}
              ></div>
              <span className="text-xs text-gray-300">
                {item.level} ({item.range})
              </span>
            </div>
          ))}
        </div>
        
        <div className="mt-4 pt-3 border-t border-gray-600">
          <div className="text-xs text-gray-400">
            Arc thickness = Attack volume
          </div>
          <div className="text-xs text-gray-400">
            Animation speed = Threat level
          </div>
        </div>
      </div>
      
      {/* View Info */}
      <div className="absolute top-4 left-4 bg-gray-800 bg-opacity-90 rounded-lg p-3 backdrop-blur-sm">
        <div className="space-y-1 text-sm">
          <div className="text-white font-semibold">Globe Controls</div>
          <div className="text-gray-300 text-xs">🖱️ Drag to rotate</div>
          <div className="text-gray-300 text-xs">🖱️ Wheel to zoom</div>
          <div className="text-gray-300 text-xs">🖱️ Click arc for details</div>
          <div className="text-gray-300 text-xs">📍 Privacy jitter: {privacyMode ? 'ON' : 'OFF'}</div>
        </div>
      </div>
      
      {/* Loading indicator */}
      {!globeReady && (
        <div className="absolute inset-0 flex items-center justify-center bg-gray-900">
          <div className="text-center">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-red-500 mx-auto mb-4"></div>
            <div className="text-white text-lg">Loading Globe...</div>
            <div className="text-gray-400 text-sm">Initializing 3D visualization</div>
          </div>
        </div>
      )}
    </div>
  )
}

GlobeView.propTypes = {
  events: PropTypes.array.isRequired,
  onEventSelect: PropTypes.func,
  selectedEvent: PropTypes.object,
  aggregationLevel: PropTypes.oneOf(['ip', 'asn', 'country']).isRequired,
  privacyMode: PropTypes.bool.isRequired,
  isPaused: PropTypes.bool.isRequired,
  viewMode: PropTypes.oneOf(['realtime', 'replay']).isRequired
}

export default GlobeView