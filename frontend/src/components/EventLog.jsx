import React, { useState, useEffect } from 'react'
import PropTypes from 'prop-types'

const EventLog = ({ events, selectedEvent, onEventSelect }) => {
  const [sortBy, setSortBy] = useState('timestamp')
  const [sortOrder, setSortOrder] = useState('desc')
  const [filter, setFilter] = useState('')
  const [threatLevelFilter, setThreatLevelFilter] = useState('all')

  const getThreatLevel = (score) => {
    if (score >= 0.8) return { level: 'Critical', color: 'text-red-400', bgColor: 'bg-red-900' }
    if (score >= 0.6) return { level: 'High', color: 'text-orange-400', bgColor: 'bg-orange-900' }
    if (score >= 0.4) return { level: 'Medium', color: 'text-yellow-400', bgColor: 'bg-yellow-900' }
    if (score >= 0.2) return { level: 'Low', color: 'text-green-400', bgColor: 'bg-green-900' }
    return { level: 'Minimal', color: 'text-gray-400', bgColor: 'bg-gray-700' }
  }

  const formatNumber = (num) => {
    if (num >= 1000000) return (num / 1000000).toFixed(1) + 'M'
    if (num >= 1000) return (num / 1000).toFixed(1) + 'K'
    return num.toFixed(0)
  }

  const formatTimestamp = (timestamp) => {
    const date = new Date(timestamp)
    const now = new Date()
    const diffMs = now - date
    const diffMins = Math.floor(diffMs / 60000)
    const diffHours = Math.floor(diffMins / 60)
    
    if (diffMins < 1) return 'Just now'
    if (diffMins < 60) return `${diffMins}m ago`
    if (diffHours < 24) return `${diffHours}h ago`
    
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString([], { 
      hour: '2-digit', 
      minute: '2-digit' 
    })
  }

  // Filter and sort events
  const processedEvents = React.useMemo(() => {
    let filtered = events.filter(event => {
      // Text filter
      if (filter) {
        const searchTerm = filter.toLowerCase()
        const matchesText = (
          event.src_ip?.toLowerCase().includes(searchTerm) ||
          event.dst_ip?.toLowerCase().includes(searchTerm) ||
          event.src_country?.toLowerCase().includes(searchTerm) ||
          event.dst_country?.toLowerCase().includes(searchTerm) ||
          event.attack_type?.toLowerCase().includes(searchTerm)
        )
        if (!matchesText) return false
      }
      
      // Threat level filter
      if (threatLevelFilter !== 'all') {
        const threatLevel = getThreatLevel(event.ml_score || 0).level.toLowerCase()
        if (threatLevel !== threatLevelFilter) return false
      }
      
      return true
    })

    // Sort events
    filtered.sort((a, b) => {
      let aVal, bVal
      
      switch (sortBy) {
        case 'timestamp':
          aVal = new Date(a.timestamp)
          bVal = new Date(b.timestamp)
          break
        case 'threat_score':
          aVal = a.ml_score || 0
          bVal = b.ml_score || 0
          break
        case 'volume':
          aVal = a.volume_rps || 0
          bVal = b.volume_rps || 0
          break
        case 'country':
          aVal = a.src_country || 'Unknown'
          bVal = b.src_country || 'Unknown'
          break
        default:
          aVal = a[sortBy] || ''
          bVal = b[sortBy] || ''
      }
      
      if (aVal < bVal) return sortOrder === 'asc' ? -1 : 1
      if (aVal > bVal) return sortOrder === 'asc' ? 1 : -1
      return 0
    })
    
    return filtered
  }, [events, filter, threatLevelFilter, sortBy, sortOrder])

  const handleSort = (field) => {
    if (sortBy === field) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc')
    } else {
      setSortBy(field)
      setSortOrder('desc')
    }
  }

  const SortButton = ({ field, label }) => (
    <button
      onClick={() => handleSort(field)}
      className={`text-xs font-medium transition-colors ${
        sortBy === field 
          ? 'text-blue-400' 
          : 'text-gray-400 hover:text-gray-300'
      }`}
    >
      {label} {sortBy === field && (sortOrder === 'asc' ? '↑' : '↓')}
    </button>
  )

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="p-4 border-b border-gray-700">
        <h3 className="text-lg font-bold text-white mb-4">Event Log</h3>
        
        {/* Search and Filters */}
        <div className="space-y-3">
          {/* Search Input */}
          <input
            type="text"
            placeholder="Search events..."
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white placeholder-gray-400 text-sm"
          />
          
          {/* Threat Level Filter */}
          <select
            value={threatLevelFilter}
            onChange={(e) => setThreatLevelFilter(e.target.value)}
            className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white text-sm"
          >
            <option value="all">All Threat Levels</option>
            <option value="critical">Critical (80-100%)</option>
            <option value="high">High (60-80%)</option>
            <option value="medium">Medium (40-60%)</option>
            <option value="low">Low (20-40%)</option>
            <option value="minimal">Minimal (0-20%)</option>
          </select>
        </div>
        
        {/* Sort Controls */}
        <div className="flex flex-wrap gap-4 mt-3 pt-3 border-t border-gray-700">
          <SortButton field="timestamp" label="Time" />
          <SortButton field="threat_score" label="Threat" />
          <SortButton field="volume" label="Volume" />
          <SortButton field="country" label="Country" />
        </div>
        
        {/* Event Count */}
        <div className="mt-3 text-xs text-gray-400">
          Showing {processedEvents.length} of {events.length} events
        </div>
      </div>

      {/* Event List */}
      <div className="flex-1 overflow-y-auto">
        {processedEvents.length === 0 ? (
          <div className="p-8 text-center">
            <div className="text-gray-400 text-lg mb-2">No events found</div>
            <div className="text-gray-500 text-sm">
              {events.length === 0 
                ? 'Waiting for attack data...' 
                : 'Try adjusting your filters'
              }
            </div>
          </div>
        ) : (
          <div className="space-y-2 p-4">
            {processedEvents.map((event) => {
              const threat = getThreatLevel(event.ml_score || 0)
              const isSelected = selectedEvent && selectedEvent.id === event.id
              
              return (
                <div
                  key={event.id}
                  onClick={() => onEventSelect && onEventSelect(event)}
                  className={`p-3 rounded-lg border cursor-pointer transition-all hover:shadow-lg ${
                    isSelected
                      ? 'border-blue-500 bg-blue-900 bg-opacity-30'
                      : 'border-gray-600 bg-gray-750 hover:bg-gray-700'
                  }`}
                >
                  {/* Header Row */}
                  <div className="flex items-center justify-between mb-2">
                    <div className="flex items-center space-x-2">
                      <div className={`w-2 h-2 rounded-full ${
                        threat.level === 'Critical' ? 'bg-red-500' :
                        threat.level === 'High' ? 'bg-orange-500' :
                        threat.level === 'Medium' ? 'bg-yellow-500' :
                        threat.level === 'Low' ? 'bg-green-500' : 'bg-gray-500'
                      } animate-pulse`}></div>
                      <span className={`text-xs font-medium ${threat.color}`}>
                        {threat.level}
                      </span>
                      <span className={`text-xs px-2 py-1 rounded ${threat.bgColor} ${threat.color}`}>
                        {((event.ml_score || 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <span className="text-xs text-gray-400">
                      {formatTimestamp(event.timestamp)}
                    </span>
                  </div>

                  {/* Attack Info */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium text-white">
                        {event.src_country || 'Unknown'} → {event.dst_country || 'Unknown'}
                      </span>
                      <span className="text-xs text-gray-400 capitalize">
                        {event.attack_type?.replace(/_/g, ' ') || 'Unknown'}
                      </span>
                    </div>
                    
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-gray-400">
                        {event.src_ip} → {event.dst_ip}
                      </span>
                      <span className="text-red-400 font-medium">
                        {formatNumber(event.volume_rps || 0)} RPS
                      </span>
                    </div>
                  </div>

                  {/* Additional Details (when selected) */}
                  {isSelected && (
                    <div className="mt-3 pt-3 border-t border-gray-600 space-y-2">
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <span className="text-gray-400">Duration:</span>
                          <span className="text-white ml-1">
                            {event.duration ? `${Math.round(event.duration)}s` : 'N/A'}
                          </span>
                        </div>
                        <div>
                          <span className="text-gray-400">Volume:</span>
                          <span className="text-white ml-1">
                            {formatNumber(event.volume_bps || 0)} BPS
                          </span>
                        </div>
                        <div>
                          <span className="text-gray-400">Packet Size:</span>
                          <span className="text-white ml-1">
                            {event.packet_size_avg ? `${Math.round(event.packet_size_avg)}B` : 'N/A'}
                          </span>
                        </div>
                        <div>
                          <span className="text-gray-400">Protocol:</span>
                          <span className="text-white ml-1 uppercase">
                            {event.protocol || 'Unknown'}
                          </span>
                        </div>
                      </div>

                      {/* Ports */}
                      {(event.src_port || event.dst_port) && (
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-gray-400">Ports:</span>
                          <span className="text-white">
                            {event.src_port || '?'}:{event.dst_port || '?'}
                          </span>
                        </div>
                      )}

                      {/* SHAP Features */}
                      {event.shap_features && Object.keys(event.shap_features).length > 0 && (
                        <div className="space-y-1">
                          <div className="text-xs text-gray-400">Key Indicators:</div>
                          <div className="space-y-1">
                            {Object.entries(event.shap_features)
                              .slice(0, 3)
                              .map(([feature, importance]) => (
                                <div key={feature} className="flex justify-between items-center text-xs">
                                  <span className="text-gray-300 capitalize">
                                    {feature.replace(/_/g, ' ')}
                                  </span>
                                  <span className={`font-medium ${
                                    importance > 0 ? 'text-red-400' : 'text-green-400'
                                  }`}>
                                    {importance > 0 ? '+' : ''}{importance.toFixed(3)}
                                  </span>
                                </div>
                              ))}
                          </div>
                        </div>
                      )}

                      {/* Threat Intel */}
                      {event.threat_intel && Object.keys(event.threat_intel).length > 0 && (
                        <div className="space-y-1">
                          <div className="text-xs text-gray-400">Threat Intelligence:</div>
                          <div className="space-y-1">
                            {event.threat_intel.source && (
                              <div className="flex justify-between items-center text-xs">
                                <span className="text-gray-300">Source</span>
                                <span className="text-blue-400 capitalize">
                                  {event.threat_intel.source}
                                </span>
                              </div>
                            )}
                            {event.threat_intel.botnet_name && 
                             event.threat_intel.botnet_name !== 'Unknown' && (
                              <div className="flex justify-between items-center text-xs">
                                <span className="text-gray-300">Botnet</span>
                                <span className="text-red-400">
                                  {event.threat_intel.botnet_name}
                                </span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Geographic Distance */}
                      {event.geo_distance && event.geo_distance > 0 && (
                        <div className="flex justify-between items-center text-xs">
                          <span className="text-gray-400">Distance:</span>
                          <span className="text-white">
                            {formatNumber(event.geo_distance)} km
                          </span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Footer Stats */}
      <div className="p-4 border-t border-gray-700">
        <div className="grid grid-cols-2 gap-4 text-xs">
          <div className="space-y-1">
            <div className="text-gray-400">Threat Distribution</div>
            <div className="space-y-1">
              {['critical', 'high', 'medium', 'low'].map(level => {
                const count = processedEvents.filter(e => 
                  getThreatLevel(e.ml_score || 0).level.toLowerCase() === level
                ).length
                const percentage = processedEvents.length > 0 
                  ? ((count / processedEvents.length) * 100).toFixed(0)
                  : 0
                
                return (
                  <div key={level} className="flex justify-between">
                    <span className="text-gray-300 capitalize">{level}:</span>
                    <span className={`font-medium ${
                      level === 'critical' ? 'text-red-400' :
                      level === 'high' ? 'text-orange-400' :
                      level === 'medium' ? 'text-yellow-400' : 'text-green-400'
                    }`}>
                      {count} ({percentage}%)
                    </span>
                  </div>
                )
              })}
            </div>
          </div>
          
          <div className="space-y-1">
            <div className="text-gray-400">Activity Summary</div>
            <div className="space-y-1">
              <div className="flex justify-between">
                <span className="text-gray-300">Total Volume:</span>
                <span className="text-red-400 font-medium">
                  {formatNumber(processedEvents.reduce((sum, e) => sum + (e.volume_rps || 0), 0))} RPS
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-300">Avg Threat:</span>
                <span className="text-orange-400 font-medium">
                  {processedEvents.length > 0 
                    ? ((processedEvents.reduce((sum, e) => sum + (e.ml_score || 0), 0) / processedEvents.length) * 100).toFixed(1)
                    : 0
                  }%
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

EventLog.propTypes = {
  events: PropTypes.array.isRequired,
  selectedEvent: PropTypes.object,
  onEventSelect: PropTypes.func
}

export default EventLog