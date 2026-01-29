import React, { useState, useEffect } from 'react'
import PropTypes from 'prop-types'

const ControlPanel = ({
  isPaused,
  onPlayPause,
  onClear,
  filters,
  onFilterChange,
  viewMode,
  onViewModeChange,
  aggregationLevel,
  onAggregationChange,
  privacyMode,
  onPrivacyToggle,
  events,
  onTimelineSeek,
  systemStats
}) => {
  const [expandedSection, setExpandedSection] = useState('controls')
  const [timelineValue, setTimelineValue] = useState(100)
  const [showAdvancedFilters, setShowAdvancedFilters] = useState(false)

  // Available filter options
  const attackTypes = [
    'volumetric', 'protocol', 'application', 'reflection', 'amplification',
    'botnet', 'syn_flood', 'udp_flood', 'http_flood', 'dns_amplification'
  ]

  const countries = [
    { code: 'US', name: 'United States' },
    { code: 'CN', name: 'China' },
    { code: 'RU', name: 'Russia' },
    { code: 'DE', name: 'Germany' },
    { code: 'GB', name: 'United Kingdom' },
    { code: 'JP', name: 'Japan' },
    { code: 'FR', name: 'France' },
    { code: 'IN', name: 'India' },
    { code: 'BR', name: 'Brazil' },
    { code: 'CA', name: 'Canada' }
  ]

  const timeRanges = [
    { value: 1, label: '1 Hour' },
    { value: 6, label: '6 Hours' },
    { value: 12, label: '12 Hours' },
    { value: 24, label: '24 Hours' },
    { value: 72, label: '3 Days' },
    { value: 168, label: '1 Week' }
  ]

  // Calculate timeline bounds from events
  const timelineBounds = React.useMemo(() => {
    if (!events.length) return { min: Date.now() - 3600000, max: Date.now() }
    
    const timestamps = events.map(e => new Date(e.timestamp).getTime())
    return {
      min: Math.min(...timestamps),
      max: Math.max(...timestamps)
    }
  }, [events])

  const handleTimelineChange = (e) => {
    const value = parseInt(e.target.value)
    setTimelineValue(value)
    
    // Convert to timestamp
    const range = timelineBounds.max - timelineBounds.min
    const timestamp = new Date(timelineBounds.min + (range * value / 100))
    onTimelineSeek(timestamp)
  }

  const handleSectionToggle = (section) => {
    setExpandedSection(expandedSection === section ? null : section)
  }

  const SectionHeader = ({ id, title, isExpanded, children }) => (
    <div className="mb-4">
      <button
        onClick={() => handleSectionToggle(id)}
        className="flex items-center justify-between w-full p-3 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
      >
        <span className="font-medium text-white">{title}</span>
        <span className={`transform transition-transform ${isExpanded ? 'rotate-180' : ''}`}>
          ▼
        </span>
      </button>
      {isExpanded && (
        <div className="mt-3 p-4 bg-gray-750 rounded-lg border border-gray-600">
          {children}
        </div>
      )}
    </div>
  )

  return (
    <div className="p-4 space-y-4 h-full overflow-y-auto">
      {/* Title */}
      <div className="mb-6">
        <h2 className="text-xl font-bold text-white mb-2">Control Panel</h2>
        <div className="text-sm text-gray-400">
          Configure visualization and filtering options
        </div>
      </div>

      {/* Playback Controls */}
      <SectionHeader 
        id="controls" 
        title="Playback Controls" 
        isExpanded={expandedSection === 'controls'}
      >
        <div className="space-y-4">
          {/* Play/Pause */}
          <div className="flex items-center space-x-3">
            <button
              onClick={onPlayPause}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg font-medium transition-colors ${
                isPaused 
                  ? 'bg-green-600 hover:bg-green-700 text-white' 
                  : 'bg-red-600 hover:bg-red-700 text-white'
              }`}
            >
              <span>{isPaused ? '▶️' : '⏸️'}</span>
              <span>{isPaused ? 'Play' : 'Pause'}</span>
            </button>
            
            <button
              onClick={onClear}
              className="px-4 py-2 bg-gray-600 hover:bg-gray-700 text-white rounded-lg transition-colors"
            >
              Clear All
            </button>
          </div>

          {/* View Mode Toggle */}
          <div className="space-y-2">
            <label className="block text-sm font-medium text-gray-300">View Mode</label>
            <div className="flex space-x-2">
              {['realtime', 'replay'].map(mode => (
                <button
                  key={mode}
                  onClick={() => onViewModeChange(mode)}
                  className={`px-3 py-2 rounded-lg text-sm font-medium transition-colors capitalize ${
                    viewMode === mode
                      ? 'bg-blue-600 text-white'
                      : 'bg-gray-600 hover:bg-gray-700 text-gray-300'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          {/* Timeline Scrubber (only show in replay mode) */}
          {viewMode === 'replay' && events.length > 0 && (
            <div className="space-y-2">
              <label className="block text-sm font-medium text-gray-300">Timeline</label>
              <div className="space-y-2">
                <input
                  type="range"
                  min="0"
                  max="100"
                  value={timelineValue}
                  onChange={handleTimelineChange}
                  className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
                />
                <div className="flex justify-between text-xs text-gray-400">
                  <span>{new Date(timelineBounds.min).toLocaleTimeString()}</span>
                  <span>{new Date(timelineBounds.max).toLocaleTimeString()}</span>
                </div>
              </div>
            </div>
          )}
        </div>
      </SectionHeader>

      {/* Display Settings */}
      <SectionHeader 
        id="display" 
        title="Display Settings" 
        isExpanded={expandedSection === 'display'}
      >
        <div className="space-y-4">
          {/* Aggregation Level */}
          <div className="space-y-2">
            <label className="block text-sm font-medium text-gray-300">Aggregation Level</label>
            <div className="space-y-2">
              {[
                { value: 'ip', label: 'IP Address', desc: 'Individual IP connections' },
                { value: 'asn', label: 'ASN', desc: 'Autonomous System grouping' },
                { value: 'country', label: 'Country', desc: 'Country-level aggregation' }
              ].map(option => (
                <label key={option.value} className="flex items-start space-x-3 cursor-pointer">
                  <input
                    type="radio"
                    name="aggregation"
                    value={option.value}
                    checked={aggregationLevel === option.value}
                    onChange={(e) => onAggregationChange(e.target.value)}
                    className="mt-1"
                  />
                  <div>
                    <div className="text-sm text-white">{option.label}</div>
                    <div className="text-xs text-gray-400">{option.desc}</div>
                  </div>
                </label>
              ))}
            </div>
          </div>

          {/* Privacy Mode */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-sm font-medium text-gray-300">Privacy Protection</label>
              <button
                onClick={onPrivacyToggle}
                className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                  privacyMode ? 'bg-green-600' : 'bg-gray-600'
                }`}
              >
                <span
                  className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                    privacyMode ? 'translate-x-6' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>
            <div className="text-xs text-gray-400">
              {privacyMode 
                ? 'Coordinates are jittered for privacy' 
                : 'Showing exact coordinates'
              }
            </div>
          </div>
        </div>
      </SectionHeader>

      {/* Threat Filters */}
      <SectionHeader 
        id="filters" 
        title="Threat Filters" 
        isExpanded={expandedSection === 'filters'}
      >
        <div className="space-y-4">
          {/* Threat Score Range */}
          <div className="space-y-2">
            <label className="block text-sm font-medium text-gray-300">
              Threat Score Range ({(filters.minThreatScore * 100).toFixed(0)}% - {(filters.maxThreatScore * 100).toFixed(0)}%)
            </label>
            <div className="space-y-2">
              <div>
                <label className="text-xs text-gray-400">Minimum</label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.1"
                  value={filters.minThreatScore}
                  onChange={(e) => onFilterChange({ minThreatScore: parseFloat(e.target.value) })}
                  className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
                />
              </div>
              <div>
                <label className="text-xs text-gray-400">Maximum</label>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.1"
                  value={filters.maxThreatScore}
                  onChange={(e) => onFilterChange({ maxThreatScore: parseFloat(e.target.value) })}
                  className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer"
                />
              </div>
            </div>
          </div>

          {/* Time Range */}
          <div className="space-y-2">
            <label className="block text-sm font-medium text-gray-300">Time Range</label>
            <select
              value={filters.timeRange}
              onChange={(e) => onFilterChange({ timeRange: parseInt(e.target.value) })}
              className="w-full p-2 bg-gray-700 border border-gray-600 rounded-lg text-white"
            >
              {timeRanges.map(range => (
                <option key={range.value} value={range.value}>
                  {range.label}
                </option>
              ))}
            </select>
          </div>

          {/* Advanced Filters Toggle */}
          <button
            onClick={() => setShowAdvancedFilters(!showAdvancedFilters)}
            className="text-sm text-blue-400 hover:text-blue-300 transition-colors"
          >
            {showAdvancedFilters ? 'Hide' : 'Show'} Advanced Filters
          </button>

          {showAdvancedFilters && (
            <div className="space-y-4 pt-4 border-t border-gray-600">
              {/* Attack Types */}
              <div className="space-y-2">
                <label className="block text-sm font-medium text-gray-300">Attack Types</label>
                <div className="grid grid-cols-2 gap-2 max-h-32 overflow-y-auto">
                  {attackTypes.map(type => (
                    <label key={type} className="flex items-center space-x-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={filters.attackTypes.includes(type)}
                        onChange={(e) => {
                          const newTypes = e.target.checked
                            ? [...filters.attackTypes, type]
                            : filters.attackTypes.filter(t => t !== type)
                          onFilterChange({ attackTypes: newTypes })
                        }}
                        className="rounded"
                      />
                      <span className="text-sm text-gray-300 capitalize">
                        {type.replace(/_/g, ' ')}
                      </span>
                    </label>
                  ))}
                </div>
              </div>

              {/* Countries */}
              <div className="space-y-2">
                <label className="block text-sm font-medium text-gray-300">Countries</label>
                <div className="space-y-1 max-h-32 overflow-y-auto">
                  {countries.map(country => (
                    <label key={country.code} className="flex items-center space-x-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={filters.countries.includes(country.code)}
                        onChange={(e) => {
                          const newCountries = e.target.checked
                            ? [...filters.countries, country.code]
                            : filters.countries.filter(c => c !== country.code)
                          onFilterChange({ countries: newCountries })
                        }}
                        className="rounded"
                      />
                      <span className="text-sm text-gray-300">
                        {country.name} ({country.code})
                      </span>
                    </label>
                  ))}
                </div>
              </div>

              {/* Clear Filters */}
              <button
                onClick={() => onFilterChange({
                  attackTypes: [],
                  countries: [],
                  minThreatScore: 0.0,
                  maxThreatScore: 1.0,
                  timeRange: 24
                })}
                className="w-full px-3 py-2 bg-gray-600 hover:bg-gray-700 text-white rounded-lg text-sm transition-colors"
              >
                Clear All Filters
              </button>
            </div>
          )}
        </div>
      </SectionHeader>

      {/* System Statistics */}
      <SectionHeader 
        id="stats" 
        title="System Statistics" 
        isExpanded={expandedSection === 'stats'}
      >
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div className="bg-gray-700 p-3 rounded-lg">
              <div className="text-xs text-gray-400">Events (Total)</div>
              <div className="text-lg font-bold text-white">
                {systemStats.events_total?.toLocaleString() || '0'}
              </div>
            </div>
            
            <div className="bg-gray-700 p-3 rounded-lg">
              <div className="text-xs text-gray-400">Last Hour</div>
              <div className="text-lg font-bold text-yellow-400">
                {systemStats.events_last_hour?.toLocaleString() || '0'}
              </div>
            </div>
            
            <div className="bg-gray-700 p-3 rounded-lg">
              <div className="text-xs text-gray-400">Avg Threat</div>
              <div className="text-lg font-bold text-red-400">
                {systemStats.avg_ml_score 
                  ? `${(systemStats.avg_ml_score * 100).toFixed(1)}%` 
                  : '0%'
                }
              </div>
            </div>
            
            <div className="bg-gray-700 p-3 rounded-lg">
              <div className="text-xs text-gray-400">Active WS</div>
              <div className="text-lg font-bold text-green-400">
                {systemStats.active_websockets || '0'}
              </div>
            </div>
          </div>

          {/* Top Attack Types */}
          {systemStats.top_attack_types && systemStats.top_attack_types.length > 0 && (
            <div className="space-y-2">
              <div className="text-sm font-medium text-gray-300">Top Attack Types</div>
              <div className="space-y-1">
                {systemStats.top_attack_types.slice(0, 5).map((item, index) => (
                  <div key={index} className="flex justify-between items-center text-sm">
                    <span className="text-gray-300 capitalize">
                      {item.type?.replace(/_/g, ' ') || 'Unknown'}
                    </span>
                    <span className="text-blue-400 font-medium">{item.count}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Top Countries */}
          {systemStats.top_countries && systemStats.top_countries.length > 0 && (
            <div className="space-y-2">
              <div className="text-sm font-medium text-gray-300">Top Source Countries</div>
              <div className="space-y-1">
                {systemStats.top_countries.slice(0, 5).map((item, index) => (
                  <div key={index} className="flex justify-between items-center text-sm">
                    <span className="text-gray-300">{item.country || 'Unknown'}</span>
                    <span className="text-orange-400 font-medium">{item.count}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </SectionHeader>

      {/* Event Summary */}
      <div className="mt-6 p-4 bg-gray-750 rounded-lg border border-gray-600">
        <div className="text-sm font-medium text-white mb-2">Current View</div>
        <div className="space-y-1 text-sm text-gray-300">
          <div>Events displayed: <span className="text-blue-400 font-medium">{events.length}</span></div>
          <div>Mode: <span className="text-green-400 font-medium capitalize">{viewMode}</span></div>
          <div>Aggregation: <span className="text-blue-400 font-medium capitalize">{aggregationLevel}</span></div>
          <div>Privacy: <span className={`font-medium ${privacyMode ? 'text-green-400' : 'text-yellow-400'}`}>
            {privacyMode ? 'Protected' : 'Exact'}
          </span></div>
        </div>
      </div>
    </div>
  )
}

ControlPanel.propTypes = {
  isPaused: PropTypes.bool.isRequired,
  onPlayPause: PropTypes.func.isRequired,
  onClear: PropTypes.func.isRequired,
  filters: PropTypes.shape({
    minThreatScore: PropTypes.number.isRequired,
    maxThreatScore: PropTypes.number.isRequired,
    countries: PropTypes.array.isRequired,
    attackTypes: PropTypes.array.isRequired,
    timeRange: PropTypes.number.isRequired
  }).isRequired,
  onFilterChange: PropTypes.func.isRequired,
  viewMode: PropTypes.oneOf(['realtime', 'replay']).isRequired,
  onViewModeChange: PropTypes.func.isRequired,
  aggregationLevel: PropTypes.oneOf(['ip', 'asn', 'country']).isRequired,
  onAggregationChange: PropTypes.func.isRequired,
  privacyMode: PropTypes.bool.isRequired,
  onPrivacyToggle: PropTypes.func.isRequired,
  events: PropTypes.array.isRequired,
  onTimelineSeek: PropTypes.func.isRequired,
  systemStats: PropTypes.object.isRequired
}

export default ControlPanel