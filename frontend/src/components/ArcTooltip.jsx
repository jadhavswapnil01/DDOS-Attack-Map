import React from 'react'
import PropTypes from 'prop-types'

const ArcTooltip = ({ arc }) => {
  if (!arc) return null

  const formatNumber = (num) => {
    if (num >= 1000000) return (num / 1000000).toFixed(1) + 'M'
    if (num >= 1000) return (num / 1000).toFixed(1) + 'K'
    return num.toFixed(0)
  }

  const formatThreatScore = (score) => {
    const percentage = (score * 100).toFixed(1)
    return `${percentage}%`
  }

  const getThreatLevel = (score) => {
    if (score >= 0.8) return { level: 'Critical', color: 'text-red-400' }
    if (score >= 0.6) return { level: 'High', color: 'text-orange-400' }
    if (score >= 0.4) return { level: 'Medium', color: 'text-yellow-400' }
    if (score >= 0.2) return { level: 'Low', color: 'text-green-400' }
    return { level: 'Minimal', color: 'text-gray-400' }
  }

  const threat = getThreatLevel(arc.maxThreatScore)
  const eventCount = arc.events?.length || 1
  const latestEvent = arc.events?.[0] || arc

  return (
    <div className="bg-gray-900 border border-gray-600 rounded-lg shadow-xl p-4 min-w-80 max-w-96">
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center space-x-2">
          <div className={`w-3 h-3 rounded-full ${
            threat.level === 'Critical' ? 'bg-red-500' :
            threat.level === 'High' ? 'bg-orange-500' :
            threat.level === 'Medium' ? 'bg-yellow-500' :
            threat.level === 'Low' ? 'bg-green-500' : 'bg-gray-500'
          } animate-pulse`}></div>
          <span className={`font-semibold ${threat.color}`}>{threat.level} Threat</span>
        </div>
        {eventCount > 1 && (
          <span className="text-xs bg-gray-700 px-2 py-1 rounded-full text-gray-300">
            {eventCount} events
          </span>
        )}
      </div>

      {/* Route Information */}
      <div className="space-y-2 mb-4">
        <div className="flex items-center space-x-2">
          <span className="text-xs text-gray-400 w-12">From:</span>
          <div className="flex-1">
            <div className="flex items-center space-x-2">
              <span className="font-medium text-white">{arc.srcCountry}</span>
              <span className="text-xs bg-gray-700 px-2 py-1 rounded text-gray-300">
                {arc.srcCountryCode}
              </span>
            </div>
            {arc.srcAsn && arc.srcAsn !== 'Unknown' && (
              <div className="text-xs text-gray-400 mt-1">{arc.srcAsn}</div>
            )}
          </div>
        </div>
        
        <div className="flex items-center space-x-2">
          <span className="text-xs text-gray-400 w-12">To:</span>
          <div className="flex-1">
            <div className="flex items-center space-x-2">
              <span className="font-medium text-white">{arc.dstCountry}</span>
              <span className="text-xs bg-gray-700 px-2 py-1 rounded text-gray-300">
                {arc.dstCountryCode}
              </span>
            </div>
            {arc.dstAsn && arc.dstAsn !== 'Unknown' && (
              <div className="text-xs text-gray-400 mt-1">{arc.dstAsn}</div>
            )}
          </div>
        </div>
      </div>

      {/* Attack Metrics */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <div className="bg-gray-800 rounded p-3">
          <div className="text-xs text-gray-400 mb-1">Threat Score</div>
          <div className={`text-lg font-bold ${threat.color}`}>
            {formatThreatScore(arc.maxThreatScore)}
          </div>
        </div>
        
        <div className="bg-gray-800 rounded p-3">
          <div className="text-xs text-gray-400 mb-1">Attack Type</div>
          <div className="text-sm font-medium text-white capitalize">
            {latestEvent.attack_type?.replace(/_/g, ' ') || 'Unknown'}
          </div>
        </div>
        
        <div className="bg-gray-800 rounded p-3">
          <div className="text-xs text-gray-400 mb-1">Volume (RPS)</div>
          <div className="text-lg font-bold text-red-400">
            {formatNumber(arc.totalVolume)}
          </div>
        </div>
        
        <div className="bg-gray-800 rounded p-3">
          <div className="text-xs text-gray-400 mb-1">Duration</div>
          <div className="text-sm font-medium text-white">
            {latestEvent.duration ? `${Math.round(latestEvent.duration)}s` : 'N/A'}
          </div>
        </div>
      </div>

      {/* SHAP Features (if available) */}
      {latestEvent.shap_features && Object.keys(latestEvent.shap_features).length > 0 && (
        <div className="mb-4">
          <div className="text-xs text-gray-400 mb-2">Key Indicators</div>
          <div className="space-y-1">
            {Object.entries(latestEvent.shap_features)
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

      {/* Threat Intelligence (if available) */}
      {latestEvent.threat_intel && Object.keys(latestEvent.threat_intel).length > 0 && (
        <div className="mb-4">
          <div className="text-xs text-gray-400 mb-2">Threat Intel</div>
          <div className="space-y-1">
            {latestEvent.threat_intel.source && (
              <div className="flex justify-between items-center text-xs">
                <span className="text-gray-300">Source</span>
                <span className="text-blue-400 capitalize">
                  {latestEvent.threat_intel.source}
                </span>
              </div>
            )}
            {latestEvent.threat_intel.botnet_name && 
             latestEvent.threat_intel.botnet_name !== 'Unknown' && (
              <div className="flex justify-between items-center text-xs">
                <span className="text-gray-300">Botnet</span>
                <span className="text-red-400">
                  {latestEvent.threat_intel.botnet_name}
                </span>
              </div>
            )}
            {latestEvent.threat_intel.attack_family && (
              <div className="flex justify-between items-center text-xs">
                <span className="text-gray-300">Family</span>
                <span className="text-orange-400">
                  {latestEvent.threat_intel.attack_family}
                </span>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Timeline */}
      <div className="border-t border-gray-700 pt-3">
        <div className="flex justify-between items-center text-xs">
          <span className="text-gray-400">Latest Event</span>
          <span className="text-gray-300">
            {new Date(latestEvent.timestamp).toLocaleTimeString()}
          </span>
        </div>
        {eventCount > 1 && (
          <div className="flex justify-between items-center text-xs mt-1">
            <span className="text-gray-400">Event Count</span>
            <span className="text-blue-400 font-medium">{eventCount}</span>
          </div>
        )}
      </div>

      {/* Additional Network Info */}
      {(latestEvent.src_port || latestEvent.dst_port) && (
        <div className="border-t border-gray-700 pt-3 mt-3">
          <div className="text-xs text-gray-400 mb-2">Network Details</div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            {latestEvent.src_port && (
              <div>
                <span className="text-gray-400">Src Port:</span>
                <span className="text-white ml-1">{latestEvent.src_port}</span>
              </div>
            )}
            {latestEvent.dst_port && (
              <div>
                <span className="text-gray-400">Dst Port:</span>
                <span className="text-white ml-1">{latestEvent.dst_port}</span>
              </div>
            )}
            {latestEvent.protocol && (
              <div className="col-span-2">
                <span className="text-gray-400">Protocol:</span>
                <span className="text-white ml-1 uppercase">{latestEvent.protocol}</span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

ArcTooltip.propTypes = {
  arc: PropTypes.shape({
    events: PropTypes.array,
    totalVolume: PropTypes.number,
    maxThreatScore: PropTypes.number,
    avgThreatScore: PropTypes.number,
    srcCountry: PropTypes.string,
    dstCountry: PropTypes.string,
    srcCountryCode: PropTypes.string,
    dstCountryCode: PropTypes.string,
    srcAsn: PropTypes.string,
    dstAsn: PropTypes.string,
    attackType: PropTypes.string,
    timestamp: PropTypes.string,
    shap_features: PropTypes.object,
    threat_intel: PropTypes.object
  })
}

export default ArcTooltip