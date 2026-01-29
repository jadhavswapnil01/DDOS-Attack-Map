/**
 * WebSocket service for real-time event streaming
 * Handles connection management, reconnection, and message parsing
 */

export class WebSocketService {
  constructor() {
    this.ws = null
    this.url = this._getWebSocketUrl()
    this.reconnectAttempts = 0
    this.maxReconnectAttempts = 5
    this.reconnectDelay = 1000 // Start with 1 second
    this.maxReconnectDelay = 30000 // Max 30 seconds
    this.reconnectTimer = null
    this.isManualDisconnect = false
    
    // Event handlers
    this.onConnectHandler = null
    this.onDisconnectHandler = null
    this.onEventHandler = null
    this.onErrorHandler = null
    
    // Message buffer for handling bursts
    this.messageBuffer = []
    this.bufferTimer = null
    this.bufferDelay = 50 // Reduced to 50ms for better responsiveness
    
    // Connection state
    this.isConnecting = false
    this.lastPingTime = null
    this.pingInterval = null
    
    console.log('WebSocket service initialized with URL:', this.url)
  }
  
  _getWebSocketUrl() {
    // Use the Vite proxy for WebSocket connections in development
    if (process.env.NODE_ENV === 'development') {
      // Use the same host and port as the current page for Vite proxy
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const host = window.location.hostname;
      const port = window.location.port; // This will be 3000 (Vite dev server)
      
      return `${protocol}//${host}:${port}/ws/events`;
    } else {
      // In production, determine WebSocket URL based on current location
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const host = window.location.hostname;
      const port = window.location.port;
      
      return `${protocol}//${host}${port ? ':' + port : ''}/ws/events`;
    }
  }
  
  connect() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      console.log('WebSocket already connected')
      return Promise.resolve()
    }
    
    if (this.isConnecting) {
      console.log('WebSocket connection already in progress')
      return Promise.resolve()
    }
    
    return new Promise((resolve, reject) => {
      this.isConnecting = true
      this.isManualDisconnect = false
      
      try {
        console.log('Connecting to WebSocket:', this.url)
        this.ws = new WebSocket(this.url)
        
        // Store resolve/reject for this connection attempt
        this._connectionResolve = resolve
        this._connectionReject = reject
        
        this.ws.onopen = this._handleOpen.bind(this)
        this.ws.onmessage = this._handleMessage.bind(this)
        this.ws.onclose = this._handleClose.bind(this)
        this.ws.onerror = this._handleError.bind(this)
        
        // Set connection timeout
        setTimeout(() => {
          if (this.isConnecting) {
            console.warn('WebSocket connection timeout')
            this.isConnecting = false
            this._connectionReject?.(new Error('Connection timeout'))
            if (this.ws && this.ws.readyState !== WebSocket.OPEN) {
              this.ws.close()
            }
          }
        }, 10000) // 10 second timeout
        
      } catch (error) {
        console.error('WebSocket connection error:', error)
        this.isConnecting = false
        this._connectionReject?.(error)
        this._handleConnectionFailure()
      }
    })
  }
  
  disconnect() {
    console.log('Manually disconnecting WebSocket')
    this.isManualDisconnect = true
    this._clearReconnectTimer()
    this._clearPingTimer()
    
    if (this.ws) {
      this.ws.close(1000, 'Manual disconnect')
    }
  }
  
  send(data) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data))
      return true
    } else {
      console.warn('WebSocket not connected, cannot send message')
      return false
    }
  }
  
  // Event handler setters
  onConnect(handler) {
    this.onConnectHandler = handler
  }
  
  onDisconnect(handler) {
    this.onDisconnectHandler = handler
  }
  
  onEvent(handler) {
    this.onEventHandler = handler
  }
  
  onError(handler) {
    this.onErrorHandler = handler
  }
  
  // Private methods
  _handleOpen(event) {
    console.log('WebSocket connected successfully')
    this.isConnecting = false
    this.reconnectAttempts = 0
    this.reconnectDelay = 1000
    
    // Start ping/pong for connection health
    this._startPingTimer()
    
    // Resolve connection promise
    this._connectionResolve?.()
    
    if (this.onConnectHandler) {
      try {
        this.onConnectHandler()
      } catch (error) {
        console.error('Error in connect handler:', error)
      }
    }
  }
  
  _handleMessage(event) {
    try {
      // Handle plain text "pong" responses
      if (event.data === 'pong') {
        this._handlePong()
        return
      }
      
      const data = JSON.parse(event.data)
      
      // Handle different message types
      switch (data.type) {
        case 'event':
          this._bufferEvent(data.data || data)
          break
        case 'batch':
          if (data.events && Array.isArray(data.events)) {
            data.events.forEach(event => this._bufferEvent(event))
          }
          break
        case 'ping':
          this._handlePing()
          break
        case 'pong':
          this._handlePong()
          break
        case 'error':
          console.error('Server error:', data.message)
          if (this.onErrorHandler) {
            this.onErrorHandler(new Error(data.message))
          }
          break
        default:
          // Assume it's an event if no type specified
          this._bufferEvent(data)
      }
      
    } catch (error) {
      console.error('Error parsing WebSocket message:', error, event.data)
    }
  }
  
  _handleClose(event) {
    console.log('WebSocket connection closed:', event.code, event.reason)
    this.isConnecting = false
    this._clearPingTimer()
    
    // Reject connection promise if still pending
    if (this._connectionReject) {
      this._connectionReject(new Error(`Connection closed: ${event.code} ${event.reason}`))
    }
    
    if (this.onDisconnectHandler) {
      try {
        this.onDisconnectHandler()
      } catch (error) {
        console.error('Error in disconnect handler:', error)
      }
    }
    
    // Attempt reconnection if not manually disconnected
    if (!this.isManualDisconnect && event.code !== 1000) {
      this._scheduleReconnect()
    }
  }
  
  _handleError(event) {
    console.error('WebSocket error:', event)
    this.isConnecting = false
    
    // Reject connection promise if still pending
    if (this._connectionReject) {
      this._connectionReject(new Error('WebSocket connection error'))
    }
    
    if (this.onErrorHandler) {
      try {
        this.onErrorHandler(new Error('WebSocket connection error'))
      } catch (error) {
        console.error('Error in error handler:', error)
      }
    }
  }
  
  _handleConnectionFailure() {
    if (this.onErrorHandler) {
      try {
        this.onErrorHandler(new Error('Failed to establish WebSocket connection'))
      } catch (error) {
        console.error('Error in error handler:', error)
      }
    }
    
    if (!this.isManualDisconnect) {
      this._scheduleReconnect()
    }
  }
  
  _bufferEvent(event) {
    // Add event to buffer
    this.messageBuffer.push(event)
    
    // Process buffer if not already scheduled
    if (!this.bufferTimer) {
      this.bufferTimer = setTimeout(() => {
        this._processMessageBuffer()
      }, this.bufferDelay)
    }
  }
  
  _processMessageBuffer() {
    if (this.messageBuffer.length === 0) {
      this.bufferTimer = null
      return
    }
    
    // Process all buffered events
    const events = [...this.messageBuffer]
    this.messageBuffer = []
    this.bufferTimer = null
    
    if (this.onEventHandler) {
      // Send events one by one to maintain order
      events.forEach(event => {
        try {
          // Validate event structure
          if (this._isValidEvent(event)) {
            this.onEventHandler(event)
          } else {
            console.warn('Invalid event received:', event)
          }
        } catch (error) {
          console.error('Error processing event:', error, event)
        }
      })
    }
  }
  
  _isValidEvent(event) {
    // Basic event validation - make it more lenient
    return (
      event &&
      typeof event === 'object' &&
      event.id &&
      event.timestamp
    )
  }
  
  _scheduleReconnect() {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.error('Max reconnection attempts reached, giving up')
      if (this.onErrorHandler) {
        this.onErrorHandler(new Error('Maximum reconnection attempts exceeded'))
      }
      return
    }
    
    this.reconnectAttempts++
    const delay = Math.min(
      this.reconnectDelay * Math.pow(2, this.reconnectAttempts - 1),
      this.maxReconnectDelay
    )
    
    console.log(`Scheduling reconnection attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts} in ${delay}ms`)
    
    this.reconnectTimer = setTimeout(() => {
      console.log(`Attempting to reconnect (${this.reconnectAttempts}/${this.maxReconnectAttempts})`)
      this.connect()
    }, delay)
  }
  
  _clearReconnectTimer() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }
  }
  
  _startPingTimer() {
    this._clearPingTimer()
    
    // Send ping every 30 seconds
    this.pingInterval = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.lastPingTime = Date.now()
        this.send({ type: 'ping', timestamp: this.lastPingTime })
      }
    }, 30000)
  }
  
  _clearPingTimer() {
    if (this.pingInterval) {
      clearInterval(this.pingInterval)
      this.pingInterval = null
    }
  }
  
  _handlePing() {
    // Respond to server ping
    this.send({ type: 'pong', timestamp: Date.now() })
  }
  
  _handlePong() {
    // Handle server pong response
    if (this.lastPingTime) {
      const latency = Date.now() - this.lastPingTime
      console.debug('WebSocket latency:', latency + 'ms')
    }
  }
  
  // Public utility methods
  getConnectionState() {
    if (!this.ws) return 'DISCONNECTED'
    
    switch (this.ws.readyState) {
      case WebSocket.CONNECTING:
        return 'CONNECTING'
      case WebSocket.OPEN:
        return 'CONNECTED'
      case WebSocket.CLOSING:
        return 'DISCONNECTING'
      case WebSocket.CLOSED:
        return 'DISCONNECTED'
      default:
        return 'UNKNOWN'
    }
  }
  
  isConnected() {
    return this.ws && this.ws.readyState === WebSocket.OPEN
  }
  
  getReconnectAttempts() {
    return this.reconnectAttempts
  }
  
  getBufferSize() {
    return this.messageBuffer.length
  }
  
  // Statistics
  getStats() {
    return {
      connectionState: this.getConnectionState(),
      isConnected: this.isConnected(),
      reconnectAttempts: this.reconnectAttempts,
      bufferSize: this.getBufferSize(),
      url: this.url,
      lastPingTime: this.lastPingTime
    }
  }
}

// Export singleton instance
export const wsService = new WebSocketService()
export default WebSocketService