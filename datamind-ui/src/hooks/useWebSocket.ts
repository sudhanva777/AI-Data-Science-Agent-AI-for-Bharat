import { useEffect, useRef, useState, useCallback } from 'react'
import type { LogLine } from '@/types'

type ConnectionState = 'connecting' | 'connected' | 'disconnected' | 'error'

interface UseWebSocketOptions {
    enabled?: boolean
    onMessage?: (msg: Record<string, unknown>) => void
}

const WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000/ws'
const BACKOFF = [1000, 3000, 10000]

export function useWebSocket(room: string, options?: UseWebSocketOptions) {
    const [logs, setLogs] = useState<LogLine[]>([])
    const [connectionState, setConnectionState] = useState<ConnectionState>('disconnected')
    const wsRef = useRef<WebSocket | null>(null)
    const pingRef = useRef<ReturnType<typeof setInterval> | null>(null)
    const retryRef = useRef(0)
    const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
    const enabled = options?.enabled ?? true
    const onMessageRef = useRef(options?.onMessage)
    onMessageRef.current = options?.onMessage

    const cleanup = useCallback(() => {
        if (pingRef.current) clearInterval(pingRef.current)
        if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
        if (wsRef.current) {
            wsRef.current.onclose = null
            wsRef.current.close()
        }
        pingRef.current = null
        reconnectTimer.current = null
        wsRef.current = null
    }, [])

    const connect = useCallback(() => {
        if (!enabled) return
        cleanup()
        setConnectionState('connecting')

        const ws = new WebSocket(`${WS_URL}/${room}`)
        wsRef.current = ws

        ws.onopen = () => {
            setConnectionState('connected')
            retryRef.current = 0
            pingRef.current = setInterval(() => {
                if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'ping' }))
            }, 30000)
        }

        ws.onmessage = (event) => {
            try {
                const msg = JSON.parse(event.data)
                if (msg.type === 'pong') return
                if (msg.type === 'log') {
                    const line: LogLine = {
                        id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
                        timestamp: msg.timestamp,
                        level: msg.level,
                        message: msg.message,
                    }
                    setLogs((prev) => {
                        const next = [...prev, line]
                        return next.length > 500 ? next.slice(-500) : next
                    })
                }
                onMessageRef.current?.(msg)
            } catch { /* ignore non-JSON */ }
        }

        ws.onclose = (event) => {
            setConnectionState('disconnected')
            if (event.code === 4001) {
                // Unauthorized – caller should refresh token
                return
            }
            if (retryRef.current < BACKOFF.length) {
                const delay = BACKOFF[retryRef.current]!
                retryRef.current++
                reconnectTimer.current = setTimeout(connect, delay)
            } else {
                setConnectionState('error')
            }
        }

        ws.onerror = () => {
            ws.close()
        }
    }, [room, enabled, cleanup])

    useEffect(() => {
        if (enabled) connect()
        return cleanup
    }, [enabled, connect, cleanup])

    return {
        logs,
        isConnected: connectionState === 'connected',
        connectionState,
    }
}
