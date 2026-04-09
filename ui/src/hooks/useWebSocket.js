/**
 * useWebSocket.js — Live analytics data hook
 *
 * Connects to the API WebSocket and maintains a map of
 * track_id → latest analytics object.
 */
import { useEffect, useRef, useState, useCallback } from "react";

const API_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";
const WS_URL = API_URL.replace(/^http/, "ws") + "/ws";

export function useEquipmentData() {
  const [equipment, setEquipment] = useState({});   // track_id → analytics msg
  const [connected, setConnected] = useState(false);
  const wsRef = useRef(null);
  const reconnectTimer = useRef(null);

  const connect = useCallback(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      console.log("WS connected");
    };

    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "ping") return;

        if (msg.type === "snapshot") {
          // Initial snapshot: array of all equipment
          const map = {};
          for (const item of msg.data) {
            map[item.track_id] = item;
          }
          setEquipment(map);
        } else if (msg.track_id) {
          // Live update for one track
          setEquipment((prev) => ({
            ...prev,
            [msg.track_id]: msg,
          }));
        }
      } catch (e) {
        console.warn("WS parse error", e);
      }
    };

    ws.onclose = () => {
      setConnected(false);
      // Reconnect after 3s
      reconnectTimer.current = setTimeout(connect, 3000);
    };

    ws.onerror = () => ws.close();
  }, []);

  useEffect(() => {
    connect();
    return () => {
      clearTimeout(reconnectTimer.current);
      wsRef.current?.close();
    };
  }, [connect]);

  return { equipment: Object.values(equipment), connected };
}
