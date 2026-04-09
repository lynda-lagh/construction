/**
 * App.jsx — Main split-panel layout
 *
 * LEFT  (60%): Live annotated video feed (MJPEG)
 * RIGHT (40%): Equipment analytics dashboard
 */
import React from "react";
import { VideoFeed } from "./components/VideoFeed";
import { Dashboard } from "./components/Dashboard";
import { useEquipmentData } from "./hooks/useWebSocket";

export default function App() {
  const { equipment, connected } = useEquipmentData();

  return (
    <div style={{
      display: "flex",
      flexDirection: "column",
      height: "100vh",
      background: "#020617",
      fontFamily: "'Inter', 'Segoe UI', sans-serif",
      color: "#f1f5f9",
    }}>
      {/* Top bar */}
      <header style={{
        display: "flex",
        alignItems: "center",
        padding: "10px 20px",
        borderBottom: "1px solid #1e293b",
        background: "#0f172a",
        flexShrink: 0,
        gap: 16,
      }}>
        <span style={{ fontSize: 18 }}>🏗️</span>
        <span style={{ fontWeight: 700, fontSize: 15, color: "#f1f5f9", letterSpacing: "-0.01em" }}>
          Equipment Utilization Monitor
        </span>
        <span style={{ color: "#334155", fontSize: 12, marginLeft: "auto" }}>
          Real-time • Computer Vision • Kafka
        </span>
      </header>

      {/* Main panels */}
      <div style={{
        display: "flex",
        flex: 1,
        overflow: "hidden",
        padding: "14px",
        gap: "14px",
      }}>
        {/* LEFT: Video */}
        <div style={{ flex: "0 0 60%", minWidth: 0 }}>
          <VideoFeed />
        </div>

        {/* RIGHT: Dashboard */}
        <div style={{ flex: "0 0 40%", minWidth: 0, overflowY: "auto" }}>
          <Dashboard equipment={equipment} connected={connected} />
        </div>
      </div>
    </div>
  );
}
