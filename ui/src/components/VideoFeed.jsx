/**
 * VideoFeed.jsx — Left panel: live annotated MJPEG video stream
 */
import React, { useState } from "react";

const API_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

export function VideoFeed() {
  const [error, setError] = useState(false);

  return (
    <div style={{
      display: "flex",
      flexDirection: "column",
      height: "100%",
      background: "#020617",
      borderRadius: 10,
      overflow: "hidden",
      border: "1px solid #1e293b",
    }}>
      {/* Header bar */}
      <div style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "10px 14px",
        borderBottom: "1px solid #1e293b",
        background: "#0f172a",
        flexShrink: 0,
      }}>
        <span style={{ width: 8, height: 8, borderRadius: "50%", background: "#ef4444", display: "inline-block" }} />
        <span style={{ color: "#94a3b8", fontSize: 12, fontWeight: 600, letterSpacing: "0.06em" }}>
          LIVE FEED
        </span>
        <span style={{ color: "#334155", fontSize: 11, marginLeft: "auto" }}>
          {API_URL}/video
        </span>
      </div>

      {/* Video */}
      <div style={{ flex: 1, position: "relative", background: "#000", minHeight: 0 }}>
        {error ? (
          <div style={{
            position: "absolute", inset: 0,
            display: "flex", flexDirection: "column",
            alignItems: "center", justifyContent: "center",
            color: "#475569", gap: 8,
          }}>
            <span style={{ fontSize: 32 }}>📷</span>
            <span style={{ fontSize: 13 }}>Video stream unavailable</span>
            <span style={{ fontSize: 11, color: "#334155" }}>
              Make sure vision service is running
            </span>
            <button
              onClick={() => setError(false)}
              style={{
                marginTop: 8, padding: "6px 16px",
                background: "#1e293b", color: "#94a3b8",
                border: "1px solid #334155", borderRadius: 6,
                cursor: "pointer", fontSize: 12,
              }}
            >
              Retry
            </button>
          </div>
        ) : (
          <img
            src={`${API_URL}/video`}
            alt="Live feed"
            style={{
              width: "100%",
              height: "100%",
              objectFit: "contain",
              display: "block",
            }}
            onError={() => setError(true)}
          />
        )}
      </div>

      {/* Legend */}
      <div style={{
        display: "flex",
        gap: 16,
        padding: "8px 14px",
        borderTop: "1px solid #1e293b",
        background: "#0f172a",
        flexShrink: 0,
      }}>
        {[
          { label: "Excavator", color: "#22c55e" },
          { label: "Dump Truck", color: "#f97316" },
          { label: "Wheel Loader", color: "#facc15" },
        ].map(({ label, color }) => (
          <div key={label} style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <span style={{ width: 10, height: 10, background: color, borderRadius: 2, display: "inline-block" }} />
            <span style={{ color: "#64748b", fontSize: 11 }}>{label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
