/**
 * EquipmentCard.jsx — Live stats card for one tracked equipment
 */
import React from "react";

const TYPE_LABELS = {
  excavator: "Excavator",
  dump_truck: "Dump Truck",
  wheel_loader: "Wheel Loader",
};

const ACTIVITY_COLORS = {
  DIGGING:  "#22d3ee",
  SWINGING: "#34d399",
  DUMPING:  "#f97316",
  MOVING:   "#a3e635",
  WAITING:  "#94a3b8",
};

const TYPE_ICONS = {
  excavator:    "⛏",
  dump_truck:   "🚛",
  wheel_loader: "🚜",
};

function UtilBar({ pct }) {
  const color = pct >= 70 ? "#22c55e" : pct >= 40 ? "#f59e0b" : "#ef4444";
  return (
    <div style={{ background: "#1e293b", borderRadius: 4, height: 8, overflow: "hidden" }}>
      <div style={{
        width: `${Math.min(pct, 100)}%`,
        height: "100%",
        background: color,
        transition: "width 0.6s ease",
        borderRadius: 4,
      }} />
    </div>
  );
}

export function EquipmentCard({ data }) {
  // Support both old and new analytics message formats
  const track_id = data.track_id;
  const equipment_type = data.equipment_type || data.equipment_class;
  
  // Handle nested utilization object (new format) or flat fields (old format)
  const utilization = data.utilization || {};
  const is_active = (data.is_active !== undefined) ? data.is_active : (utilization.current_state === "ACTIVE");
  const current_activity = data.current_activity || utilization.current_activity;
  
  // Handle nested time_analytics object (new format) or flat fields (old format)
  const time_analytics = data.time_analytics || {};
  const active_seconds = data.active_seconds || time_analytics.total_active_seconds || 0;
  const idle_seconds = data.idle_seconds || time_analytics.total_idle_seconds || 0;
  const utilization_pct = data.utilization_pct || time_analytics.utilization_percent || 0;

  const actColor = ACTIVITY_COLORS[current_activity] || "#94a3b8";
  const label = TYPE_LABELS[equipment_type] || equipment_type;
  const icon = TYPE_ICONS[equipment_type] || "🔧";

  const fmt = (s) => {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return `${m}m ${sec}s`;
  };

  return (
    <div style={{
      background: "#0f172a",
      border: `1px solid ${is_active ? "#334155" : "#1e293b"}`,
      borderLeft: `3px solid ${is_active ? "#22d3ee" : "#475569"}`,
      borderRadius: 8,
      padding: "14px 16px",
      marginBottom: 10,
      transition: "border-color 0.3s",
    }}>
      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontSize: 18 }}>{icon}</span>
          <div>
            <div style={{ color: "#f1f5f9", fontWeight: 600, fontSize: 13 }}>{label}</div>
            <div style={{ color: "#64748b", fontSize: 11 }}>{track_id}</div>
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{
            background: actColor + "22",
            color: actColor,
            borderRadius: 4,
            padding: "2px 8px",
            fontSize: 11,
            fontWeight: 600,
            letterSpacing: "0.05em",
          }}>
            {current_activity || "–"}
          </span>
          <span style={{
            width: 8,
            height: 8,
            borderRadius: "50%",
            background: is_active ? "#22c55e" : "#475569",
            display: "inline-block",
            boxShadow: is_active ? "0 0 6px #22c55e" : "none",
          }} />
        </div>
      </div>

      {/* Utilization bar */}
      <div style={{ marginBottom: 6 }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
          <span style={{ color: "#94a3b8", fontSize: 11 }}>Utilization</span>
          <span style={{ color: "#f1f5f9", fontSize: 12, fontWeight: 600 }}>{utilization_pct}%</span>
        </div>
        <UtilBar pct={utilization_pct} />
      </div>

      {/* Time stats */}
      <div style={{ display: "flex", gap: 16, marginTop: 8 }}>
        <div>
          <div style={{ color: "#22c55e", fontSize: 12, fontWeight: 600 }}>{fmt(active_seconds)}</div>
          <div style={{ color: "#475569", fontSize: 10 }}>Active</div>
        </div>
        <div>
          <div style={{ color: "#f87171", fontSize: 12, fontWeight: 600 }}>{fmt(idle_seconds)}</div>
          <div style={{ color: "#475569", fontSize: 10 }}>Idle</div>
        </div>
        <div>
          <div style={{ color: "#94a3b8", fontSize: 12, fontWeight: 600 }}>{fmt(active_seconds + idle_seconds)}</div>
          <div style={{ color: "#475569", fontSize: 10 }}>Total</div>
        </div>
      </div>
    </div>
  );
}
