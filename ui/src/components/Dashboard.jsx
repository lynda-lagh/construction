/**
 * Dashboard.jsx — Right panel: fleet metrics + utilization chart
 */
import React, { useMemo } from "react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, Cell,
} from "recharts";
import { EquipmentCard } from "./EquipmentCard";

const API_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";

function StatBox({ label, value, sub, color = "#22d3ee" }) {
  return (
    <div style={{
      background: "#0f172a",
      border: "1px solid #1e293b",
      borderRadius: 8,
      padding: "14px 16px",
      flex: 1,
    }}>
      <div style={{ color: "#64748b", fontSize: 11, marginBottom: 4 }}>{label}</div>
      <div style={{ color, fontSize: 22, fontWeight: 700 }}>{value}</div>
      {sub && <div style={{ color: "#475569", fontSize: 10, marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

export function Dashboard({ equipment, connected }) {
  // Helper to get active status from both formats
  const getIsActive = (e) => {
    if (e.is_active !== undefined) return e.is_active;
    return e.utilization?.current_state === "ACTIVE";
  };
  
  // Helper to get utilization percent from both formats
  const getUtilPct = (e) => {
    return e.utilization_pct || e.time_analytics?.utilization_percent || 0;
  };
  
  // Helper to get active seconds from both formats
  const getActiveSeconds = (e) => {
    return e.active_seconds || e.time_analytics?.total_active_seconds || 0;
  };
  
  // Helper to get idle seconds from both formats
  const getIdleSeconds = (e) => {
    return e.idle_seconds || e.time_analytics?.total_idle_seconds || 0;
  };

  const activeCount = equipment.filter(e => getIsActive(e)).length;
  const idleCount = equipment.filter(e => !getIsActive(e)).length;

  const avgUtil = useMemo(() => {
    if (!equipment.length) return 0;
    const sum = equipment.reduce((acc, e) => acc + getUtilPct(e), 0);
    return (sum / equipment.length).toFixed(1);
  }, [equipment]);

  const chartData = equipment.map(e => ({
    name: e.track_id.replace(/_/g, " "),
    util: getUtilPct(e),
    active: parseFloat((getActiveSeconds(e) / 60).toFixed(1)),
    idle: parseFloat((getIdleSeconds(e) / 60).toFixed(1)),
  }));

  return (
    <div style={{
      display: "flex",
      flexDirection: "column",
      height: "100%",
      gap: 12,
      overflowY: "auto",
      paddingRight: 2,
    }}>
      {/* Connection indicator */}
      <div style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        color: connected ? "#22c55e" : "#f87171",
        fontSize: 11,
        fontWeight: 600,
        letterSpacing: "0.06em",
      }}>
        <span style={{
          width: 7, height: 7, borderRadius: "50%",
          background: connected ? "#22c55e" : "#f87171",
          display: "inline-block",
          boxShadow: connected ? "0 0 5px #22c55e" : "none",
        }} />
        {connected ? "LIVE" : "RECONNECTING..."}
      </div>

      {/* Stat boxes */}
      <div style={{ display: "flex", gap: 10 }}>
        <StatBox label="Fleet Utilization" value={`${avgUtil}%`} color="#22d3ee" />
        <StatBox label="Active" value={activeCount} color="#22c55e" sub="units working" />
        <StatBox label="Idle" value={idleCount} color="#f87171" sub="units idle" />
      </div>

      {/* Utilization bar chart */}
      {chartData.length > 0 && (
        <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, padding: "12px 8px 6px" }}>
          <div style={{ color: "#64748b", fontSize: 11, marginBottom: 8, paddingLeft: 8 }}>
            UTILIZATION BY UNIT
          </div>
          <ResponsiveContainer width="100%" height={120}>
            <BarChart data={chartData} margin={{ top: 0, right: 8, bottom: 0, left: -10 }}>
              <XAxis dataKey="name" tick={{ fill: "#475569", fontSize: 9 }} tickLine={false} axisLine={false} />
              <YAxis domain={[0, 100]} tick={{ fill: "#475569", fontSize: 9 }} tickLine={false} axisLine={false} />
              <Tooltip
                contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 6, fontSize: 11 }}
                labelStyle={{ color: "#94a3b8" }}
                formatter={(v) => [`${v}%`, "Utilization"]}
              />
              <Bar dataKey="util" radius={[3, 3, 0, 0]}>
                {chartData.map((entry, index) => (
                  <Cell
                    key={index}
                    fill={entry.util >= 70 ? "#22c55e" : entry.util >= 40 ? "#f59e0b" : "#ef4444"}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Active/Idle time stacked chart */}
      {chartData.length > 0 && (
        <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 8, padding: "12px 8px 6px" }}>
          <div style={{ color: "#64748b", fontSize: 11, marginBottom: 8, paddingLeft: 8 }}>
            ACTIVE vs IDLE TIME (minutes)
          </div>
          <ResponsiveContainer width="100%" height={120}>
            <BarChart data={chartData} margin={{ top: 0, right: 8, bottom: 0, left: -10 }}>
              <XAxis dataKey="name" tick={{ fill: "#475569", fontSize: 9 }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fill: "#475569", fontSize: 9 }} tickLine={false} axisLine={false} />
              <Tooltip
                contentStyle={{ background: "#1e293b", border: "1px solid #334155", borderRadius: 6, fontSize: 11 }}
                formatter={(v, name) => [`${v} min`, name]}
              />
              <Bar dataKey="active" stackId="t" fill="#22c55e" radius={[0, 0, 0, 0]} name="Active" />
              <Bar dataKey="idle" stackId="t" fill="#ef4444" radius={[3, 3, 0, 0]} name="Idle" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Per-equipment cards */}
      <div style={{ color: "#64748b", fontSize: 11, letterSpacing: "0.06em", marginTop: 4 }}>
        EQUIPMENT UNITS
      </div>
      {equipment.length === 0 ? (
        <div style={{
          color: "#334155", fontSize: 13, textAlign: "center",
          padding: "30px 0", border: "1px dashed #1e293b", borderRadius: 8,
        }}>
          Waiting for detections…
        </div>
      ) : (
        equipment.map(e => <EquipmentCard key={e.track_id} data={e} />)
      )}
    </div>
  );
}
