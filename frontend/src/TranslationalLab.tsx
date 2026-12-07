import React, { useEffect, useRef, useState } from "react";
import Plot from "react-plotly.js";
import { Radio, ShieldCheck, FileCode2, AlertTriangle } from "lucide-react";

const API = "http://127.0.0.1:8000";
const WS_URL = "ws://127.0.0.1:8000/ws/stream";

export default function TranslationalLab({ subject }: { subject: string }) {
  const [mode, setMode] = useState("replay_eeg");
  const [filePath, setFilePath] = useState("");
  const [speed, setSpeed] = useState("1");
  const [streaming, setStreaming] = useState(false);
  const [frame, setFrame] = useState<any>(null);
  const [streamErr, setStreamErr] = useState("");
  const wsRef = useRef<WebSocket | null>(null);

  const toggleStream = () => {
    if (streaming) { wsRef.current?.close(); setStreaming(false); return; }
    setStreamErr(""); setFrame(null);
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;
    ws.onopen = () => { setStreaming(true); ws.send(JSON.stringify({ mode, file_path: filePath, speed: Number(speed) || 1 })); };
    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      if (data.error) { setStreamErr(data.error); setStreaming(false); ws.close(); }
      else if (data.done) { setStreaming(false); ws.close(); }
      else { setFrame(data); }
    };
    ws.onerror = () => { setStreamErr("WebSocket connection failed. Ensure backend port 8000 is running."); setStreaming(false); };
    ws.onclose = () => setStreaming(false);
  };
  useEffect(() => () => wsRef.current?.close(), []);

  const [sqiFile, setSqiFile] = useState<File | null>(null);
  const [sqiStart, setSqiStart] = useState("2990");
  const [runIca, setRunIca] = useState(true);
  const [sqiRes, setSqiRes] = useState<any>(null);
  const [sqiBusy, setSqiBusy] = useState(false);
  const [sqiErr, setSqiErr] = useState("");

  const runSqi = async () => {
    if (!sqiFile) return setSqiErr("Select an .edf or .bdf file first.");
    setSqiBusy(true); setSqiErr("");
    try {
      const fd = new FormData();
      fd.append("file", sqiFile); fd.append("start", sqiStart); fd.append("duration", "30"); fd.append("notch", "60"); fd.append("run_ica", String(runIca));
      const res = await fetch(`${API}/api/sqi/eeg`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "SQI/ICA failed");
      setSqiRes(data);
    } catch (e: any) { setSqiErr(e.message); } finally { setSqiBusy(false); }
  };

  const [calFile, setCalFile] = useState<File | null>(null);
  const [calRes, setCalRes] = useState<any>(null);
  const [calBusy, setCalBusy] = useState(false);
  const [calErr, setCalErr] = useState("");

  const runCalibrated = async () => {
    if (!calFile) return setCalErr("Select a labeled .csv file (e.g., biomedical_features.csv).");
    setCalBusy(true); setCalErr("");
    try {
      const fd = new FormData();
      fd.append("file", calFile);
      const res = await fetch(`${API}/api/ml/calibrated`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Calibration failed");
      setCalRes(data);
    } catch (e: any) { setCalErr(e.message); } finally { setCalBusy(false); }
  };
  const h = React.createElement;
  const cardCls = "rounded-xl border border-cyan-900/60 bg-[#0b192f] p-4";
  const hdrCls = "mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-300";
  const inpCls = "mt-1 w-full rounded border border-cyan-900 bg-[#081426] px-2 py-1.5 text-sm text-slate-100";
  const btnCls = "rounded bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400";

  return h("div", { className: "space-y-6" },
    // 1. LIVE STREAMING
    h("div", { className: cardCls },
      h("div", { className: hdrCls }, h(Radio, { size: 15 }), " 1. Real-Time Live Streaming Ingestion (WebSockets / LSL / PhysioNet Replay)"),
      h("div", { className: "grid grid-cols-1 gap-3 md:grid-cols-4" },
        h("label", { className: "block text-xs text-slate-400" }, "Stream Source",
          h("select", { value: mode, onChange: (e: any) => setMode(e.target.value), className: inpCls },
            h("option", { value: "replay_eeg" }, "Replay Real EEG (chb01_03.edf)"),
            h("option", { value: "replay_ecg" }, "Replay Real ECG (100.hea)"),
            h("option", { value: "lsl" }, "Live Lab Streaming Layer (pylsl)")
          )
        ),
        h("label", { className: "block text-xs text-slate-400 md:col-span-2" }, "Custom File Path (Optional - auto-finds in Downloads)",
          h("input", { value: filePath, onChange: (e: any) => setFilePath(e.target.value), placeholder: "Auto-detects chb01_03.edf or 100.hea in Downloads", className: inpCls })
        ),
        h("label", { className: "block text-xs text-slate-400" }, "Playback Speed (x)",
          h("input", { value: speed, onChange: (e: any) => setSpeed(e.target.value), className: inpCls })
        )
      ),
      h("div", { className: "mt-3 flex flex-wrap items-center gap-3" },
        h("button", { onClick: toggleStream, className: streaming ? "rounded bg-rose-600 px-4 py-1.5 text-xs font-semibold text-white" : btnCls },
          streaming ? "Stop Live Stream" : "Start Live Stream"
        ),
        frame && h("span", { className: `rounded px-2.5 py-1 text-xs font-semibold ${frame.artifact ? "bg-amber-950 text-amber-300" : "bg-emerald-950 text-emerald-300"}` },
          `t = ${frame.t_start}s | Channel: ${frame.channel} | Live SQI: ${frame.sqi}% ${frame.artifact ? "- ARTIFACT FLAGGED" : "- CLEAN"}`
        )
      ),
      streamErr && h("div", { className: "mt-2 text-xs text-rose-400" }, streamErr),
      frame && h("div", { className: "mt-3" },
        h(Plot, {
          data: [
            { x: frame.time, y: frame.values, type: "scatter", mode: "lines", name: frame.channel, line: { color: frame.artifact ? "#f59e0b" : "#22d3ee", width: 1.5 } },
            ...(frame.peaks?.length ? [{ x: frame.peaks, y: frame.peaks.map(() => Math.max(...frame.values) * 0.9), type: "scatter", mode: "markers", name: "Live R-Peaks", marker: { color: "#f43f5e", size: 8 } }] : [])
          ],
          layout: { paper_bgcolor: "#081426", plot_bgcolor: "#081426", font: { color: "#cbd5e1", size: 11 }, margin: { l: 45, r: 15, t: 15, b: 35 }, height: 230, xaxis: { title: "Stream Time (s)", gridcolor: "#16355c" }, yaxis: { title: "Amplitude", gridcolor: "#16355c" } },
          useResizeHandler: true, style: { width: "100%" }, config: { displayModeBar: false }
        })
      )
    ),

    // 2. SQI & ICA
    h("div", { className: cardCls },
      h("div", { className: hdrCls }, h(ShieldCheck, { size: 15 }), " 2. Automated Signal Quality Index (0-100% SQI) & MNE ICA Artifact Rejection"),
      h("div", { className: "flex flex-wrap items-end gap-3" },
        h("input", { type: "file", accept: ".edf,.bdf", onChange: (e: any) => setSqiFile(e.target.files?.[0] || null), className: "text-xs text-slate-300" }),
        h("label", { className: "text-xs text-slate-400" }, "Start (s)",
          h("input", { value: sqiStart, onChange: (e: any) => setSqiStart(e.target.value), className: "ml-2 w-20 rounded border border-cyan-900 bg-[#081426] px-2 py-1 text-xs text-slate-100" })
        ),
        h("label", { className: "flex items-center gap-1.5 text-xs text-slate-300" },
          h("input", { type: "checkbox", checked: runIca, onChange: (e: any) => setRunIca(e.target.checked) }),
          "Run MNE FastICA Ocular/Muscle Cleaning"
        ),
        h("button", { onClick: runSqi, disabled: sqiBusy, className: btnCls }, sqiBusy ? "Computing SQI & ICA..." : "Evaluate SQI & Clean")
      ),
      sqiErr && h("div", { className: "mt-2 text-xs text-rose-400" }, sqiErr),
      sqiRes && h("div", { className: "mt-4 space-y-3" },
        h("div", { className: "flex flex-wrap items-center gap-3 text-xs" },
          h("span", { className: "rounded bg-[#081426] px-3 py-1.5 font-bold text-cyan-300" }, `Mean Recording SQI: ${sqiRes.mean_sqi_pct}%`),
          h("span", { className: `rounded px-3 py-1.5 font-bold ${sqiRes.mean_sqi_pct >= 60 ? "bg-emerald-950 text-emerald-300" : "bg-rose-950 text-rose-300"}` }, `Clinical Gate: ${sqiRes.clinical_gate}`),
          sqiRes.ica?.applied && h("span", { className: "rounded bg-slate-800 px-3 py-1.5 text-slate-200" }, `ICA Excluded Components: ${sqiRes.ica.excluded_components.length ? sqiRes.ica.excluded_components.join(", ") : "None flagged"}`)
        ),
        h(Plot, {
          data: [
            { x: sqiRes.time, y: sqiRes.before_ica, name: "Before ICA", type: "scatter", mode: "lines", line: { color: "#64748b", width: 1 } },
            { x: sqiRes.time, y: sqiRes.after_ica, name: "After ICA Cleaned", type: "scatter", mode: "lines", line: { color: "#22d3ee", width: 1 } }
          ],
          layout: { paper_bgcolor: "#081426", plot_bgcolor: "#081426", font: { color: "#cbd5e1", size: 11 }, margin: { l: 45, r: 15, t: 15, b: 35 }, height: 220, xaxis: { title: "Time (s)", gridcolor: "#16355c" }, yaxis: { title: `${sqiRes.channel} (uV)`, gridcolor: "#16355c" } },
          useResizeHandler: true, style: { width: "100%" }, config: { displayModeBar: false }
        }),
        h("div", { className: "max-h-44 space-y-1 overflow-y-auto rounded border border-cyan-950 bg-[#081426] p-2 text-xs" },
          sqiRes.channel_sqi.map((c: any) =>
            h("div", { key: c.channel, className: "flex flex-wrap justify-between gap-2 border-b border-cyan-950/60 py-1" },
              h("span", { className: "font-semibold text-cyan-300" }, c.channel),
              h("span", null, `SQI: ${c.sqi_pct}%`),
              h("span", null, `Line: ${c.line_noise_pct}%`),
              h("span", { className: c.sqi_pct >= 60 ? "text-emerald-400" : "text-rose-400" }, c.status),
              h("span", { className: "text-slate-400" }, c.issues.join("; "))
            )
          )
        )
      )
    ),

    // 3. HL7 FHIR R4 & EDF+ ANNOTATIONS
    h("div", { className: cardCls },
      h("div", { className: hdrCls }, h(FileCode2, { size: 15 }), ` 3. Clinical Interoperability (HL7 FHIR R4 Bundle & EDF+ TAL Annotations - Subject ${subject})`),
      h("p", { className: "mb-3 text-xs text-slate-400" }, "Maps saved lab values to international LOINC/UCUM codes in HL7 FHIR R4 JSON format and exports detected EEG/ECG event intervals as EDF+ annotation tracks."),
      h("div", { className: "flex flex-wrap gap-3" },
        h("button", { onClick: () => window.open(`${API}/api/export/medical-summary?subject_id=${encodeURIComponent(subject)}`, "_blank"), className: btnCls }, "View Formatted Medical Report"), h("button", { onClick: () => window.open(`${API}/api/export/fhir?subject_id=${encodeURIComponent(subject)}`, "_blank"), className: "rounded border border-cyan-500 px-4 py-1.5 text-xs font-semibold text-cyan-300 hover:bg-cyan-950" }, "Export HL7 FHIR R4 Bundle (JSON)"),
        h("button", { onClick: () => window.open(`${API}/api/export/edfplus?subject_id=${encodeURIComponent(subject)}`, "_blank"), className: "rounded border border-cyan-500 px-4 py-1.5 text-xs font-semibold text-cyan-300 hover:bg-cyan-950" }, "Export EDF+ Annotation Track (CSV)")
      )
    ),

    // 4. CALIBRATED UNCERTAINTY & OOD DRIFT
    h("div", { className: cardCls },
      h("div", { className: hdrCls }, h(AlertTriangle, { size: 15 }), " 4. Model Drift, Calibration & Uncertainty Abstention (CalibratedClassifierCV + Z-Drift)"),
      h("div", { className: "flex flex-wrap items-center gap-3" },
        h("input", { type: "file", accept: ".csv", onChange: (e: any) => setCalFile(e.target.files?.[0] || null), className: "text-xs text-slate-300" }),
        h("button", { onClick: runCalibrated, disabled: calBusy, className: btnCls }, calBusy ? "Calibrating..." : "Run Calibrated Uncertainty & Drift Audit")
      ),
      calErr && h("div", { className: "mt-2 text-xs text-rose-400" }, calErr),
      calRes && h("div", { className: "mt-3 space-y-2 text-xs" },
        h("div", { className: "flex flex-wrap gap-4" },
          h("span", null, "Subjects: ", h("b", { className: "text-cyan-300" }, calRes.n_subjects)),
          h("span", null, "Deferred to Clinician: ", h("b", { className: "text-amber-300" }, `${calRes.deferred_to_clinician} / ${calRes.n_samples}`)),
          h("span", null, "OOD Drift Alerts (|Z| > 3): ", h("b", { className: "text-rose-300" }, calRes.ood_drift_detected))
        ),
        h("div", { className: "max-h-48 space-y-1 overflow-y-auto rounded border border-cyan-950 bg-[#081426] p-2" },
          calRes.predictions.map((p: any, i: number) =>
            h("div", { key: i, className: "flex flex-wrap justify-between gap-2 border-b border-cyan-950/60 py-1" },
              h("span", { className: "font-semibold text-cyan-300" }, p.subject_id),
              h("span", null, `True: ${p.true_label}`),
              h("span", null, `Prob: ${p.calibrated_prob} (${p.confidence_pct}%)`),
              h("span", null, `Z-Drift: ${p.max_feature_z_drift}`),
              h("span", { className: p.abstention_flag ? "font-semibold text-amber-300" : "text-emerald-400" }, p.clinical_action)
            )
          )
        )
      )
    )
  );
}

