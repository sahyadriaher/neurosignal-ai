import React from "react";
import TranslationalLab from "./TranslationalLab";
import { useState, ReactNode } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";
import { Brain, HeartPulse, FlaskConical, Cpu, History, Activity } from "lucide-react";

const Plot = createPlotlyComponent(Plotly);
const API = "http://127.0.0.1:8000";

const layout = (t: string, x: string, y: string, extra: any = {}): any => ({
  title: { text: t, font: { size: 14 } }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#cbd5e1" }, xaxis: { title: { text: x }, gridcolor: "#16355c" },
  yaxis: { title: { text: y }, gridcolor: "#16355c" }, margin: { t: 40, l: 60, r: 15, b: 45 },
  autosize: true, legend: { orientation: "h" }, ...extra,
});
const PlotBox = (p: { data: any[]; layout: any }) => (
  <Plot data={p.data} layout={p.layout} config={{ responsive: true, displaylogo: false }} useResizeHandler style={{ width: "100%", height: 320 }} />
);

async function call(path: string, init?: RequestInit) {
  const r = await fetch(API + path, init);
  const ct = r.headers.get("content-type") || "";
  const j = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(typeof j === "string" ? j : typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail));
  return j;
}
const form = (o: Record<string, any>, files?: [string, File[]]) => {
  const fd = new FormData();
  Object.entries(o).forEach(([k, v]) => fd.append(k, String(v)));
  files?.[1].forEach((f) => fd.append(files[0], f));
  return fd;
};

const Card = ({ title, children }: { title?: string; children: ReactNode }) => (
  <div className="rounded-xl border border-cyan-900/60 bg-[#0d1f3a] p-4 shadow">
    {title && <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-cyan-400">{title}</h3>}
    {children}
  </div>
);
const Inp = ({ label, value, set, type = "text" }: { label: string; value: any; set: (v: string) => void; type?: string }) => (
  <label className="block text-xs text-slate-400">
    {label}
    <input type={type} value={value} onChange={(e) => set(e.target.value)} className="mt-1 w-full rounded border border-cyan-900 bg-[#081426] px-2 py-1.5 text-sm text-slate-100 outline-none focus:border-cyan-400" />
  </label>
);
const Btn = ({ onClick, busy, children }: { onClick: () => void; busy?: boolean; children: ReactNode }) => (
  <button onClick={onClick} disabled={busy} className="rounded bg-cyan-500 px-4 py-2 text-sm font-semibold text-[#06101f] hover:bg-cyan-400 disabled:opacity-50">
    {busy ? "Processing..." : children}
  </button>
);
const Stat = ({ k, v }: { k: string; v: any }) => (
  <div className="rounded-lg bg-[#081426] p-3">
    <div className="text-xs text-slate-400">{k}</div>
    <div className="text-xl font-bold text-cyan-300">{v ?? "n/a"}</div>
  </div>
);
const f = (v: any, d = 2) => (typeof v === "number" ? v.toFixed(d) : v);
const Err = ({ e }: { e: string }) => (e ? <div className="rounded border border-red-500 bg-red-950/50 p-2 text-sm text-red-300">{e}</div> : null);

function useJob() {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const run = async (fn: () => Promise<void>) => {
    setBusy(true); setErr("");
    try { await fn(); } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  return { busy, err, run };
}

/* ------------------------------ EEG ------------------------------ */
function EEGTab({ subject }: { subject: string }) {
  const [file, setFile] = useState<File | null>(null);
  const [p, setP] = useState({ l_freq: "1", h_freq: "45", notch: "50", start: "0", duration: "30", channel: "0" });
  const [r, setR] = useState<any>(null);
  const { busy, err, run } = useJob();
  const go = () => run(async () => {
    if (!file) throw new Error("Select an .edf/.bdf file");
    setR(await call("/api/analyze/eeg", { method: "POST", body: form({ subject_id: subject, ...p }, ["file", [file]]) }));
  });
  const m = r?.metrics;
  const bands = m ? Object.keys(m.rel_power) : [];
  return (
    <div className="space-y-4">
      <Card title="EEG input & filter configuration">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-7">
          <input type="file" accept=".edf,.bdf" onChange={(e) => setFile(e.target.files?.[0] || null)} className="col-span-2 text-sm text-slate-300" />
          {Object.entries(p).map(([k, v]) => <Inp key={k} label={k} value={v} set={(x) => setP({ ...p, [k]: x })} />)}
        </div>
        <div className="mt-3"><Btn onClick={go} busy={busy}>Analyze EEG</Btn></div>
      </Card>
      <Err e={err} />
      {r && (<>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <Stat k="Channels" v={m.channels.length} /><Stat k="Sampling (Hz)" v={f(m.sfreq, 1)} />
          <Stat k="Window (s)" v={f(m.duration_s, 1)} /><Stat k="Artifact windows" v={`${m.artifact_windows}/${m.total_windows} (${f(m.artifact_pct, 1)}%)`} />
          <Stat k="Beta/Alpha" v={f(m.beta_alpha_ratio, 3)} />
        </div>
        <Card title={`Raw vs filtered - ${r.channel} (uV)`}>
          <PlotBox data={[{ x: r.time, y: r.raw, name: "Raw", type: "scatter", mode: "lines", line: { color: "#64748b", width: 1 } },
            { x: r.time, y: r.filtered, name: "Filtered", type: "scatter", mode: "lines", line: { color: "#22d3ee", width: 1 } }]} layout={layout("", "Time (s)", "uV")} />
        </Card>
        <div className="grid gap-4 md:grid-cols-2">
          <Card title="Welch PSD (channel mean)"><PlotBox data={[{ x: r.psd_freq, y: r.psd, type: "scatter", mode: "lines", fill: "tozeroy", line: { color: "#22d3ee" } }]} layout={layout("", "Frequency (Hz)", "uVÂ²/Hz", { yaxis: { type: "log", title: { text: "uVÂ²/Hz" }, gridcolor: "#16355c" } })} /></Card>
          <Card title="Band power (relative %)"><PlotBox data={[{ x: bands, y: bands.map((b) => 100 * m.rel_power[b]), type: "bar", marker: { color: "#06b6d4" }, text: bands.map((b) => `${f(m.abs_power_uV2[b], 2)} uVÂ²`), hovertemplate: "%{x}: %{y:.1f}% (%{text})<extra></extra>" }]} layout={layout("", "Band", "Relative power (%)")} /></Card>
        </div>
      </>)}
    </div>
  );
}

/* ------------------------------ Cardio ------------------------------ */
function CardioTab({ subject }: { subject: string }) {
  const [files, setFiles] = useState<File[]>([]);
  const [p, setP] = useState({ signal_type: "ecg", channel: "0", fs: "250", max_seconds: "120" });
  const [r, setR] = useState<any>(null);
  const { busy, err, run } = useJob();
  const go = () => run(async () => {
    if (!files.length) throw new Error("Select .hea + .dat (+ .atr) or a .csv");
    setR(await call("/api/analyze/wfdb", { method: "POST", body: form({ subject_id: subject, ...p }, ["files", files]) }));
  });
  const m = r?.metrics;
  return (
    <div className="space-y-4">
      <Card title="WFDB / CSV waveform input">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <input type="file" multiple accept=".dat,.hea,.atr,.csv" onChange={(e) => setFiles(Array.from(e.target.files || []))} className="col-span-2 text-sm text-slate-300" />
          <label className="block text-xs text-slate-400">signal_type
            <select value={p.signal_type} onChange={(e) => setP({ ...p, signal_type: e.target.value })} className="mt-1 w-full rounded border border-cyan-900 bg-[#081426] px-2 py-1.5 text-sm">
              <option value="ecg">ECG</option><option value="ppg">PPG</option><option value="resp">Respiration</option>
            </select></label>
          <Inp label="channel index" value={p.channel} set={(x) => setP({ ...p, channel: x })} />
          <Inp label="fs (CSV only, Hz)" value={p.fs} set={(x) => setP({ ...p, fs: x })} />
        </div>
        <div className="mt-3"><Btn onClick={go} busy={busy}>Analyze signal</Btn></div>
      </Card>
      <Err e={err} />
      {r && (<>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-6">
          <Stat k="Heart rate (BPM)" v={f(m.hr_bpm, 1)} /><Stat k="SDNN (ms)" v={f(m.sdnn_ms, 1)} /><Stat k="RMSSD (ms)" v={f(m.rmssd_ms, 1)} />
          <Stat k="Resp rate (/min)" v={f(m.resp_rate_bpm, 1)} /><Stat k="Detected peaks" v={m.n_peaks} /><Stat k="Annotated beats" v={m.annotated_beats} />
        </div>
        <Card title={`${m.channel} - first 10 s, baseline-corrected (fs ${m.fs} Hz)`}>
          <PlotBox data={[{ x: r.time, y: r.signal, name: "Signal", type: "scatter", mode: "lines", line: { color: "#22d3ee", width: 1.2 } },
            { x: r.peak_times, y: r.peak_values, name: "Peaks", type: "scatter", mode: "markers", marker: { color: "#f43f5e", size: 8 } }]} layout={layout("", "Time (s)", "Amplitude")} />
        </Card>
        {m.rr_ms.length > 0 && <Card title="RR intervals (ms)"><PlotBox data={[{ y: m.rr_ms, type: "scatter", mode: "lines+markers", line: { color: "#a78bfa" } }]} layout={layout("", "Beat #", "RR (ms)")} /></Card>}
      </>)}
    </div>
  );
}

/* ------------------------------ Triage ------------------------------ */
const FIELDS: [string, string][] = [["glucose", "Glucose (mg/dL)"], ["hba1c", "HbA1c (%)"], ["temperature", "Temp (C)"], ["sbp", "Systolic BP"], ["dbp", "Diastolic BP"], ["spo2", "SpO2 (%)"], ["wbc", "WBC (x10Â³/uL)"], ["crp", "CRP (mg/L)"]];
const confColor: any = { High: "bg-red-500/20 text-red-300", Moderate: "bg-amber-500/20 text-amber-300", Low: "bg-sky-500/20 text-sky-300" };
function TriageTab({ subject }: { subject: string }) {
  const [v, setV] = useState<Record<string, string>>({});
  const [r, setR] = useState<any>(null);
  const { busy, err, run } = useJob();
  const go = () => run(async () => {
    const body: any = { subject_id: subject };
    FIELDS.forEach(([k]) => { if (v[k] !== undefined && v[k] !== "") body[k] = Number(v[k]); });
    setR(await call("/api/triage", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }));
  });
  const ri = r?.research_risk_indicators;
  return (
    <div className="space-y-4">
      <Card title={`Clinical panel - Subject ${subject}`}>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {FIELDS.map(([k, l]) => <Inp key={k} label={l} type="number" value={v[k] ?? ""} set={(x) => setV({ ...v, [k]: x })} />)}
        </div>
        <p className="mt-2 text-xs text-slate-400">Saved EEG / ECG metrics for this Subject ID are linked automatically. Leave unmeasured fields blank.</p>
        <div className="mt-3"><Btn onClick={go} busy={busy}>Run Evidence-Gate Triage</Btn></div>
      </Card>
      <Err e={err} />
      {r && (<>
        <Card title="Summary"><p className="text-sm">{r.summary}</p><p className="mt-1 text-xs text-slate-500">{r.disclaimer}</p></Card>
        <Card title="Measured values">
          <div className="overflow-x-auto"><table className="w-full text-left text-sm">
            <thead className="text-xs text-slate-400"><tr><th>Marker</th><th>Value</th><th>Status</th><th>Reference</th></tr></thead>
            <tbody>{r.measured_values.map((x: any) => (
              <tr key={x.marker} className="border-t border-cyan-900/40"><td className="py-1">{x.marker}</td><td>{x.value} {x.unit}</td>
                <td className={x.abnormal ? "text-amber-300" : "text-emerald-300"}>{x.status}</td><td className="text-xs text-slate-400">{x.reference}</td></tr>))}</tbody>
          </table></div>
        </Card>
        <div className="grid gap-4 md:grid-cols-2">
          {r.flagged_systems.map((s: any) => (
            <Card key={s.system} title={s.system}>
              <span className={`rounded px-2 py-0.5 text-xs font-semibold ${confColor[s.confidence]}`}>Confidence: {s.confidence}</span>
              <ul className="mt-2 list-disc pl-5 text-sm">{s.evidence.map((e: string) => <li key={e}>{e}</li>)}</ul>
              {s.missing_tests.length > 0 && <div className="mt-2 text-xs text-amber-300">Missing: {s.missing_tests.join("; ")}</div>}
            </Card>))}
        </div>
        <Card title="Research risk indicators (not measured values)">
          <div className="text-sm">Autonomic stress index: <b className="text-cyan-300">{ri.autonomic_stress_index === null ? "insufficient signal data" : f(ri.autonomic_stress_index)}</b></div>
          <ul className="mt-1 list-disc pl-5 text-sm">{Object.entries(ri.components).map(([k, c]: any) => <li key={k}>{k}: {f(c.value, 2)} {c.flag ? "(flagged)" : "(within heuristic range)"}</li>)}</ul>
          <p className="mt-1 text-xs text-slate-500">{ri.note}</p>
        </Card>
        <Card title="Missing tests needed">
          {r.missing_tests_needed.length ? <ul className="list-disc pl-5 text-sm text-amber-300">{r.missing_tests_needed.map((t: string) => <li key={t}>{t}</li>)}</ul> : <span className="text-sm">None identified.</span>}
        </Card>
      </>)}
    </div>
  );
}

/* ------------------------------ ML ------------------------------ */
function MLTab() {
  const [file, setFile] = useState<File | null>(null);
  const [p, setP] = useState({ label_col: "label", group_col: "subject_id", n_estimators: "300", n_splits: "5" });
  const [r, setR] = useState<any>(null);
  const { busy, err, run } = useJob();
  const go = () => run(async () => {
    if (!file) throw new Error("Select a labeled CSV");
    setR(await call("/api/ml/train", { method: "POST", body: form(p, ["file", [file]]) }));
  });
  const fi = r ? Object.entries(r.feature_importance).slice(0, 15) : [];
  return (
    <div className="space-y-4">
      <Card title="Patient-independent Random Forest (GroupKFold)">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files?.[0] || null)} className="text-sm text-slate-300" />
          {Object.entries(p).map(([k, x]) => <Inp key={k} label={k} value={x} set={(y) => setP({ ...p, [k]: y })} />)}
        </div>
        <div className="mt-3"><Btn onClick={go} busy={busy}>Train & evaluate</Btn></div>
      </Card>
      <Err e={err} />
      {r && (<>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-7">
          <Stat k="Accuracy" v={f(r.accuracy, 3)} /><Stat k="Precision" v={f(r.precision, 3)} /><Stat k="Recall" v={f(r.recall, 3)} />
          <Stat k="F1" v={f(r.f1, 3)} /><Stat k="ROC-AUC" v={f(r.roc_auc, 3)} /><Stat k="Subjects" v={r.n_subjects} /><Stat k="Folds" v={r.n_splits} />
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          <Card title="Confusion matrix (out-of-fold)">
            <PlotBox data={[{ z: r.confusion_matrix, x: r.classes, y: r.classes, type: "heatmap", colorscale: "Blues", text: r.confusion_matrix, texttemplate: "%{text}", showscale: false }]} layout={layout("", "Predicted", "True", { yaxis: { title: { text: "True" }, autorange: "reversed" } })} />
          </Card>
          <Card title="Feature importance (final model, top 15)">
            <PlotBox data={[{ x: fi.map((e: any) => e[1]).reverse(), y: fi.map((e: any) => e[0]).reverse(), type: "bar", orientation: "h", marker: { color: "#22d3ee" } }]} layout={layout("", "Importance", "", { margin: { t: 20, l: 130, r: 15, b: 45 } })} />
          </Card>
        </div>
      </>)}
    </div>
  );
}

/* ------------------------------ History ------------------------------ */
function PrettyMetrics({ kind, m }: { kind: string; m: any }) {
  if (!m) return null;
  if (kind === "eeg") {
    const p = m.rel_power || {};
    return (
      <div className="mt-2 grid grid-cols-2 gap-2 rounded-lg bg-[#06101f] p-3 text-xs md:grid-cols-4">
        <div><span className="text-slate-400">Sampling:</span> <b className="text-cyan-300">{m.sfreq} Hz</b></div>
        <div><span className="text-slate-400">Window:</span> <b className="text-cyan-300">{f(m.duration_s, 1)} s</b></div>
        <div><span className="text-slate-400">Beta/Alpha:</span> <b className="text-cyan-300">{f(m.beta_alpha_ratio, 3)}</b></div>
        <div><span className="text-slate-400">Artifacts:</span> <b className="text-cyan-300">{f(m.artifact_pct, 1)}%</b></div>
        <div><span className="text-slate-400">Delta:</span> <b>{f((p.delta || 0) * 100, 1)}%</b></div>
        <div><span className="text-slate-400">Theta:</span> <b>{f((p.theta || 0) * 100, 1)}%</b></div>
        <div><span className="text-slate-400">Alpha:</span> <b>{f((p.alpha || 0) * 100, 1)}%</b></div>
        <div><span className="text-slate-400">Beta:</span> <b>{f((p.beta || 0) * 100, 1)}%</b></div>
      </div>
    );
  }
  if (kind === "cardio") {
    return (
      <div className="mt-2 grid grid-cols-2 gap-2 rounded-lg bg-[#06101f] p-3 text-xs md:grid-cols-4">
        <div><span className="text-slate-400">Signal:</span> <b className="uppercase text-cyan-300">{m.signal_type} ({m.channel})</b></div>
        <div><span className="text-slate-400">Heart Rate:</span> <b className="text-cyan-300">{f(m.hr_bpm, 1)} BPM</b></div>
        <div><span className="text-slate-400">SDNN:</span> <b className="text-cyan-300">{f(m.sdnn_ms, 1)} ms</b></div>
        <div><span className="text-slate-400">RMSSD:</span> <b className="text-cyan-300">{f(m.rmssd_ms, 1)} ms</b></div>
        <div><span className="text-slate-400">Resp Rate:</span> <b>{f(m.resp_rate_bpm, 1)} /min</b></div>
        <div><span className="text-slate-400">Detected Peaks:</span> <b>{m.n_peaks}</b></div>
        <div><span className="text-slate-400">Duration:</span> <b>{f(m.duration_s, 1)} s</b></div>
      </div>
    );
  }
  if (kind === "triage") {
    return (
      <div className="mt-2 space-y-2 rounded-lg bg-[#06101f] p-3 text-xs">
        <div className="font-semibold text-cyan-300">{m.summary}</div>
        <div className="flex flex-wrap gap-2">
          {(m.measured_values || []).map((v: any) => (
            <span key={v.marker} className={`rounded px-2 py-0.5 ${v.abnormal ? "bg-amber-950/70 text-amber-300" : "bg-slate-800 text-slate-300"}`}>
              {v.marker}: <b>{v.value} {v.unit}</b> ({v.status})
            </span>
          ))}
        </div>
        {(m.flagged_systems || []).length > 0 && (
          <div className="text-slate-300">
            <span className="text-slate-400">Flagged Systems: </span>
            {m.flagged_systems.map((s: any) => `${s.system} (${s.confidence})`).join(" • ")}
          </div>
        )}
      </div>
    );
  }
  if (kind === "ml") {
    return (
      <div className="mt-2 grid grid-cols-2 gap-2 rounded-lg bg-[#06101f] p-3 text-xs md:grid-cols-5">
        <div><span className="text-slate-400">Accuracy:</span> <b className="text-cyan-300">{f(m.accuracy, 3)}</b></div>
        <div><span className="text-slate-400">F1 Score:</span> <b className="text-cyan-300">{f(m.f1, 3)}</b></div>
        <div><span className="text-slate-400">ROC AUC:</span> <b className="text-cyan-300">{f(m.roc_auc, 3)}</b></div>
        <div><span className="text-slate-400">Subjects:</span> <b>{m.n_groups}</b></div>
        <div><span className="text-slate-400">Folds:</span> <b>{m.n_splits}</b></div>
      </div>
    );
  }
  return null;
}

function HistoryTab({ subject }: { subject: string }) {
  const [rows, setRows] = useState<any[]>([]);
  const [all, setAll] = useState(false);
  const { busy, err, run } = useJob();
  const load = () => run(async () => {
    setRows(await call("/api/history" + (all ? "" : `?subject_id=${encodeURIComponent(subject)}`)));
  });
  const dl = (fmt: string) => {
    const q = new URLSearchParams({ fmt, ...(all ? {} : { subject_id: subject }) });
    window.open(API + "/api/report?" + q.toString(), "_blank");
  };
  return (
    <div className="space-y-4">
      <Card title="Saved runs (SQLite)">
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-300"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} /> All subjects</label>
          <Btn onClick={load} busy={busy}>Load history</Btn>
          <Btn onClick={() => dl("json")} busy={false}>Download JSON</Btn>
          <Btn onClick={() => dl("md")} busy={false}>Download Markdown</Btn>
        </div>
      </Card>
      <Err e={err} />
      {rows.length > 0 && (
        <Card>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-cyan-900 text-slate-400">
                <tr><th className="p-2">ID</th><th>Subject</th><th>Type</th><th>Created</th><th>File</th><th>Saved Details</th></tr>
              </thead>
              <tbody>
                {rows.map((x) => (
                  <tr key={x.id} className="border-b border-cyan-950/60 align-top">
                    <td className="p-2 font-semibold text-cyan-300">{x.id}</td>
                    <td className="p-2">{x.subject_id}</td>
                    <td className="p-2 uppercase">{x.kind}</td>
                    <td className="p-2 text-slate-400">{x.created}</td>
                    <td className="p-2">{x.filename || "-"}</td>
                    <td className="p-2"><PrettyMetrics kind={x.kind} m={x.metrics} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState("eeg");
  const [subject, setSubject] = useState("S001");
  const tabs = [
    ["eeg", "EEG Lab", Brain],
    ["cardio", "ECG & Cardiorespiratory", HeartPulse],
    ["triage", "Labs & Triage", FlaskConical],
    ["ml", "ML Trainer", Cpu],
    ["history", "History & Export", History],
    ["translational", "Translational Lab", Activity],
  ] as const;
  return (
    <div className="min-h-screen bg-[#06101f] text-slate-100">
      <header className="border-b border-cyan-900/60 bg-[#081426] px-6 py-3">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3">
          <div className="text-lg font-bold tracking-tight text-cyan-400">NeuroSignal AI</div>
          <div className="w-44"><Inp label="Subject ID" value={subject} set={setSubject} /></div>
        </div>
        <nav className="mx-auto mt-3 flex max-w-6xl flex-wrap gap-2">
          {tabs.map(([id, label, Icon]) => (
            <button key={id} onClick={() => setTab(id)} className={`flex items-center gap-1.5 rounded-t px-3 py-2 text-xs font-medium ${tab === id ? "border-b-2 border-cyan-400 bg-[#0d1f3a] text-cyan-300" : "text-slate-400 hover:text-slate-200"}`}>
              <Icon size={14} /> {label}
            </button>
          ))}
        </nav>
      </header>
      <main className="mx-auto max-w-6xl p-6">
        {tab === "eeg" && <EEGTab subject={subject} />}
        {tab === "cardio" && <CardioTab subject={subject} />}
        {tab === "triage" && <TriageTab subject={subject} />}
        {tab === "ml" && <MLTab />}
        {tab === "history" && <HistoryTab subject={subject} />}
        {tab === "translational" && React.createElement(TranslationalLab, { subject })}
      </main>
    </div>
  );
}


