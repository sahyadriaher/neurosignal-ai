import io, json, os, sqlite3, tempfile
from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd
import mne, wfdb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from scipy import signal as sig
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

mne.set_log_level("ERROR")
trap = getattr(np, "trapezoid", None) or np.trapz
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "neurosignal.db")

app = FastAPI(title="NeuroSignal AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


with db() as _c:
    _c.execute("""CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_id TEXT, kind TEXT, created TEXT, filename TEXT, metrics TEXT)""")


def save(subject, kind, filename, metrics):
    c = db()
    cur = c.execute("INSERT INTO runs(subject_id,kind,created,filename,metrics) VALUES(?,?,?,?,?)",
                    (subject, kind, datetime.utcnow().isoformat(timespec="seconds") + "Z", filename, json.dumps(metrics)))
    c.commit()
    rid = cur.lastrowid
    c.close()
    return rid


def latest(subject, kind):
    c = db()
    r = c.execute("SELECT metrics FROM runs WHERE subject_id=? AND kind=? ORDER BY id DESC LIMIT 1", (subject, kind)).fetchone()
    c.close()
    return json.loads(r["metrics"]) if r else None


def ds(x, n=4000):
    x = np.asarray(x)
    idx = np.linspace(0, len(x) - 1, min(n, len(x))).astype(int)
    return idx, x[idx]


# ------------------------------------------------------------------ EEG
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


@app.post("/api/analyze/eeg")
async def analyze_eeg(file: UploadFile = File(...), subject_id: str = Form("UNKNOWN"),
                      l_freq: float = Form(1.0), h_freq: float = Form(45.0), notch: float = Form(50.0),
                      start: float = Form(0.0), duration: float = Form(30.0), channel: int = Form(0),
                      artifact_uv: float = Form(150.0)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".edf", ".bdf"):
        raise HTTPException(400, "Upload a .edf or .bdf file")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rec" + ext)
        with open(p, "wb") as fh:
            fh.write(await file.read())
        try:
            raw = mne.io.read_raw_bdf(p, preload=True) if ext == ".bdf" else mne.io.read_raw_edf(p, preload=True)
        except Exception as e:
            raise HTTPException(422, f"MNE could not read file: {e}")
        picks = mne.pick_types(raw.info, eeg=True)
        if len(picks):
            raw.pick(picks)
        fs = raw.info["sfreq"]
        tmax = raw.times[-1]
        start = float(min(max(start, 0), max(tmax - 1, 0)))
        raw.crop(start, min(start + duration, tmax))
    hi = min(h_freq, fs / 2 - 1)
    filt = raw.copy().filter(l_freq, hi, verbose=False)
    if 0 < notch < fs / 2:
        filt.notch_filter([notch], verbose=False)
    X = raw.get_data() * 1e6
    F = filt.get_data() * 1e6
    nper = int(min(F.shape[1], 4 * fs))
    f, P = sig.welch(F, fs, nperseg=nper)
    Pm = P.mean(0)
    tot_mask = (f >= 0.5) & (f <= 45)
    total = float(trap(Pm[tot_mask], f[tot_mask]))
    absb, relb = {}, {}
    for k, (lo, hi_) in BANDS.items():
        m = (f >= lo) & (f < hi_)
        absb[k] = float(trap(Pm[m], f[m])) if m.sum() > 1 else 0.0
        relb[k] = absb[k] / total if total > 0 else 0.0
    w = int(fs)
    n = F.shape[1] // w
    ptp = np.array([np.ptp(F[:, i * w:(i + 1) * w], axis=1) for i in range(n)]) if n else np.zeros((0, F.shape[0]))
    bad = (ptp > artifact_uv).any(axis=1) if n else np.array([], bool)
    ch = int(min(max(channel, 0), F.shape[0] - 1))
    idx, rawc = ds(X[ch])
    _, fc = ds(F[ch])
    metrics = {"channels": raw.ch_names, "sfreq": fs, "duration_s": float(raw.times[-1]),
               "abs_power_uV2": absb, "rel_power": relb,
               "beta_alpha_ratio": absb["beta"] / absb["alpha"] if absb["alpha"] > 0 else None,
               "artifact_windows": int(bad.sum()), "total_windows": int(n),
               "artifact_pct": float(100 * bad.mean()) if n else 0.0,
               "artifact_threshold_uV_ptp": artifact_uv,
               "filter": {"l_freq": l_freq, "h_freq": hi, "notch": notch}}
    rid = save(subject_id, "eeg", file.filename, metrics)
    return {"run_id": rid, "metrics": metrics, "channel": raw.ch_names[ch],
            "time": (idx / fs).tolist(), "raw": rawc.tolist(), "filtered": fc.tolist(),
            "psd_freq": f[f <= 60].tolist(), "psd": Pm[f <= 60].tolist(),
            "bad_window_starts_s": [float(i) for i in np.where(bad)[0]]}


# ------------------------------------------------------- ECG / PPG / RESP
def process(x, fs, kind):
    x = np.asarray(x, float)
    x = np.nan_to_num(x - np.nanmean(x))
    nyq = fs / 2

    def bp(lo, hi, o=3):
        b, a = sig.butter(o, [lo / nyq, min(hi, nyq * 0.95) / nyq], btype="band")
        return sig.filtfilt(b, a, x)

    out = {"hr_bpm": None, "rr_ms": [], "sdnn_ms": None, "rmssd_ms": None, "resp_rate_bpm": None}
    if kind == "resp":
        clean = bp(0.05, 0.8, 2)
        peaks, _ = sig.find_peaks(clean, distance=int(1.5 * fs), prominence=0.3 * np.std(clean))
        out["resp_rate_bpm"] = float(len(peaks) / (len(x) / fs / 60))
        return clean, peaks, out
    if kind == "ppg":
        clean = bp(0.5, 8, 2)
        peaks, _ = sig.find_peaks(clean, distance=int(0.3 * fs), prominence=0.4 * np.std(clean))
    else:
        b, a = sig.butter(2, 0.5 / nyq, btype="high")  # baseline wander removal
        clean = sig.filtfilt(b, a, x)
        det = bp(5, 15, 2)
        env = np.convolve(det ** 2, np.ones(max(int(0.15 * fs), 1)) / max(int(0.15 * fs), 1), "same")
        cand, _ = sig.find_peaks(env, distance=int(0.25 * fs), height=0.25 * np.percentile(env, 99))
        r = int(0.05 * fs)
        peaks = np.unique([max(c - r, 0) + int(np.argmax(np.abs(clean[max(c - r, 0):c + r + 1]))) for c in cand]).astype(int)
    rr = np.diff(peaks) / fs * 1000
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) >= 3:
        out.update(hr_bpm=float(60000 / rr.mean()), rr_ms=rr.tolist(), sdnn_ms=float(np.std(rr, ddof=1)),
                   rmssd_ms=float(np.sqrt(np.mean(np.diff(rr) ** 2))))
    if len(peaks) >= 8 and (peaks[-1] - peaks[0]) / fs > 30:  # respiration-induced amplitude modulation
        t = peaks / fs
        tt = np.arange(t[0], t[-1], 0.25)
        a = np.interp(tt, t, clean[peaks])
        a -= a.mean()
        f, P = sig.welch(a, 4, nperseg=min(len(a), 256))
        m = (f >= 0.1) & (f <= 0.5)
        if m.any():
            out["resp_rate_bpm"] = float(f[m][np.argmax(P[m])] * 60)
    return clean, peaks, out


@app.post("/api/analyze/wfdb")
async def analyze_wfdb(files: List[UploadFile] = File(...), subject_id: str = Form("UNKNOWN"),
                       signal_type: str = Form("ecg"), channel: int = Form(0), fs: float = Form(250.0),
                       max_seconds: float = Form(120.0)):
    if signal_type not in ("ecg", "ppg", "resp"):
        raise HTTPException(400, "signal_type must be ecg, ppg or resp")
    ann_n, ch_name, fname = None, f"col{channel}", files[0].filename
    with tempfile.TemporaryDirectory() as d:
        for f_ in files:
            with open(os.path.join(d, os.path.basename(f_.filename)), "wb") as fh:
                fh.write(await f_.read())
        names = os.listdir(d)
        heas = [n for n in names if n.endswith(".hea")]
        try:
            if heas:
                stem = os.path.join(d, heas[0][:-4])
                h = wfdb.rdheader(stem)
                rec = wfdb.rdrecord(stem, sampto=int(max_seconds * h.fs))
                channel = int(min(max(channel, 0), rec.p_signal.shape[1] - 1))
                x, fs, ch_name = rec.p_signal[:, channel], float(rec.fs), rec.sig_name[channel]
                if any(n.endswith(".atr") for n in names):
                    ann = wfdb.rdann(stem, "atr", sampto=int(max_seconds * h.fs))
                    ann_n = int(len(ann.sample))
            else:
                csvs = [n for n in names if n.lower().endswith(".csv")]
                if not csvs:
                    raise HTTPException(400, "Provide .hea + .dat (+ optional .atr) or a .csv")
                df = pd.read_csv(os.path.join(d, csvs[0])).select_dtypes("number")
                channel = int(min(max(channel, 0), df.shape[1] - 1))
                ch_name = str(df.columns[channel])
                x = df.iloc[:int(max_seconds * fs), channel].interpolate().bfill().ffill().to_numpy()
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(422, f"Could not read record: {e}")
    clean, peaks, m = process(x, fs, signal_type)
    m.update(signal_type=signal_type, fs=fs, channel=ch_name, duration_s=len(x) / fs,
             n_peaks=int(len(peaks)), annotated_beats=ann_n)
    rid = save(subject_id, "cardio", fname, {k: v for k, v in m.items() if k != "rr_ms"} | {"n_rr": len(m["rr_ms"])})
    n = int(min(len(clean), 10 * fs))
    return {"run_id": rid, "metrics": m, "time": (np.arange(n) / fs).tolist(), "signal": clean[:n].tolist(),
            "peak_times": (peaks[peaks < n] / fs).tolist(), "peak_values": clean[peaks[peaks < n]].tolist()}


# ---------------------------------------------------------------- Triage
class TriageIn(BaseModel):
    subject_id: str
    glucose: Optional[float] = None       # mg/dL
    hba1c: Optional[float] = None         # %
    temperature: Optional[float] = None   # deg C
    sbp: Optional[float] = None           # mmHg
    dbp: Optional[float] = None           # mmHg
    spo2: Optional[float] = None          # %
    wbc: Optional[float] = None           # x10^3/uL
    crp: Optional[float] = None           # mg/L


REF = {"glucose": ("mg/dL", "70-99 fasting; 100-125 prediabetes range; >=126 diabetes range"),
       "hba1c": ("%", "<5.7 normal; 5.7-6.4 prediabetes; >=6.5 diabetes range"),
       "temperature": ("C", "36.1-37.2; >=38.0 fever"),
       "sbp": ("mmHg", "<120 normal; 130-139 elevated; >=140 hypertensive range"),
       "dbp": ("mmHg", "<80 normal; 80-89 elevated; >=90 hypertensive range"),
       "spo2": ("%", ">=95 normal; <94 low; <90 critical"),
       "wbc": ("x10^3/uL", "4.0-11.0"), "crp": ("mg/L", "<3 normal; 3-10 mild; >10 elevated")}


def status(k, v):
    if k == "glucose": return "diabetes-range" if v >= 126 else "prediabetes-range" if v >= 100 else "low" if v < 70 else "normal"
    if k == "hba1c": return "diabetes-range" if v >= 6.5 else "prediabetes-range" if v >= 5.7 else "normal"
    if k == "temperature": return "fever" if v >= 38 else "low" if v < 36.1 else "borderline" if v > 37.2 else "normal"
    if k == "sbp": return "hypertensive-range" if v >= 140 else "elevated" if v >= 130 else "low" if v < 90 else "normal"
    if k == "dbp": return "hypertensive-range" if v >= 90 else "elevated" if v >= 80 else "low" if v < 60 else "normal"
    if k == "spo2": return "critical" if v < 90 else "low" if v < 94 else "normal"
    if k == "wbc": return "high" if v > 11 else "low" if v < 4 else "normal"
    if k == "crp": return "elevated" if v > 10 else "mild" if v >= 3 else "normal"


def conf(hits, labs):
    return "High" if hits >= 3 and labs >= 1 else "Moderate" if hits >= 2 else "Low"


@app.post("/api/triage")
def triage(t: TriageIn):
    vals = {k: v for k, v in t.model_dump().items() if k != "subject_id" and v is not None}
    flags = []
    for k, v in vals.items():
        s = status(k, v)
        flags.append({"marker": k, "value": v, "unit": REF[k][0], "reference": REF[k][1], "status": s, "abnormal": s != "normal"})
    st = {f["marker"]: f["status"] for f in flags}
    eeg, car = latest(t.subject_id, "eeg"), latest(t.subject_id, "cardio")
    hr = car.get("hr_bpm") if car else None
    rmssd, sdnn = (car.get("rmssd_ms"), car.get("sdnn_ms")) if car else (None, None)
    rresp = car.get("resp_rate_bpm") if car else None
    ba = eeg.get("beta_alpha_ratio") if eeg else None
    systems, missing = [], []

    # Systemic infection / inflammation
    ev, labs = [], 0
    if hr and hr > 100: ev.append(f"Tachycardia from saved signal: {hr:.0f} BPM")
    if st.get("temperature") == "fever": ev.append(f"Fever {vals['temperature']} C")
    if st.get("wbc") in ("high", "low"): ev.append(f"WBC {vals['wbc']} ({st['wbc']})"); labs += 1
    if st.get("crp") in ("elevated", "mild"): ev.append(f"CRP {vals['crp']} mg/L ({st['crp']})"); labs += 1
    ms = []
    if ev:
        if "wbc" not in vals: ms.append("WBC with differential")
        if "crp" not in vals: ms.append("CRP (and procalcitonin if infection suspected)")
        if labs and "temperature" not in vals: ms.append("Measured body temperature")
        if ev and labs == 0: ms.append("Blood cultures / source-directed testing if fever persists")
        systems.append({"system": "Systemic Infection / Inflammation marker", "confidence": conf(len(ev), labs), "evidence": ev, "missing_tests": ms})
        missing += ms

    # Glycemic
    ev = []
    if st.get("hba1c") in ("diabetes-range", "prediabetes-range"): ev.append(f"HbA1c {vals['hba1c']}% ({st['hba1c']})")
    if st.get("glucose") in ("diabetes-range", "prediabetes-range"): ev.append(f"Glucose {vals['glucose']} mg/dL ({st['glucose']})")
    if ev:
        ms = []
        if "hba1c" not in vals: ms.append("HbA1c")
        if "glucose" not in vals: ms.append("Fasting plasma glucose")
        if len(ev) == 1 and not ms: ms.append("Repeat fasting glucose / OGTT to confirm on a second test")
        systems.append({"system": "Diabetes / Prediabetes risk", "confidence": "High" if len(ev) == 2 else "Moderate", "evidence": ev, "missing_tests": ms})
        missing += ms

    # Cardiovascular
    ev = []
    if st.get("sbp") in ("elevated", "hypertensive-range"): ev.append(f"SBP {vals['sbp']} ({st['sbp']})")
    if st.get("dbp") in ("elevated", "hypertensive-range"): ev.append(f"DBP {vals['dbp']} ({st['dbp']})")
    if hr and hr > 100: ev.append(f"Heart rate {hr:.0f} BPM")
    if hr and hr < 50: ev.append(f"Bradycardia {hr:.0f} BPM")
    if ev:
        ms = ["Repeat BP on separate occasions"] if any("BP" in e for e in ev) else []
        if not car: ms.append("ECG recording")
        else: ms.append("12-lead ECG for rhythm confirmation")
        systems.append({"system": "Cardiovascular", "confidence": "Moderate" if len(ev) >= 2 else "Low", "evidence": ev, "missing_tests": ms})
        missing += ms

    # Oxygenation
    ev = []
    if st.get("spo2") in ("low", "critical"): ev.append(f"SpO2 {vals['spo2']}% ({st['spo2']})")
    if rresp and rresp > 20: ev.append(f"Respiratory rate {rresp:.1f}/min from signal")
    if ev:
        ms = ["Arterial blood gas", "Chest imaging"] if "spo2" in vals else ["Pulse oximetry (SpO2)"]
        systems.append({"system": "Respiratory / Oxygenation", "confidence": "Moderate" if len(ev) >= 2 or st.get("spo2") == "critical" else "Low", "evidence": ev, "missing_tests": ms})
        missing += ms

    # Research indicator: autonomic stress
    hits, avail, parts = 0, 0, {}
    for name, v, bad in (("rmssd_ms", rmssd, lambda x: x < 20), ("sdnn_ms", sdnn, lambda x: x < 50),
                         ("hr_bpm", hr, lambda x: x > 100), ("eeg_beta_alpha", ba, lambda x: x > 1.0)):
        if v is not None:
            avail += 1
            parts[name] = {"value": v, "flag": bool(bad(v))}
            hits += bool(bad(v))
    ind = {"autonomic_stress_index": hits / avail if avail else None, "components": parts,
           "note": "Research indicator only; heuristic thresholds, not a diagnostic test."}
    ims = []
    if rmssd is None: ims.append("ECG/PPG recording for HRV (SDNN/RMSSD)")
    if ba is None: ims.append("EEG recording for beta/alpha ratio")
    ind["missing_tests"] = ims
    missing += ims
    if not systems and not [f for f in flags if f["abnormal"]]:
        summary = "No measured value outside reference thresholds."
    else:
        summary = f"{sum(f['abnormal'] for f in flags)} measured value(s) flagged; {len(systems)} physiological system(s) with indicators."
    res = {"subject_id": t.subject_id, "measured_values": flags,
           "linked_signal_metrics": {"eeg": eeg, "cardio": car},
           "flagged_systems": systems, "research_risk_indicators": ind,
           "missing_tests_needed": sorted(set(missing)), "summary": summary,
           "disclaimer": "Decision-support for research; not a diagnosis."}
    res["run_id"] = save(t.subject_id, "triage", None, res)
    return res


# -------------------------------------------------------------------- ML
@app.post("/api/ml/train")
async def train(file: UploadFile = File(...), label_col: str = Form("label"), group_col: str = Form("subject_id"),
                n_estimators: int = Form(300), n_splits: int = Form(5)):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as e:
        raise HTTPException(422, f"Cannot parse CSV: {e}")
    for c in (label_col, group_col):
        if c not in df.columns:
            raise HTTPException(400, f"Column '{c}' not found. Columns: {list(df.columns)}")
    feats = [c for c in df.select_dtypes("number").columns if c not in (label_col, group_col)]
    if not feats:
        raise HTTPException(400, "No numeric feature columns")
    df = df.dropna(subset=feats + [label_col, group_col])
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].astype(str))
    X, g = df[feats].to_numpy(), df[group_col].astype(str).to_numpy()
    k = min(n_splits, len(set(g)))
    if k < 2 or len(le.classes_) < 2:
        raise HTTPException(400, "Need >=2 subjects and >=2 classes")
    pred, proba, folds = np.zeros(len(y), int), np.zeros((len(y), len(le.classes_))), []
    for i, (tr, te) in enumerate(GroupKFold(n_splits=k).split(X, y, g)):
        clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, class_weight="balanced", n_jobs=-1).fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
        proba[np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
        folds.append({"fold": i + 1, "test_subjects": int(len(set(g[te]))), "accuracy": float(accuracy_score(y[te], pred[te]))})
    avg = "binary" if len(le.classes_) == 2 else "macro"
    try:
        auc = float(roc_auc_score(y, proba[:, 1]) if avg == "binary" else roc_auc_score(y, proba, multi_class="ovr", labels=list(range(len(le.classes_)))))
    except ValueError:
        auc = None
    final = RandomForestClassifier(n_estimators=n_estimators, random_state=42, class_weight="balanced", n_jobs=-1).fit(X, y)
    res = {"n_samples": int(len(y)), "n_subjects": int(len(set(g))), "n_splits": k, "classes": le.classes_.tolist(),
           "accuracy": float(accuracy_score(y, pred)),
           "precision": float(precision_score(y, pred, average=avg, zero_division=0)),
           "recall": float(recall_score(y, pred, average=avg, zero_division=0)),
           "f1": float(f1_score(y, pred, average=avg, zero_division=0)), "roc_auc": auc,
           "confusion_matrix": confusion_matrix(y, pred, labels=list(range(len(le.classes_)))).tolist(),
           "folds": folds, "feature_importance": dict(sorted(zip(feats, map(float, final.feature_importances_)), key=lambda kv: -kv[1]))}
    res["run_id"] = save("ML", "ml", file.filename, res)
    return res


# --------------------------------------------------------- History/Report
@app.get("/api/history")
def history(subject_id: Optional[str] = None):
    c = db()
    q, a = "SELECT id,subject_id,kind,created,filename,metrics FROM runs", ()
    if subject_id:
        q, a = q + " WHERE subject_id=?", (subject_id,)
    rows = c.execute(q + " ORDER BY id DESC", a).fetchall()
    c.close()
    return [{**dict(r), "metrics": json.loads(r["metrics"])} for r in rows]


@app.get("/api/report")
def report(subject_id: Optional[str] = None, fmt: str = "json"):
    runs = history(subject_id)
    if fmt == "json":
        return {"generated": datetime.utcnow().isoformat() + "Z", "subject_id": subject_id, "runs": runs}
    md = [f"# NeuroSignal AI Research Report", f"Subject: {subject_id or 'ALL'}  ", f"Generated: {datetime.utcnow().isoformat()}Z", ""]
    for r in runs:
        md += [f"## Run {r['id']} - {r['kind'].upper()} ({r['subject_id']})", f"- Created: {r['created']}", f"- File: {r['filename'] or '-'}",
               "```json", json.dumps(r["metrics"], indent=2), "```", ""]
    return PlainTextResponse("\n".join(md), media_type="text/markdown")


from translational_ext import router as translational_router
app.include_router(translational_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

