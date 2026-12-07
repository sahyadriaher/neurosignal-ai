import asyncio, io, json, os, sqlite3, tempfile
from datetime import datetime
import mne, numpy as np, pandas as pd, scipy.signal as sig, scipy.stats as stats, wfdb
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

router = APIRouter()
DB = os.path.join(os.path.dirname(__file__), "neurosignal.db")
LOINC_MAP = {
    "glucose": ("2339-0", "Glucose [Mass/volume] in Blood", "mg/dL"),
    "hba1c": ("4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", "%"),
    "temperature": ("8310-5", "Body temperature", "Cel"),
    "sbp": ("8480-6", "Systolic blood pressure", "mm[Hg]"),
    "dbp": ("8462-4", "Diastolic blood pressure", "mm[Hg]"),
    "spo2": ("59408-5", "Oxygen saturation in Arterial blood by Pulse oximetry", "%"),
    "wbc": ("6690-2", "Leukocytes [#/volume] in Blood", "10*3/uL"),
    "crp": ("1988-5", "C reactive protein [Mass/volume] in Serum or Plasma", "mg/L"),
}

@router.websocket("/ws/stream")
async def stream_signals(ws: WebSocket):
    await ws.accept()
    try:
        cfg = await ws.receive_json()
        mode = cfg.get("mode", "replay_eeg")
        source_path = cfg.get("file_path", "").strip()
        speed = float(cfg.get("speed", 1.0))
        if not source_path or not os.path.exists(source_path):
            ud = os.path.expanduser("~")
            cands = [os.path.join(ud, d, "chb01_03.edf" if mode == "replay_eeg" else "100.hea") for d in ("Downloads", "Desktop")]
            source_path = next((p for p in cands if os.path.exists(p)), "")
        if not source_path:
            await ws.send_json({"error": "Place chb01_03.edf or 100.hea in Downloads (or enter full path)."})
            await ws.close()
            return
        if source_path.lower().endswith((".edf", ".bdf")):
            raw = mne.io.read_raw_bdf(source_path, preload=False) if source_path.lower().endswith(".bdf") else mne.io.read_raw_edf(source_path, preload=False)
            picks = mne.pick_types(raw.info, eeg=True)
            if len(picks): raw.pick(picks)
            fs, ch_name = float(raw.info["sfreq"]), raw.ch_names[0]
            s0 = min(float(cfg.get("start_sec", 2990.0 if "chb01_03" in source_path else 0.0)), max(0.0, raw.times[-1] - 60.0))
            seg = raw.copy().crop(s0, min(raw.times[-1], s0 + 120.0)).load_data()
            seg.filter(1.0, 45.0, verbose=False)
            data, is_ecg = seg.get_data()[0] * 1e6, False
        else:
            stem = source_path[:-4] if source_path.lower().endswith((".hea", ".dat")) else source_path
            rec = wfdb.rdrecord(stem, sampto=360 * 120)
            fs, ch_name = float(rec.fs), rec.sig_name[0]
            b, a = sig.butter(2, 0.5 / (fs / 2), btype="high")
            data, is_ecg = sig.filtfilt(b, a, rec.p_signal[:, 0]), True
        step, win = int(fs * 0.5), int(fs * 2.0)
        for pos in range(0, len(data) - win, step):
            chunk, t_vec = data[pos:pos + win], (pos + np.arange(win)) / fs
            ptp = float(np.ptp(chunk))
            if is_ecg:
                pks, _ = sig.find_peaks(chunk, distance=int(0.3 * fs), prominence=0.4 * np.std(chunk))
                peak_t, sqi, art = (t_vec[pks]).tolist(), (98.0 if len(pks) >= 1 else 45.0), bool(len(pks) < 1)
            else:
                peak_t, art = [], bool(ptp > 150.0)
                sqi = max(0.0, min(100.0, 100.0 - max(0.0, (ptp - 150.0) * 0.15)))
            await ws.send_json({"channel": ch_name, "fs": fs, "t_start": round(pos / fs, 2), "time": np.round(t_vec, 3).tolist(), "values": np.round(chunk, 2).tolist(), "sqi": round(sqi, 1), "artifact": art, "peaks": peak_t})
            await asyncio.sleep(max(0.1, 0.5 / max(0.25, speed)))
        await ws.send_json({"done": True})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try: await ws.send_json({"error": str(e)})
        except Exception: pass

@router.post("/api/sqi/eeg")
async def analyze_sqi_ica(file: UploadFile = File(...), start: float = Form(0.0), duration: float = Form(30.0), notch: float = Form(60.0), run_ica: bool = Form(True)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in (".edf", ".bdf"): raise HTTPException(400, "Upload a .edf or .bdf file")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rec" + ext)
        with open(p, "wb") as fh: fh.write(await file.read())
        raw = mne.io.read_raw_bdf(p, preload=True) if ext == ".bdf" else mne.io.read_raw_edf(p, preload=True)
        picks = mne.pick_types(raw.info, eeg=True)
        if len(picks): raw.pick(picks)
        fs = float(raw.info["sfreq"])
        start = float(min(max(start, 0.0), max(raw.times[-1] - 1.0, 0.0)))
        raw.crop(start, min(start + duration, raw.times[-1]))
        filt = raw.copy().filter(1.0, min(45.0, fs / 2 - 1), verbose=False)
        X = filt.get_data() * 1e6
        channel_sqi = []
        for idx, ch in enumerate(filt.ch_names):
            sig_uV = X[idx]
            std_val, ptp_val, kurt = float(np.std(sig_uV)), float(np.ptp(sig_uV)), float(abs(stats.kurtosis(sig_uV)))
            f, P = sig.welch(sig_uV, fs, nperseg=int(min(len(sig_uV), 2 * fs)))
            line_ratio = float(np.sum(P[(f >= notch - 2) & (f <= notch + 2)])) / (float(np.sum(P[(f >= 1) & (f <= 45)])) + 1e-9)
            score, issues = 100.0, []
            if std_val < 1.0: score -= 50.0; issues.append("Flatline / detached lead")
            if ptp_val > 250.0: score -= 25.0; issues.append(f"Clipping ({ptp_val:.0f} uV)")
            if line_ratio > 0.25: score -= 20.0; issues.append(f"High {notch:.0f}Hz line noise")
            if kurt > 8.0: score -= 15.0; issues.append(f"Blink/spike kurtosis ({kurt:.1f})")
            score = max(0.0, min(100.0, score))
            channel_sqi.append({"channel": ch, "sqi_pct": round(score, 1), "std_uV": round(std_val, 2), "ptp_uV": round(ptp_val, 1), "line_noise_pct": round(line_ratio * 100, 1), "kurtosis": round(kurt, 2), "status": "Pass" if score >= 60 else "Blocked", "issues": issues or ["Clean signal"]})
        mean_sqi = round(float(np.mean([c["sqi_pct"] for c in channel_sqi])), 1)
        ica_info, before_ch0, after_ch0 = {"applied": False, "excluded_components": []}, X[0].copy(), X[0].copy()
        if run_ica and len(filt.ch_names) >= 4:
            try:
                n_comp = min(8, len(filt.ch_names) - 1)
                ica = mne.preprocessing.ICA(n_components=n_comp, random_state=42, max_iter=200, verbose=False)
                ica.fit(filt, verbose=False)
                bad_ics = [i for i, k in enumerate([float(abs(stats.kurtosis(s))) for s in ica.get_sources(filt).get_data()]) if k > 6.0][:2]
                ica.exclude = bad_ics
                after_ch0 = ica.apply(filt.copy(), verbose=False).get_data()[0] * 1e6
                ica_info = {"applied": True, "n_components": n_comp, "excluded_components": bad_ics}
            except Exception as e:
                ica_info = {"applied": False, "error": str(e)}
        step = max(1, len(before_ch0) // 1500)
        return {"filename": file.filename, "mean_sqi_pct": mean_sqi, "clinical_gate": "PASS - Safe for Triage/ML" if mean_sqi >= 60 else "BLOCKED - Low SQI (<60%)", "channel_sqi": channel_sqi, "ica": ica_info, "channel": filt.ch_names[0], "time": (np.arange(0, len(before_ch0), step) / fs).tolist(), "before_ica": np.round(before_ch0[::step], 2).tolist(), "after_ica": np.round(after_ch0[::step], 2).tolist()}

@router.get("/api/export/fhir")
def export_fhir_bundle(subject_id: str = "S001"):
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    row = c.execute("SELECT * FROM runs WHERE subject_id=? AND kind='triage' ORDER BY id DESC LIMIT 1", (subject_id,)).fetchone(); c.close()
    if not row: raise HTTPException(404, f"No saved Triage run found for Subject '{subject_id}'.")
    triage_data = json.loads(row["metrics"])
    entries = [{"resource": {"resourceType": "Patient", "id": subject_id, "identifier": [{"system": "urn:neurosignal-ai:research-subject", "value": subject_id}]}}]
    for idx, mv in enumerate(triage_data.get("measured_values", [])):
        code, disp, ucum = LOINC_MAP.get(mv["marker"], ("unknown", mv["marker"], mv["unit"]))
        entries.append({"resource": {"resourceType": "Observation", "id": f"obs-{subject_id}-{idx+1}", "status": "final", "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": disp}]}, "subject": {"reference": f"Patient/{subject_id}"}, "effectiveDateTime": row["created"], "valueQuantity": {"value": mv["value"], "unit": ucum, "system": "http://unitsofmeasure.org"}, "interpretation": [{"text": mv["status"]}]}})
    return Response(content=json.dumps({"resourceType": "Bundle", "type": "collection", "timestamp": datetime.utcnow().isoformat() + "Z", "entry": entries}, indent=2), media_type="application/fhir+json", headers={"Content-Disposition": f'attachment; filename="neurosignal_{subject_id}_fhir_bundle.json"'})

@router.get("/api/export/edfplus")
def export_edfplus_annotations(subject_id: str = "S001"):
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    runs = c.execute("SELECT * FROM runs WHERE subject_id=? ORDER BY id ASC", (subject_id,)).fetchall(); c.close()
    if not runs: raise HTTPException(404, f"No saved runs found for Subject '{subject_id}'.")
    tal_rows = ["onset_s,duration_s,annotation_label,modality,source_file"]
    for r in runs:
        m = json.loads(r["metrics"])
        if r["kind"] == "eeg":
            ba = m.get("beta_alpha_ratio") or 0.0
            tal_rows.append(f"{m.get('window_start_s', 0.0)},{m.get('duration_s', 30.0):.1f},EEG_BetaAlpha_{ba:.2f},EEG,{r['filename'] or 'rec.edf'}")
        elif r["kind"] == "cardio":
            tal_rows.append(f"0.0,{m.get('duration_s', 0):.1f},ECG_Peaks_{m.get('n_peaks', 0)}_HR_{m.get('hr_bpm') or 0:.1f}BPM,ECG,{r['filename'] or 'rec.dat'}")
    return Response(content="\n".join(tal_rows), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="neurosignal_{subject_id}_edfplus_annotations.csv"'})

@router.post("/api/ml/calibrated")
async def train_calibrated_uncertainty(file: UploadFile = File(...), label_col: str = Form("label"), group_col: str = Form("subject_id"), n_splits: int = Form(5)):
    df = pd.read_csv(io.BytesIO(await file.read()))
    if label_col not in df or group_col not in df: raise HTTPException(400, f"CSV must contain '{label_col}' and '{group_col}'")
    y_raw, groups = df[label_col], df[group_col].astype(str)
    classes = sorted(y_raw.unique().tolist())
    if len(classes) != 2: raise HTTPException(400, "Requires binary (2-class) label column.")
    y = y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = df.drop(columns=[label_col, group_col]).select_dtypes("number")
    k = min(n_splits, groups.nunique())
    if k < 2: raise HTTPException(400, "Need >=2 unique subjects.")
    cal = CalibratedClassifierCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")), method="sigmoid", cv=3)
    oof_prob, oof_drift = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        cal.fit(X.iloc[tr], y[tr])
        oof_prob[te] = cal.predict_proba(X.iloc[te])[:, 1]
        mu, sd = X.iloc[tr].mean(), X.iloc[tr].std().replace(0, 1.0)
        oof_drift[te] = ((X.iloc[te] - mu) / sd).abs().max(axis=1).to_numpy()
    preds = []
    for idx in range(len(y)):
        p, z = float(oof_prob[idx]), float(oof_drift[idx])
        unc, ood = (0.40 <= p <= 0.60), (z > 3.0)
        preds.append({"subject_id": str(groups.iloc[idx]), "true_label": str(classes[y[idx]]), "calibrated_prob": round(p, 3), "confidence_pct": round(abs(p - 0.5) * 200, 1), "max_feature_z_drift": round(z, 2), "ood_drift_flag": ood, "abstention_flag": unc or ood, "clinical_action": "Defer to Clinician" if (unc or ood) else f"Class {classes[int(p > 0.5)]} (Confident)"})
    return {"n_samples": len(y), "n_subjects": int(groups.nunique()), "deferred_to_clinician": sum(x["abstention_flag"] for x in preds), "ood_drift_detected": sum(x["ood_drift_flag"] for x in preds), "predictions": preds}

@router.get("/api/export/medical-summary")
def export_medical_summary(subject_id: str = "S001"):
    from fastapi.responses import HTMLResponse
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    triage_row = c.execute("SELECT * FROM runs WHERE subject_id=? AND kind='triage' ORDER BY id DESC LIMIT 1", (subject_id,)).fetchone()
    eeg_row = c.execute("SELECT * FROM runs WHERE subject_id=? AND kind='eeg' ORDER BY id DESC LIMIT 1", (subject_id,)).fetchone()
    cardio_row = c.execute("SELECT * FROM runs WHERE subject_id=? AND kind='cardio' ORDER BY id DESC LIMIT 1", (subject_id,)).fetchone()
    c.close()

    triage = json.loads(triage_row["metrics"]) if triage_row else {}
    eeg = json.loads(eeg_row["metrics"]) if eeg_row else {}
    cardio = json.loads(cardio_row["metrics"]) if cardio_row else {}

    lab_rows = ""
    for mv in triage.get("measured_values", []):
        code, disp, ucum = LOINC_MAP.get(mv["marker"], ("-", mv["marker"].upper(), mv["unit"]))
        badge = f"<span style='color:#b91c1c;font-weight:bold'>{mv['status'].upper()}</span>" if mv["abnormal"] else "<span style='color:#15803d'>NORMAL</span>"
        lab_rows += f"<tr><td><b>{disp}</b><br><small style='color:#64748b'>LOINC: {code}</small></td><td><b>{mv['value']} {mv['unit']}</b></td><td>{mv['reference']}</td><td>{badge}</td></tr>"
    if not lab_rows:
        lab_rows = "<tr><td colspan='4'>No clinical laboratory panel recorded for this subject yet.</td></tr>"

    sys_html = "".join(f"<li><b>{s['system']}</b> (Confidence: {s['confidence']}) — {', '.join(s['evidence'])}</li>" for s in triage.get("flagged_systems", [])) or "<li>No acute clinical system alerts flagged.</li>"
    miss_html = "".join(f"<li>{m}</li>" for m in triage.get("missing_tests_needed", [])) or "<li>None</li>"

    eeg_html = f"Recording: <b>{eeg_row['filename']}</b> | Sampling: <b>{eeg.get('sfreq','-')} Hz</b> | Window: <b>{eeg.get('duration_s','-')} s</b> | Beta/Alpha Ratio: <b>{round(eeg.get('beta_alpha_ratio',0), 3)}</b> | Artifacts: <b>{round(eeg.get('artifact_pct',0), 1)}%</b>" if eeg_row else "No EEG recording analyzed."
    ecg_html = f"Recording: <b>{cardio_row['filename']}</b> ({cardio.get('channel','-')}) | Heart Rate: <b>{round(cardio.get('hr_bpm',0), 1)} BPM</b> | HRV SDNN: <b>{round(cardio.get('sdnn_ms',0), 1)} ms</b> | RMSSD: <b>{round(cardio.get('rmssd_ms',0), 1)} ms</b> | Resp Rate: <b>{round(cardio.get('resp_rate_bpm',0), 1)} breaths/min</b>" if cardio_row else "No ECG/Cardio recording analyzed."

    html = f"""<!DOCTYPE html><html><head><title>Clinical Research Summary - {subject_id}</title>
    <style>
      body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 32px; color: #0f172a; line-height: 1.5; }}
      .hdr {{ border-bottom: 2px solid #0284c7; padding-bottom: 12px; margin-bottom: 20px; display: flex; justify-content: space-between; }}
      h1 {{ margin: 0; font-size: 20px; color: #0369a1; }}
      h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: 0.05em; color: #0369a1; border-bottom: 1px solid #e2e8f0; padding-bottom: 4px; margin-top: 22px; }}
      table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
      th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
      th {{ background: #f1f5f9; color: #334155; }}
      .box {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px; font-size: 13px; }}
      .warn {{ margin-top: 24px; padding: 10px; background: #fefce8; border: 1px solid #fde047; font-size: 12px; color: #854d0e; }}
    </style></head><body>
      <div class="hdr">
        <div><h1>NEUROSIGNAL AI — MULTIMODAL CLINICAL RESEARCH REPORT</h1><div style="font-size:12px;color:#475569">Human Body Intelligence & Translational Signal Analysis</div></div>
        <div style="text-align:right;font-size:12px"><b>Subject ID:</b> {subject_id}<br><b>Generated (UTC):</b> {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}Z</div>
      </div>
      <h2>1. Physiological Signal Findings (EEG & Cardiorespiratory)</h2>
      <div class="box">
        <div><b>Neurophysiology (EEG):</b> {eeg_html}</div>
        <div style="margin-top:6px"><b>Cardiorespiratory (ECG/PPG):</b> {ecg_html}</div>
      </div>
      <h2>2. Clinical Laboratory & Vital Signs Panel (LOINC Standardized)</h2>
      <table><thead><tr><th>Clinical Parameter (LOINC)</th><th>Measured Result</th><th>Reference Range</th><th>Clinical Status</th></tr></thead><tbody>{lab_rows}</tbody></table>
      <h2>3. Multimodal System Assessment & Recommended Follow-Up Tests</h2>
      <div class="box">
        <b>Flagged Physiological Systems:</b><ul>{sys_html}</ul>
        <b>Confirmatory Clinical Tests Recommended:</b><ul>{miss_html}</ul>
      </div>
      <div class="warn"><b>Scientific & Clinical Notice:</b> This report is generated by an academic biomedical research platform (NeuroSignal AI) for research decision-support only. It is not a certified medical diagnosis and must be reviewed by a qualified physician.</div>
    </body></html>"""
    return HTMLResponse(html)
