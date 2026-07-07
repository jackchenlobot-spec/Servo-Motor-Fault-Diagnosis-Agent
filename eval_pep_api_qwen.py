"""PEP System-Level Evaluation with local Qwen2.5-7B via vLLM.

Compares Qwen2.5-7B against DeepSeek v4-pro baseline on CWRU bearing diagnosis.
Uses OpenAI-compatible /v1/chat/completions API.

Usage:
    python eval_pep_api_qwen.py
    python eval_pep_api_qwen.py --num-samples 30 --api-base http://localhost:8000/v1
"""

import os, sys, json, re, time, argparse
import numpy as np
import scipy.signal as signal
import torch
import requests

import config as cfg
from model import MSCNNLSTMAttention
from preprocess import segment_signal, FILE_MAP

# ── Bearing Physics ─────────────────────────────────────────────
FREQS = None
FAULT_TO_FREQ = None


def _compute_freqs():
    fr = cfg.RPM / 60.0
    bpfo = (cfg.n / 2) * fr * (1 - (cfg.d / cfg.D) * np.cos(np.deg2rad(cfg.phi)))
    bpfi = (cfg.n / 2) * fr * (1 + (cfg.d / cfg.D) * np.cos(np.deg2rad(cfg.phi)))
    bsf = (cfg.D / cfg.d) * fr * (1 - ((cfg.d / cfg.D) ** 2))
    ftf = 0.5 * fr * (1 - (cfg.d / cfg.D) * np.cos(np.deg2rad(cfg.phi)))
    return {"BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf, "fr": fr}


def extract_signal_features(raw_sig):
    rms = float(np.sqrt(np.mean(raw_sig ** 2)))
    peak = float(np.max(np.abs(raw_sig)))
    crest = float(peak / rms) if rms > 0 else 0.0
    kurt = float(np.mean((raw_sig - raw_sig.mean()) ** 4) /
                 (np.std(raw_sig) ** 4 + 1e-10))

    analytic = signal.hilbert(raw_sig)
    env = np.abs(analytic)
    env -= env.mean()
    mag = np.abs(np.fft.rfft(env))
    freqs = np.fft.rfftfreq(len(env), 1 / cfg.FS)

    mask = (freqs >= 10) & (freqs <= 500)
    peak_indices = np.argsort(mag[mask])[-5:][::-1]
    top_peaks = [(round(float(freqs[mask][i]), 1), round(float(mag[mask][i]), 2))
                 for i in peak_indices]

    raw_fft = np.abs(np.fft.rfft(raw_sig))
    raw_freqs = np.fft.rfftfreq(len(raw_sig), 1 / cfg.FS)
    mask2 = (raw_freqs >= 10) & (raw_freqs <= 2000)
    top_fft_idx = np.argsort(raw_fft[mask2])[-8:][::-1]
    top_fft_peaks = [(round(float(raw_freqs[mask2][i]), 1),
                      round(float(raw_fft[mask2][i]), 2))
                     for i in top_fft_idx]

    return {
        "rms": round(rms, 6), "peak": round(peak, 6),
        "crest_factor": round(crest, 3), "kurtosis": round(kurt, 3),
        "envelope_top5_peaks_hz": top_peaks,
        "spectrum_top8_peaks_hz": top_fft_peaks,
    }


def call_openai_api(messages, api_base, max_tokens=600, temperature=0.3):
    """Call OpenAI-compatible /v1/chat/completions (vLLM)."""
    url = f"{api_base}/chat/completions"
    body = {
        "model": "qwen2.5",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, json=body, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                return content, None
            err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        except Exception as e:
            err = str(e)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    return None, err


# ── Prompt builders (same as eval_pep_api.py) ────────────────────

def build_prompt_b(features):
    return f"""Diagnose this bearing fault from vibration features.

Signal (SKF 6205, 1772 RPM):
  RMS={features['rms']}, Peak={features['peak']},
  Crest Factor={features['crest_factor']}, Kurtosis={features['kurtosis']}
  Envelope peaks (Hz): {features['envelope_top5_peaks_hz']}
  FFT peaks (Hz): {features['spectrum_top8_peaks_hz']}

Fault classes: {cfg.CLASS_NAMES}
Reply in JSON: {{"fault_type": "<class>", "confidence": 0.XX, "reasoning": "<1 sentence>"}}"""


def build_prompt_c(features):
    return f"""Diagnose this bearing fault with physics reference.

SKF 6205 at 1772 RPM:
  BPFO={FREQS['BPFO']:.1f}Hz BPFI={FREQS['BPFI']:.1f}Hz BSF={FREQS['BSF']:.1f}Hz

Signal: RMS={features['rms']}, Peak={features['peak']},
  Crest={features['crest_factor']}, Kurtosis={features['kurtosis']}
  Envelope peaks (Hz): {features['envelope_top5_peaks_hz']}
  FFT peaks (Hz): {features['spectrum_top8_peaks_hz']}
Classes: {cfg.CLASS_NAMES}

Match observed peaks to bearing frequencies. Reply in JSON:
{{"fault_type": "<class>", "matched_frequency_hz": <freq>, "confidence": 0.XX, "reasoning": "<1 sentence>"}}"""


def build_prompt_d(features, perception_pred, perception_conf):
    return f"""You are the Evaluation Agent in a PEP bearing diagnostic system.

The neural perception layer (MSCNN-LSTM-Attention, 99.95% accuracy) diagnosed:
  Fault: {perception_pred} (confidence: {perception_conf:.2%})

Your role: provide a physics-grounded explanation. Trust the perception layer.

SKF 6205 at 1772 RPM:
  BPFO={FREQS['BPFO']:.1f}Hz(Outer) BPFI={FREQS['BPFI']:.1f}Hz(Inner)
  BSF={FREQS['BSF']:.1f}Hz(Ball) FTF={FREQS['FTF']:.1f}Hz fr={FREQS['fr']:.1f}Hz

Envelope peaks: {features['envelope_top5_peaks_hz']}
FFT peaks: {features['spectrum_top8_peaks_hz']}

Find supporting spectral evidence for the perceived fault (within +/-15%).
Do NOT override to Normal unless perception confidence <60% AND zero frequency matches.
Reply in compact JSON:
{{"fault_type": "<diagnosis>", "matched_frequency_hz": <expected_freq>, "observed_peak_hz": <closest_peak>, "confidence": 0.XX, "reasoning": "<1 sentence>"}}"""


# ── Parsing & Evaluation ─────────────────────────────────────────

def extract_json(text):
    if not text:
        return None
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def get_family(name):
    if not name:
        return 'Unknown'
    for fam in ['Ball', 'Inner', 'Outer', 'Normal']:
        if fam in name:
            return fam
    return 'Unknown'


def check_pcvr(predicted_fault, observed_peak, claimed_freq, features):
    pred_fam = get_family(predicted_fault)
    if pred_fam in ('Normal', 'Unknown'):
        return False, None

    expected_freq = FAULT_TO_FREQ.get(pred_fam)
    if not expected_freq:
        return True, "Unknown fault family"

    if observed_peak > 0:
        all_peaks = [p[0] for p in features["envelope_top5_peaks_hz"]]
        all_peaks += [p[0] for p in features["spectrum_top8_peaks_hz"]]
        closest = min(all_peaks, key=lambda x: abs(x - observed_peak))
        if abs(closest - observed_peak) / max(observed_peak, 1) > 0.10:
            return True, f"Hallucinated peak {observed_peak:.1f}Hz (nearest real: {closest:.1f}Hz)"

    if claimed_freq > 0:
        err = abs(claimed_freq - expected_freq) / expected_freq * 100
        if err > 15:
            return True, f"Wrong freq: claimed {claimed_freq:.1f}Hz, expected {expected_freq:.1f}Hz for {pred_fam}"

    return False, None


def main():
    global FREQS, FAULT_TO_FREQ
    FREQS = _compute_freqs()
    FAULT_TO_FREQ = {"Ball": FREQS["BSF"], "Inner": FREQS["BPFI"],
                      "Outer": FREQS["BPFO"]}

    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--api-base", default="http://localhost:8000/v1",
                        help="vLLM OpenAI-compatible API base URL")
    parser.add_argument("--model-name", default="qwen2.5",
                        help="Model name registered in vLLM")
    args = parser.parse_args()

    print(f"API: {args.api_base}, Model: {args.model_name}")

    # Load data and model
    data = np.load(os.path.join(cfg.DATA_DIR, "cwru_processed.npz"))
    X_test, y_test = data["X_test"], data["y_test"]

    ckpt_path = os.path.join(cfg.CHECKPOINT_DIR, "mscnn_lstm_attn_best.pth")
    model = MSCNNLSTMAttention(
        num_classes=cfg.NUM_CLASSES, base_filters=cfg.BASE_FILTERS,
        lstm_hidden=cfg.LSTM_HIDDEN, lstm_layers=cfg.LSTM_LAYERS,
        bidirectional=cfg.BIDIRECTIONAL)

    # Remap state dict from older model naming (conv3/conv5/conv7, attention)
    # to current naming (branches[0/1/2], attn)
    raw_state = torch.load(ckpt_path, map_location="cpu")
    remapped = {}
    for k, v in raw_state.items():
        k = k.replace("mscnn.conv3.", "mscnn.branches.0.")
        k = k.replace("mscnn.conv5.", "mscnn.branches.1.")
        k = k.replace("mscnn.conv7.", "mscnn.branches.2.")
        k = k.replace("attention.", "attn.")
        remapped[k] = v
    model.load_state_dict(remapped)
    model.eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(X_test))
        probs = torch.softmax(logits, dim=1)
        y_pred = logits.argmax(1).numpy()
        confidence = probs.max(1).values.numpy()

    # Raw segments for feature extraction
    raw_dir = os.path.join(cfg.DATA_DIR, "raw")
    import scipy.io as sio
    all_raw, all_labels_raw = [], []
    for fname, (label_idx, _) in FILE_MAP.items():
        mat = sio.loadmat(os.path.join(raw_dir, fname))
        de_key = [k for k in mat.keys() if k.endswith("_DE_time")][0]
        sig = mat[de_key].flatten()
        segs = segment_signal(sig, cfg.WINDOW_SIZE, cfg.STRIDE)
        all_raw.append(segs)
        all_labels_raw.append(np.full(len(segs), label_idx))

    X_raw_all = np.concatenate(all_raw)
    y_raw_all = np.concatenate(all_labels_raw)
    from sklearn.model_selection import train_test_split
    _, X_raw_temp, _, y_raw_temp = train_test_split(
        X_raw_all, y_raw_all, test_size=0.4, stratify=y_raw_all,
        random_state=cfg.RANDOM_SEED)
    _, X_raw_test, _, _ = train_test_split(
        X_raw_temp, y_raw_temp, test_size=0.5, stratify=y_raw_temp,
        random_state=cfg.RANDOM_SEED)

    # Select evaluation samples (same indices as DeepSeek run for fair comparison)
    errors = np.where(y_pred != y_test)[0]
    low_conf = np.where(confidence < 0.95)[0]
    low_conf = low_conf[~np.isin(low_conf, errors)]
    eval_indices = list(errors) + list(low_conf)
    rng = np.random.RandomState(cfg.RANDOM_SEED)
    high_conf = np.where(confidence >= 0.95)[0]
    for cls in range(10):
        cls_samples = high_conf[y_test[high_conf] == cls]
        if len(cls_samples) > 0:
            n_pick = min(max(1, args.num_samples // 10 // 2), len(cls_samples))
            eval_indices.extend(rng.choice(cls_samples, n_pick, replace=False))
    eval_indices = sorted(set(eval_indices))[:args.num_samples]

    print(f"Evaluating {len(eval_indices)} samples...")

    all_results = {}

    for model_key, build_fn, model_type in [
        ("Model_B", build_prompt_b, "PureLLM"),
        ("Model_C", build_prompt_c, "RAG"),
        ("Model_D", build_prompt_d, "PEP"),
    ]:
        print(f"\n--- {model_key} ({model_type}) ---")
        model_results = []

        for idx in eval_indices:
            raw_sig = X_raw_test[idx].flatten()
            yt = y_test[idx]
            gt_name = cfg.CLASS_NAMES[int(yt)]
            features = extract_signal_features(raw_sig)

            if model_type == "PEP":
                pred_name = cfg.CLASS_NAMES[int(y_pred[idx])]
                pred_conf = float(confidence[idx])
                prompt = build_fn(features, pred_name, pred_conf)
            else:
                prompt = build_fn(features)

            max_tok = 1000 if model_type == "PEP" else 600
            resp_text, error = call_openai_api(
                [{"role": "user", "content": prompt}],
                args.api_base, max_tokens=max_tok)

            if error:
                model_results.append({"sample": int(idx), "ground_truth": gt_name,
                                      "api_error": True, "error_msg": str(error)})
                print(f"  [{idx}] {gt_name}: API ERROR - {str(error)[:100]}")
                continue

            parsed = extract_json(resp_text)
            if not parsed:
                model_results.append({"sample": int(idx), "ground_truth": gt_name,
                                      "parse_error": True, "raw": resp_text[:300]})
                print(f"  [{idx}] {gt_name}: PARSE ERROR - {resp_text[:100]}")
                continue

            predicted = str(parsed.get("fault_type", "?"))
            obs_peak = float(parsed.get("observed_peak_hz", 0) or 0)
            claimed = float(parsed.get("matched_frequency_hz", 0) or 0)

            pcvr, pcvr_reason = check_pcvr(predicted, obs_peak, claimed, features)
            pred_fam = get_family(predicted)
            gt_fam = get_family(gt_name)

            fam_ok = pred_fam == gt_fam
            sev_ok = predicted == gt_name

            print(f"  [{idx}] GT={gt_name} -> {predicted} | "
                  f"{'PCVR!' if pcvr else 'OK'} | Fam={'OK' if fam_ok else 'WRONG'}")

            model_results.append({
                "sample": int(idx), "ground_truth": gt_name,
                "predicted": predicted,
                "pcvr_llm_hallucination": pcvr,
                "pcvr_reason": pcvr_reason,
                "ceea_family_correct": fam_ok,
                "ceea_severity_correct": sev_ok,
                "confidence": float(parsed.get("confidence", 0)),
                "reasoning": str(parsed.get("reasoning", ""))[:200],
            })

            time.sleep(0.1)

        # Compute metrics
        valid = [r for r in model_results
                 if not r.get("api_error") and not r.get("parse_error")]
        n = len(valid)

        pcvr_count = 0
        for r in valid:
            pred_fam = get_family(r.get("predicted", "?"))
            gt_fam = get_family(r["ground_truth"])
            if pred_fam == 'Unknown':
                pcvr_count += 1
            elif pred_fam == 'Normal' and gt_fam != 'Normal':
                pcvr_count += 1
            elif pred_fam != 'Normal' and gt_fam == 'Normal':
                pcvr_count += 1
            elif pred_fam != gt_fam and pred_fam != 'Normal' and gt_fam != 'Normal':
                pcvr_count += 1

        ceea_fam = sum(1 for r in valid if get_family(r.get("predicted", "?"))
                       == get_family(r["ground_truth"])) / n if n > 0 else 0
        ceea_sev = sum(1 for r in valid if r.get("predicted", "?")
                       == r["ground_truth"]) / n if n > 0 else 0

        pcvr_val = pcvr_count / n if n > 0 else 0
        print(f"  CEEA-Family: {ceea_fam:.1%}  CEEA-Severity: {ceea_sev:.1%}  "
              f"PCVR: {pcvr_val:.1%} ({pcvr_count}/{n})  Parse-OK: {n}/{len(model_results)}")

        all_results[model_key] = {
            "ceea_family_pct": round(ceea_fam * 100, 1),
            "ceea_severity_pct": round(ceea_sev * 100, 1),
            "pcvr_pct": round(pcvr_val * 100, 1),
            "num_violations": pcvr_count, "num_valid": n,
        }

    # Print comparison
    print(f"\n{'='*70}")
    print(f"{'Model':<20} {'DeepSeek-v4-pro':>25} {'Qwen2.5-7B':>25}")
    print(f"{'':<20} {'CEEA-Fam CEEA-Sev  PCVR':>25} {'CEEA-Fam CEEA-Sev  PCVR':>25}")
    print(f"{'-'*70}")

    ds_results = {
        "Model_B": (20.0, 20.0, 80.0),
        "Model_C": (53.3, 50.0, 46.7),
        "Model_D": (96.7, 96.7, 3.3),
    }

    for mk in ["Model_B", "Model_C", "Model_D"]:
        ds = ds_results.get(mk, ("-", "-", "-"))
        qw = all_results.get(mk, {})
        if qw:
            print(f"{mk:<20} {ds[0]:>6.1f}% {ds[1]:>6.1f}% {ds[2]:>6.1f}%   "
                  f"{qw['ceea_family_pct']:>6.1f}% {qw['ceea_severity_pct']:>6.1f}% {qw['pcvr_pct']:>6.1f}%")
        else:
            print(f"{mk:<20} {ds[0]:>6.1f}% {ds[1]:>6.1f}% {ds[2]:>6.1f}%   {'N/A':>6}")

    # Save
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    out = {
        "model": "Qwen2.5-7B-Instruct",
        "api_base": args.api_base,
        "num_samples": len(eval_indices),
        "deepseek_baseline": {
            "Model_B": {"ceea_family": "20.0%", "ceea_severity": "20.0%", "pcvr": "80.0%"},
            "Model_C": {"ceea_family": "53.3%", "ceea_severity": "50.0%", "pcvr": "46.7%"},
            "Model_D": {"ceea_family": "96.7%", "ceea_severity": "96.7%", "pcvr": "3.3%"},
        },
        "qwen_results": all_results,
    }
    out_path = os.path.join(cfg.RESULTS_DIR, "pep_system_results_qwen.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
