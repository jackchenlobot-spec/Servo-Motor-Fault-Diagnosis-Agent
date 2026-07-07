"""Evaluate fine-tuned Qwen2.5-7B on spindle expert diagnosis task.

Tests whether the fine-tuned model correctly extracts fault diagnosis from
sensor data + neural network prediction, matching the PEP Evaluation Agent role.

Usage:
    python eval_spindle_qwen.py
    python eval_spindle_qwen.py --num-samples 30 --api-base http://localhost:8000/v1
"""

import json, re, time, argparse, os, sys
from collections import Counter
import requests


def call_qwen(messages, api_base, max_tokens=400, temperature=0.3):
    url = f"{api_base}/chat/completions"
    body = {
        "model": "qwen2.5-spindle",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    for attempt in range(3):
        try:
            resp = requests.post(url, json=body, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"], None
            err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        except Exception as e:
            err = str(e)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    return None, err


def extract_diagnosis(text):
    """Extract 【专家判定】 from model output."""
    if not text:
        return None, None
    # Try to find structured format
    for tag in ["【专家判定】:", "【专家判定】:", "【专家判定】"]:
        if tag in text:
            parts = text.split(tag, 1)
            if len(parts) > 1:
                diag_text = parts[1].split("\n")[0].strip()
                return diag_text, classify_diagnosis(diag_text)
    # Fallback: first sentence
    first_line = text.strip().split("\n")[0]
    return first_line[:80], classify_diagnosis(first_line)


def classify_diagnosis(diag):
    """Classify diagnosis into canonical fault categories."""
    if not diag:
        return "Unknown"
    d = diag.strip()

    if "正常" in d and ("虚警" in d or "控制层" in d or "未见异常" in d):
        return "Normal_VirtualAlarm"
    if "健康" in d or ("正常" in d and "ISO" in d):
        return "Normal_Healthy"
    if "正常" in d:
        return "Normal_Unspecified"

    # Composite faults
    if "复合" in d or "伴随" in d:
        # Extract primary fault
        if "主因为" in d:
            cause = d.split("主因为")[1].split("，")[0].split("。")[0].strip()
        elif "主因" in d:
            cause = d.split("主因")[1].split("，")[0].split("。")[0].strip()
        else:
            cause = d
        return f"Composite_{classify_single(cause)}"

    return classify_single(d)


def classify_single(diag):
    """Classify a single fault type."""
    d = diag.strip()
    if "轴承内圈" in d or "内圈" in d:
        return "Bearing_Inner"
    if "轴承外圈" in d or "外圈" in d:
        return "Bearing_Outer"
    if "匝间短路" in d or "短路" in d:
        return "ShortCircuit"
    if "转子断条" in d or "断条" in d:
        return "BrokenRotorBar"
    if "偏心" in d:
        return "Eccentricity"
    if "正常" in d or "健康" in d or "虚警" in d:
        return "Normal"
    return "Unknown"


def classify_gt(output_text):
    """Classify ground truth output into canonical categories."""
    return classify_diagnosis(output_text)


def match_category(pred_cat, gt_cat):
    """Check if predicted category matches ground truth."""
    if not pred_cat or not gt_cat:
        return False, "empty"

    # Exact match
    if pred_cat == gt_cat:
        return True, "exact"

    # Normal variants
    normal_cats = {"Normal_VirtualAlarm", "Normal_Healthy", "Normal_Unspecified", "Normal"}
    if pred_cat in normal_cats and gt_cat in normal_cats:
        return True, "normal_match"

    # Composite: check primary fault matches
    if pred_cat.startswith("Composite_") and gt_cat.startswith("Composite_"):
        pred_primary = pred_cat.split("_", 1)[1]
        gt_primary = gt_cat.split("_", 1)[1]
        if pred_primary == gt_primary:
            return True, "composite_primary_match"
        return False, f"composite_mismatch: {pred_primary} vs {gt_primary}"

    # Single fault
    if pred_cat == gt_cat:
        return True, "single_match"

    return False, f"mismatch: {pred_cat} vs {gt_cat}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=30)
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--data-path", default="E:/Motor_Fault_Diagnosis_APP-1.1.3/Motor_Fault_Diagnosis_APP-1.1.3/spindle_expert_train_data.jsonl")
    args = parser.parse_args()

    # Load data
    with open(args.data_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(samples)} spindle expert samples")

    # Use last N samples as test (assuming fine-tuning used earlier samples)
    test_samples = samples[-args.num_samples:]
    print(f"Testing on last {len(test_samples)} samples")

    # Test vLLM connectivity
    try:
        r = requests.get(f"{args.api_base.replace('/v1','')}/health", timeout=5)
        print(f"vLLM health: {r.status_code}")
    except Exception as e:
        print(f"vLLM unreachable: {e}")
        sys.exit(1)

    results = []
    correct = 0
    total = 0

    for i, sample in enumerate(test_samples):
        # Handle both formats: chat messages and raw instruction/input/output
        if "messages" in sample:
            msgs = sample["messages"]
            system_msg = next((m["content"] for m in msgs if m["role"] == "system"), "")
            user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
            gt_output = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
            inp = user_msg
            instruction = system_msg
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
        else:
            instruction = sample["instruction"]
            inp = sample["input"]
            gt_output = sample["output"]
            messages = [
                {"role": "system", "content": instruction},
                {"role": "user", "content": inp},
            ]

        resp_text, error = call_qwen(messages, args.api_base)

        if error:
            print(f"  [{i}] API ERROR: {error[:100]}")
            results.append({"error": str(error)})
            continue

        gt_cat = classify_gt(gt_output)
        pred_diag, pred_cat = extract_diagnosis(resp_text)
        ok, reason = match_category(pred_cat, gt_cat)

        total += 1
        if ok:
            correct += 1

        # Extract neural network prediction from input
        nn_pred = "?"
        if "神经网络判定:" in inp:
            nn_pred = inp.split("神经网络判定:")[1].split("\n")[0].split(",")[0].strip()
        elif "神经网络检测到复合特征:" in inp:
            nn_pred = inp.split("神经网络检测到复合特征:")[1].split("\n")[0].strip()

        status = "OK" if ok else f"WRONG ({reason[:50]})"
        print(f"  [{i}] NN={nn_pred[:25]} | Pred={pred_cat or '?'[:30]} | GT={gt_cat[:30]} | {status}")

        results.append({
            "nn_prediction": nn_pred,
            "predicted_category": pred_cat,
            "ground_truth_category": gt_cat,
            "correct": ok,
            "reason": reason,
            "raw_diagnosis": str(pred_diag)[:150],
            "raw_response": str(resp_text)[:300],
        })

        time.sleep(0.1)

    # Metrics
    acc = correct / total * 100 if total > 0 else 0
    print(f"\n{'='*60}")
    print(f"Accuracy (category match): {correct}/{total} = {acc:.1f}%")

    # Breakdown by fault type
    print(f"\n--- By Fault Category ---")
    cat_correct = Counter()
    cat_total = Counter()
    for r in results:
        if "error" not in r:
            cat_total[r["ground_truth_category"]] += 1
            if r["correct"]:
                cat_correct[r["ground_truth_category"]] += 1

    for cat in sorted(cat_total.keys()):
        c = cat_correct[cat]
        t = cat_total[cat]
        print(f"  {cat:<35} {c}/{t} = {c/t*100:.0f}%")

    # Key question: does the model trust the neural network prediction?
    print(f"\n--- Trust Analysis ---")
    nn_trust = 0
    nn_total_check = 0
    for r in results:
        if "error" not in r:
            nn_pred = r["nn_prediction"]
            pred_cat = r["predicted_category"] or ""
            # Check if prediction is consistent with NN
            if "正常" in nn_pred and any(n in str(pred_cat) for n in ["Normal", "正常"]):
                nn_trust += 1
            elif "偏心" in nn_pred and "Eccentricity" in str(pred_cat):
                nn_trust += 1
            elif "内圈" in nn_pred and "Inner" in str(pred_cat):
                nn_trust += 1
            elif "外圈" in nn_pred and "Outer" in str(pred_cat):
                nn_trust += 1
            elif "匝间短路" in nn_pred and "ShortCircuit" in str(pred_cat):
                nn_trust += 1
            elif "转子断条" in nn_pred and "BrokenRotorBar" in str(pred_cat):
                nn_trust += 1
            elif "复合" in nn_pred and "Composite" in str(pred_cat):
                nn_trust += 1
            nn_total_check += 1
    print(f"  NN trust rate: {nn_trust}/{nn_total_check} = {nn_trust/nn_total_check*100:.1f}%")

    # Save
    out_path = os.path.join(os.path.dirname(__file__), "results", "spindle_qwen_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "Qwen2.5-7B-Instruct (fine-tuned)",
            "num_samples": total,
            "accuracy_pct": round(acc, 1),
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
