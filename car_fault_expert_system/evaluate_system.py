import csv
import json
import os
import time
from collections import Counter

from inference_engine import backward_chaining, forward_chaining
from knowledge_base import (
    DEFAULT_RULES_CSV,
    GOAL_OPTIONS,
    INITIAL_RULES,
    SAMPLE_SCENARIOS,
    SYMPTOM_LABELS,
    load_rules,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def create_sample_csv_if_missing(csv_path: str = DEFAULT_RULES_CSV) -> None:
    if os.path.exists(csv_path):
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = ["rule_id", "if_symptoms", "then_fact", "fault_title", "repair_solution"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in INITIAL_RULES:
            writer.writerow({
                "rule_id": r.get("id", ""),
                "if_symptoms": "|".join(r.get("if", [])),
                "then_fact": r.get("then_fact", ""),
                "fault_title": r.get("fault", ""),
                "repair_solution": r.get("solution", ""),
            })


def preprocess_rules(raw_rules):
    stats = {
        "raw_count": len(raw_rules),
        "dropped_invalid": 0,
        "dropped_duplicates": 0,
        "unknown_symptoms_flagged": 0,
        "final_count": 0,
        "unique_symptoms_in_rules": 0,
        "unique_fault_facts": 0,
        "avg_conditions_per_rule": 0.0,
        "symptom_frequency": {},
        "fault_distribution": {},
    }

    cleaned_rules = []
    seen_ids = set()
    seen_signatures = set()
    sym_counter = Counter()
    fault_counter = Counter()

    for item in raw_rules or []:
        rid = str(item.get("id") or "").strip()
        raw_conds = item.get("if") or []
        conds = []
        for c in raw_conds:
            c_clean = str(c or "").strip().lower()
            if c_clean and c_clean not in conds:
                conds.append(c_clean)
                if c_clean not in SYMPTOM_LABELS:
                    stats["unknown_symptoms_flagged"] += 1

        then_fact = str(item.get("then_fact") or "").strip().lower()
        fault = str(item.get("fault") or "").strip()
        solution = str(item.get("solution") or "").strip()

        if not rid or not conds or not then_fact:
            stats["dropped_invalid"] += 1
            continue

        sig = (tuple(conds), then_fact)
        if rid.lower() in seen_ids or sig in seen_signatures:
            stats["dropped_duplicates"] += 1
            continue

        seen_ids.add(rid.lower())
        seen_signatures.add(sig)

        rule_obj = {"id": rid, "if": conds, "then_fact": then_fact}
        if fault:
            rule_obj["fault"] = fault
            fault_counter[fault] += 1
        if solution:
            rule_obj["solution"] = solution

        cleaned_rules.append(rule_obj)
        for c in conds:
            sym_counter[c] += 1

    stats["final_count"] = len(cleaned_rules)
    stats["unique_symptoms_in_rules"] = len(sym_counter)
    stats["unique_fault_facts"] = len(fault_counter)
    stats["avg_conditions_per_rule"] = round(
        sum(len(r["if"]) for r in cleaned_rules) / max(len(cleaned_rules), 1), 2
    )
    stats["symptom_frequency"] = dict(sym_counter.most_common())
    stats["fault_distribution"] = dict(fault_counter.most_common())
    return cleaned_rules, stats


def build_evaluation_cases():
    cases = []
    for name, syms in SAMPLE_SCENARIOS.items():
        _, _, diags = forward_chaining(INITIAL_RULES, syms)
        expected_faults = [d["fault"] for d in diags if d.get("fault")]
        cases.append({
            "name": name,
            "symptoms": list(syms),
            "expected_faults": expected_faults,
        })

    cases.append({
        "name": "Empty Symptoms Edge Case",
        "symptoms": [],
        "expected_faults": [],
    })
    cases.append({
        "name": "Partial Charging Symptoms Only",
        "symptoms": ["battery_warning_light_on"],
        "expected_faults": [],
    })
    return cases


def evaluate_forward_chaining(rules, cases):
    tp = 0
    fp = 0
    fn = 0
    latencies_ms = []
    total_fired_rules = 0
    case_details = []

    for case in cases:
        t0 = time.perf_counter()
        _, fired_items, diagnoses = forward_chaining(rules, case["symptoms"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        total_fired_rules += len(fired_items)

        pred_set = {d.get("fault") for d in diagnoses if d.get("fault")}
        exp_set = set(case["expected_faults"])

        case_tp = len(pred_set & exp_set)
        case_fp = len(pred_set - exp_set)
        case_fn = len(exp_set - pred_set)

        tp += case_tp
        fp += case_fp
        fn += case_fn

        case_details.append({
            "case": case["name"],
            "expected": sorted(exp_set),
            "predicted": sorted(pred_set),
            "fired_count": len(fired_items),
            "latency_ms": round(elapsed_ms, 4),
            "exact_match": (pred_set == exp_set),
        })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_rate = sum(1 for c in case_details if c["exact_match"]) / max(len(case_details), 1)

    return {
        "total_cases": len(cases),
        "exact_match_accuracy": round(exact_rate, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "total_fired_rules": total_fired_rules,
        "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 4),
        "cases": case_details,
    }


def evaluate_backward_chaining(rules):
    bc_results = []
    for goal_key, goal_text in GOAL_OPTIONS.items():
        t0 = time.perf_counter()
        proven, trace, chain_rules, questions = backward_chaining(
            rules, goal_key, initial_symptoms=[], answers={}
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        bc_results.append({
            "goal": goal_key,
            "goal_label": goal_text,
            "proven_without_answers": proven,
            "questions_generated": len(questions),
            "chain_rules_count": len(chain_rules),
            "trace_steps": len(trace),
            "latency_ms": round(elapsed_ms, 4),
        })
    return bc_results


def save_report(payload):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    json_path = os.path.join(REPORTS_DIR, "evaluation_report.json")
    txt_path = os.path.join(REPORTS_DIR, "evaluation_summary.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    prep = payload["preprocessing"]
    fc = payload["forward_chaining"]
    lines = [
        "CAR MECHANICS — DATASET PREPROCESSING & EVALUATION REPORT",
        "==========================================================",
        f"Raw Rules Loaded:        {prep['raw_count']}",
        f"Dropped Invalid Rules:     {prep['dropped_invalid']}",
        f"Dropped Duplicate Rules:   {prep['dropped_duplicates']}",
        f"Flagged Unknown Symptoms:  {prep['unknown_symptoms_flagged']}",
        f"Clean Rules Retained:      {prep['final_count']}",
        f"Unique Symptoms in Rules:  {prep['unique_symptoms_in_rules']}",
        f"Unique Fault Categories:   {prep['unique_fault_facts']}",
        f"Avg Conditions per Rule:   {prep['avg_conditions_per_rule']}",
        "",
        "FORWARD CHAINING METRICS",
        "------------------------",
        f"Test Cases Evaluated:      {fc['total_cases']}",
        f"Exact Match Accuracy:      {fc['exact_match_accuracy'] * 100:.2f}%",
        f"Precision:                 {fc['precision']:.4f}",
        f"Recall:                    {fc['recall']:.4f}",
        f"F1 Score:                  {fc['f1_score']:.4f}",
        f"Total Rules Fired:         {fc['total_fired_rules']}",
        f"Avg Inference Latency:     {fc['avg_latency_ms']:.4f} ms",
        "",
        "BACKWARD CHAINING GOAL CHECKS",
        "-----------------------------",
    ]
    for item in payload["backward_chaining"]:
        lines.append(
            f"- {item['goal']}: questions={item['questions_generated']}, "
            f"trace_steps={item['trace_steps']}, latency={item['latency_ms']} ms"
        )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return json_path, txt_path


def main():
    create_sample_csv_if_missing(DEFAULT_RULES_CSV)
    loaded_rules = load_rules(DEFAULT_RULES_CSV)
    clean_rules, prep_stats = preprocess_rules(loaded_rules)
    test_cases = build_evaluation_cases()
    fc_metrics = evaluate_forward_chaining(clean_rules, test_cases)
    bc_metrics = evaluate_backward_chaining(clean_rules)

    report = {
        "preprocessing": prep_stats,
        "forward_chaining": fc_metrics,
        "backward_chaining": bc_metrics,
    }
    json_path, txt_path = save_report(report)

    print("Preprocessing & Evaluation Complete")
    print(f"Clean Rules: {prep_stats['final_count']} | Exact Match: {fc_metrics['exact_match_accuracy'] * 100:.1f}% | F1: {fc_metrics['f1_score']}")
    print(f"Saved JSON report: {json_path}")
    print(f"Saved text summary: {txt_path}")


if __name__ == "__main__":
    main()
