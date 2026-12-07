import json
import os
import streamlit as st
import streamlit.components.v1 as components

from evaluate_system import (
    build_evaluation_cases,
    evaluate_backward_chaining,
    evaluate_forward_chaining,
    preprocess_rules,
)
from inference_engine import backward_chaining, forward_chaining
from knowledge_base import GOAL_OPTIONS, INITIAL_RULES, SAMPLE_SCENARIOS, SYMPTOM_LABELS

st.set_page_config(page_title="CAR MECHANICS", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE_DIR, "templates", "index.html")
BRIDGE_DIR = os.path.join(BASE_DIR, "st_bridge")

if "rules" not in st.session_state:
    st.session_state.rules = [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]
if "handled_req_ids" not in st.session_state:
    st.session_state.handled_req_ids = []
if "latest_api_envelope" not in st.session_state:
    st.session_state.latest_api_envelope = None

PHRASE_TO_SYMPTOMS = [
    (["not start", "won't start", "wont start", "start ni", "start nahi", "start nhi", "band", "dead car"], ["engine_not_cranking", "cranks_but_no_start"]),
    (["no crank", "not cranking", "crank ni", "crank nahi", "turn over"], ["engine_not_cranking"]),
    (["cranks", "cranking", "no start"], ["cranks_but_no_start"]),
    (["dim", "lights dim", "flicker"], ["dashboard_lights_dim", "dim_headlights_while_driving"]),
    (["click", "clicking"], ["clicking_sound_on_start"]),
    (["battery", "charge", "charging", "alternator"], ["battery_dead_or_weak", "battery_warning_light_on", "dim_headlights_while_driving"]),
    (["fuel", "petrol", "gas", "pump", "empty"], ["fuel_gauge_empty", "no_fuel_pump_hum"]),
    (["overheat", "overheating", "heat", "hot engine", "temperature", "temp"], ["engine_overheating", "coolant_leak_visible", "radiator_fan_not_spinning"]),
    (["white smoke"], ["white_smoke_exhaust", "engine_overheating"]),
    (["blue smoke", "grey smoke", "gray smoke", "oil smell", "burning oil"], ["blue_grey_smoke_exhaust", "burning_oil_smell_cabin"]),
    (["black smoke", "rich"], ["black_smoke_exhaust"]),
    (["coolant", "leak", "sweet smell"], ["coolant_leak_visible", "sweet_smell_cabin"]),
    (["fan", "radiator"], ["radiator_fan_not_spinning"]),
    (["squeal", "squealing", "belt", "pulley", "rpm"], ["squealing_noise_engine_bay", "noise_increases_with_rpm"]),
    (["rubber smell", "burning rubber"], ["burning_rubber_smell"]),
    (["grind", "grinding", "brake", "brakes", "braking", "squeak", "squeaking"], ["grinding_noise_braking", "squeaking_noise_braking", "vibration_braking"]),
    (["bump", "bumps", "clunk", "clunking", "suspension", "pothole"], ["clunking_noise_over_bumps"]),
    (["steer", "steering", "pull", "pulls", "alignment", "high speed", "vibrate", "vibration"], ["vibration_steering_at_high_speed", "car_pulls_to_one_side", "vibration_braking"]),
    (["idle", "rough idle", "stall", "stalling", "shaking"], ["rough_idle", "engine_stalling_at_stop"]),
    (["acceleration", "poor acceleration", "sluggish", "throttle"], ["poor_acceleration"]),
]


def infer_candidate_symptoms(message, selected_symptoms):
    inferred = set(s for s in (selected_symptoms or []) if s)
    msg_l = (message or "").lower()
    for keywords, sym_list in PHRASE_TO_SYMPTOMS:
        if any(kw in msg_l for kw in keywords):
            inferred.update(sym_list)
    tokens = [t for t in msg_l.replace("-", " ").split() if len(t) >= 3]
    for sym_key, label in SYMPTOM_LABELS.items():
        hay = f"{sym_key.replace('_', ' ')} {label.lower()}"
        if any(tok in hay for tok in tokens):
            inferred.add(sym_key)
    return sorted(inferred)


def build_ukash_reply(message, symptoms, rules_snapshot):
    msg_l = " ".join((message or "").strip().lower().split())
    if msg_l in {"hi", "hello", "hey", "yo", "hola", "greetings"}:
        return "HI!\nI Am UKASH AI. How Can I Help You?"
    if any(k in msg_l for k in ["thank", "thx", "ty"]):
        return "You're very welcome! Tell me any car symptom or scenario to test."
    if any(k in msg_l for k in ["bye", "goodbye", "see you"]):
        return "Goodbye! Drive safely and come back anytime."

    candidate_syms = infer_candidate_symptoms(message, symptoms)
    _, _, exact_diagnoses = forward_chaining(rules_snapshot, candidate_syms)
    possible = []
    seen = set()

    for diag in exact_diagnoses:
        fname = diag.get("fault") or diag.get("then_fact")
        if fname and fname not in seen:
            seen.add(fname)
            possible.append({
                "fault": fname,
                "score": 100,
                "solution": diag.get("solution", ""),
                "matched_count": len(diag.get("if", [])),
            })

    cand_set = set(candidate_syms)
    for r in rules_snapshot or []:
        conds = r.get("if", [])
        fname = r.get("fault")
        if not conds or not fname or fname in seen:
            continue
        matched = [c for c in conds if c in cand_set]
        if matched:
            seen.add(fname)
            possible.append({
                "fault": fname,
                "score": round((len(matched) / len(conds)) * 100),
                "solution": r.get("solution", ""),
                "matched_count": len(matched),
            })

    possible.sort(key=lambda x: (-x["score"], -x["matched_count"], x["fault"]))
    possible = possible[:4]

    if not possible:
        return (
            "I could not map that description directly to a specific rule yet.\n"
            "Try describing symptoms like not starting, dim lights, overheating, exhaust smoke, or brake noise."
        )

    lines = [f"Evaluated {len(candidate_syms)} symptom indicator(s). Possible problems:"]
    for idx, p in enumerate(possible, start=1):
        lines.append("")
        lines.append(f"{idx}. {p['fault']} ({p['score']}% match)")
        if p.get("solution"):
            lines.append(f"   Recommended Fix: {p['solution']}")
    return "\n".join(lines)


def find_partials(rules, facts_set, fired_rule_ids):
    partial = []
    for r in rules:
        if r["id"] in fired_rule_ids or "fault" not in r:
            continue
        matched = [c for c in r["if"] if c in facts_set]
        missing = [c for c in r["if"] if c not in facts_set]
        if matched:
            partial.append({
                "id": r["id"],
                "fault": r["fault"],
                "solution": r.get("solution", ""),
                "matched": matched,
                "missing": missing,
                "score": round(len(matched) / len(r["if"]) * 100),
            })
    partial.sort(key=lambda x: (-x["score"], x["id"]))
    return partial[:5]


def handle_api(path, data):
    rules_snapshot = [dict(r, **{"if": list(r["if"])}) for r in st.session_state.rules]

    if path == "/api/forward":
        symptoms = data.get("symptoms", [])
        final_facts, fired_items, diagnoses = forward_chaining(rules_snapshot, symptoms)
        fired_formatted = [
            {
                "id": item["rule"]["id"],
                "if": item["rule"]["if"],
                "then_fact": item["rule"]["then_fact"],
                "newly_derived": item["newly_derived"],
                "fault": item["rule"].get("fault"),
                "solution": item["rule"].get("solution"),
            }
            for item in fired_items
        ]
        fired_ids = {item["rule"]["id"] for item in fired_items}
        return {
            "diagnoses": diagnoses,
            "partial_matches": find_partials(rules_snapshot, set(final_facts), fired_ids),
            "fired_rules": fired_formatted,
            "final_facts": sorted(final_facts),
        }

    if path == "/api/backward":
        goal = data.get("goal")
        symptoms = data.get("symptoms", [])
        answers = data.get("answers", {})
        proven, trace, chain_rules, questions = backward_chaining(
            rules_snapshot, goal, symptoms, answers
        )
        return {
            "proven": proven,
            "goal_label": GOAL_OPTIONS.get(goal, goal),
            "chain_rules": chain_rules,
            "trace": trace,
            "questions": [{"key": q, "label": SYMPTOM_LABELS.get(q, q)} for q in questions],
        }

    if path == "/api/rules":
        rule_id = (data.get("id") or "").strip()
        conditions = data.get("if") or []
        then_fact = (data.get("then_fact") or "").strip()
        fault = (data.get("fault") or "").strip()
        solution = (data.get("solution") or "").strip()
        if not rule_id or not conditions or not then_fact:
            return {"ok": False, "error": "Rule ID, IF conditions, and THEN fact are required."}
        if any(r["id"].lower() == rule_id.lower() for r in st.session_state.rules):
            return {"ok": False, "error": f"Rule ID '{rule_id}' already exists."}
        new_rule = {"id": rule_id, "if": conditions, "then_fact": then_fact}
        if fault:
            new_rule["fault"] = fault
        if solution:
            new_rule["solution"] = solution
        st.session_state.rules.append(new_rule)
        return {"ok": True, "rule": new_rule, "total_rules": len(st.session_state.rules)}

    if path == "/api/assistant":
        message = (data.get("message") or "").strip()
        symptoms = data.get("symptoms", [])
        if not message:
            return {"ok": False, "error": "Please enter a question."}
        return {"ok": True, "reply": build_ukash_reply(message, symptoms, rules_snapshot)}

    if path == "/api/evaluation":
        clean_rules, prep_stats = preprocess_rules(rules_snapshot)
        fc_metrics = evaluate_forward_chaining(clean_rules, build_evaluation_cases())
        bc_metrics = evaluate_backward_chaining(clean_rules)
        return {
            "preprocessing": prep_stats,
            "forward_chaining": fc_metrics,
            "backward_chaining": bc_metrics,
        }

    return {"ok": False, "error": "Endpoint Not Found"}


with open(HTML_PATH, "r", encoding="utf-8") as f:
    raw_html = f.read()

boot_script = f"""
<script>
  window.PY_BOOT = {{
    symptoms: {json.dumps(SYMPTOM_LABELS)},
    goals: {json.dumps(GOAL_OPTIONS)},
    scenarios: {json.dumps(SAMPLE_SCENARIOS)},
    rules: {json.dumps(st.session_state.rules)}
  }};
  (function() {{
    const pending = new Map();
    let seq = 1;
    window.addEventListener("message", (ev) => {{
      const d = ev.data;
      if (d && d.carBridgeResult && pending.has(d.reqId)) {{
        const resolver = pending.get(d.reqId);
        pending.delete(d.reqId);
        resolver(d.data);
      }}
    }});
    window.fetch = async function(url, opts = {{}}) {{
      const path = String(url || "");
      if (!path.startsWith("/api/")) {{
        return new Response("Not Found", {{ status: 404 }});
      }}
      let payload = {{}};
      if (opts.body) {{
        try {{ payload = JSON.parse(opts.body); }} catch (_) {{}}
      }}
      const reqId = seq++;
      const promise = new Promise((resolve) => pending.set(reqId, resolve));
      window.parent.postMessage({{ carBridgeApi: true, reqId, path, payload }}, "*");
      const result = await promise;
      return new Response(JSON.stringify(result), {{
        status: 200,
        headers: {{ "Content-Type": "application/json" }}
      }});
    }};
  }})();
</script>
"""

rendered_html = raw_html.replace("</head>", boot_script + "\n</head>")
car_component = components.declare_component("car_mechanics_ui", path=BRIDGE_DIR)

incoming = car_component(html=rendered_html, apiResponse=st.session_state.latest_api_envelope)
if isinstance(incoming, dict) and incoming.get("reqId"):
    rid = incoming["reqId"]
    if rid not in st.session_state.handled_req_ids:
        st.session_state.handled_req_ids.append(rid)
        st.session_state.handled_req_ids = st.session_state.handled_req_ids[-50:]
        result_data = handle_api(incoming.get("path", ""), incoming.get("payload") or {})
        st.session_state.latest_api_envelope = {"reqId": rid, "data": result_data}
        st.rerun()
