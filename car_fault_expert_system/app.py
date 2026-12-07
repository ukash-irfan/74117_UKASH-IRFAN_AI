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
from server import build_ukash_ai_reply, find_partial_matches

st.set_page_config(page_title="CAR MECHANICS", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE_DIR, "templates", "index.html")
BRIDGE_DIR = os.path.join(BASE_DIR, "st_bridge")

if "rules" not in st.session_state:
    st.session_state.rules = [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]
if "last_req_id" not in st.session_state:
    st.session_state.last_req_id = None
if "last_api_resp" not in st.session_state:
    st.session_state.last_api_resp = None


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
        partial_matches = find_partial_matches(rules_snapshot, set(final_facts), fired_ids)
        return {
            "diagnoses": diagnoses,
            "partial_matches": partial_matches,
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
        question_items = [{"key": q, "label": SYMPTOM_LABELS.get(q, q)} for q in questions]
        return {
            "proven": proven,
            "goal_label": GOAL_OPTIONS.get(goal, goal),
            "chain_rules": chain_rules,
            "trace": trace,
            "questions": question_items,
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
        return {"ok": True, "reply": build_ukash_ai_reply(message, symptoms, rules_snapshot)}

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

incoming = car_component(html=rendered_html, apiResponse=st.session_state.last_api_resp)
if isinstance(incoming, dict) and incoming.get("reqId") and incoming.get("reqId") != st.session_state.last_req_id:
    st.session_state.last_req_id = incoming["reqId"]
    st.session_state.last_api_resp = handle_api(incoming.get("path", ""), incoming.get("payload") or {})
    st.rerun()
