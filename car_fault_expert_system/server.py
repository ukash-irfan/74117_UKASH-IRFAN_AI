import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from evaluate_system import (
    REPORTS_DIR,
    build_evaluation_cases,
    evaluate_backward_chaining,
    evaluate_forward_chaining,
    preprocess_rules,
)
from inference_engine import backward_chaining, forward_chaining
from knowledge_base import GOAL_OPTIONS, INITIAL_RULES, SAMPLE_SCENARIOS, SYMPTOM_LABELS

RULES = [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]
RULES_LOCK = threading.Lock()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE_DIR, "templates", "index.html")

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


def _has_any(text_l, keywords):
    return any(re.search(r"\b" + re.escape(k) + r"\b", text_l) for k in keywords)


def infer_candidate_symptoms(message, selected_symptoms):
    inferred = set(s for s in (selected_symptoms or []) if s)
    msg_l = (message or "").lower()

    for keywords, sym_list in PHRASE_TO_SYMPTOMS:
        if any(kw in msg_l for kw in keywords):
            inferred.update(sym_list)

    tokens = [t for t in re.findall(r"[a-z0-9]+", msg_l) if len(t) >= 3]
    for sym_key, label in SYMPTOM_LABELS.items():
        hay = f"{sym_key.replace('_', ' ')} {label.lower()}"
        if any(tok in hay for tok in tokens):
            inferred.add(sym_key)

    return sorted(inferred)


def calculate_possible_problems(message, selected_symptoms, rules_snapshot):
    candidate_syms = infer_candidate_symptoms(message, selected_symptoms)
    _, _, exact_diagnoses = forward_chaining(rules_snapshot, candidate_syms)

    results = []
    seen_faults = set()

    for diag in exact_diagnoses:
        fault_name = diag.get("fault") or diag.get("then_fact")
        if fault_name and fault_name not in seen_faults:
            seen_faults.add(fault_name)
            results.append({
                "fault": fault_name,
                "score": 100,
                "solution": diag.get("solution", ""),
                "matched_count": len(diag.get("if", [])),
                "total_count": len(diag.get("if", [])),
            })

    cand_set = set(candidate_syms)
    for r in rules_snapshot or []:
        conds = r.get("if", [])
        fault_name = r.get("fault")
        if not conds or not fault_name or fault_name in seen_faults:
            continue
        matched = [c for c in conds if c in cand_set]
        if matched:
            score = round((len(matched) / len(conds)) * 100)
            seen_faults.add(fault_name)
            results.append({
                "fault": fault_name,
                "score": score,
                "solution": r.get("solution", ""),
                "matched_count": len(matched),
                "total_count": len(conds),
            })

    results.sort(key=lambda item: (-item["score"], -item["matched_count"], item["fault"]))
    return candidate_syms, results[:4]


def build_ukash_ai_reply(message, symptoms, rules_snapshot):
    msg_l = re.sub(r"[^a-z0-9'\s]+", " ", (message or "").strip().lower())
    msg_l = re.sub(r"\s+", " ", msg_l).strip()
    words = msg_l.split()
    sym_count = len(symptoms or [])

    greetings = {
        "hi", "hello", "hey", "yo", "hola", "greetings",
        "morning", "good morning", "afternoon", "good afternoon", "evening", "good evening"
    }
    if msg_l in greetings or _has_any(msg_l, ["hi", "hello", "hey", "greetings", "morning", "afternoon", "evening"]):
        base = "HI! I Am UKASH AI. How Can I Help You?"
        if sym_count:
            base += f" I also see {sym_count} symptom(s) currently selected."
        return base

    if any(p in msg_l for p in ["how are you", "how r u", "how's it going", "hows it going", "what's up", "whats up", "sup"]):
        return (
            "I'm doing great and ready to help! Tell me what's going on with your car "
            "or select symptoms from the matrix to start a diagnosis."
        )

    if any(p in msg_l for p in ["who are you", "what are you", "what can you do", "help me", "how to use"]):
        return (
            "I am UKASH AI, your automotive fault diagnosis assistant. Describe a car issue "
            "(such as engine not starting, overheating, smoke, or brake noise), or ask about Forward and Backward Chaining."
        )

    thanks_words = {"thanks", "thank", "thank you", "thx", "ty", "appreciate it", "grateful"}
    if msg_l in thanks_words or _has_any(msg_l, ["thanks", "thank", "thx", "ty", "appreciate", "grateful"]):
        return (
            "You're very welcome! Let me know if you want to check any other car symptoms "
            "or test another fault scenario."
        )

    bye_phrases = [
        "bye", "goodbye", "good bye", "see you", "see ya", "take care",
        "good night", "goodnight", "have a good day", "have a nice day",
        "that's all", "thats all", "all done", "nothing else", "cya", "farewell"
    ]
    if any(p == msg_l or re.search(r"\b" + re.escape(p) + r"\b", msg_l) for p in bye_phrases) and len(words) <= 6:
        return (
            "Goodbye! Take care and drive safely. Come back anytime if you need help diagnosing your car."
        )

    ok_words = {"ok", "okay", "yes", "yeah", "yep", "sure", "cool", "great", "nice", "awesome", "alright", "gotcha", "got it"}
    if msg_l in ok_words or (_has_any(msg_l, ["ok", "okay", "yes", "yeah", "sure", "cool", "great", "nice", "awesome", "alright"]) and len(words) <= 3):
        return (
            "Got it! Tell me what symptom your car is having or ask about Forward or Backward Chaining."
        )

    if "forward" in msg_l and len(words) <= 6:
        return (
            "Forward Chaining starts from observed symptoms, checks matching IF-THEN rules, "
            "derives new facts or faults, and shows the recommended repair."
        )

    if ("backward" in msg_l or "goal" in msg_l) and len(words) <= 7:
        return (
            "Backward Chaining starts from a target fault goal and checks required conditions backward, "
            "asking Yes/No follow-up checks when needed."
        )

    candidate_syms, possible = calculate_possible_problems(message, symptoms, rules_snapshot)

    if possible:
        lines = [f"Evaluated {len(candidate_syms)} symptom indicator(s). Possible problems:"]
        for idx, p in enumerate(possible, start=1):
            lines.append("")
            lines.append(f"{idx}. {p['fault']} ({p['score']}% match)")
            if p.get("solution"):
                lines.append(f"   Recommended Fix: {p['solution']}")
        return "\n".join(lines)

    return (
        "I could not map that description directly to a specific rule yet. "
        "Please describe what your car is doing—such as not starting, cranking without start, "
        "overheating, exhaust smoke, rough idle, or brake/steering noise—so I can calculate possible problems."
    )


def find_partial_matches(rules, facts_set, fired_rule_ids):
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


def get_evaluation_payload(rules_snapshot):
    report_file = os.path.join(REPORTS_DIR, "evaluation_report.json")
    if os.path.exists(report_file):
        with open(report_file, "r", encoding="utf-8") as f:
            return json.load(f)

    clean_rules, prep_stats = preprocess_rules(rules_snapshot)
    fc_metrics = evaluate_forward_chaining(clean_rules, build_evaluation_cases())
    bc_metrics = evaluate_backward_chaining(clean_rules)
    return {
        "preprocessing": prep_stats,
        "forward_chaining": fc_metrics,
        "backward_chaining": bc_metrics,
    }


def render_page():
    with open(HTML_PATH, "r", encoding="utf-8") as f:
        html = f.read()

    with RULES_LOCK:
        rules_snapshot = [dict(r, **{"if": list(r["if"])}) for r in RULES]

    boot_script = f"""
    <script>
      window.PY_BOOT = {{
        symptoms: {json.dumps(SYMPTOM_LABELS)},
        goals: {json.dumps(GOAL_OPTIONS)},
        scenarios: {json.dumps(SAMPLE_SCENARIOS)},
        rules: {json.dumps(rules_snapshot)}
      }};
    </script>
    """
    return html.replace("</head>", boot_script + "\n</head>")


class ExpertSystemHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def _send_bytes(self, body_bytes, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body_bytes)
        self.wfile.flush()

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def do_GET(self):
        with RULES_LOCK:
            rules_snapshot = [dict(r, **{"if": list(r["if"])}) for r in RULES]

        if self.path == "/" or self.path.startswith("/?"):
            page = render_page().encode("utf-8")
            self._send_bytes(page, "text/html; charset=utf-8", status=200)
        elif self.path == "/api/evaluation":
            self._send_json(get_evaluation_payload(rules_snapshot), status=200)
        elif self.path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", status=204)
        else:
            self._send_json({"ok": False, "error": "Not Found"}, status=404)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            data = json.loads(raw) if raw.strip() else {}
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid request body: {exc}"}, status=400)
            return

        with RULES_LOCK:
            rules_snapshot = [dict(r, **{"if": list(r["if"])}) for r in RULES]

        if self.path == "/api/forward":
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
            self._send_json({
                "diagnoses": diagnoses,
                "partial_matches": partial_matches,
                "fired_rules": fired_formatted,
                "final_facts": sorted(final_facts),
            })

        elif self.path == "/api/backward":
            goal = data.get("goal")
            symptoms = data.get("symptoms", [])
            answers = data.get("answers", {})
            proven, trace, chain_rules, questions = backward_chaining(
                rules_snapshot, goal, symptoms, answers
            )
            question_items = [
                {"key": q, "label": SYMPTOM_LABELS.get(q, q)} for q in questions
            ]
            self._send_json({
                "proven": proven,
                "goal_label": GOAL_OPTIONS.get(goal, goal),
                "chain_rules": chain_rules,
                "trace": trace,
                "questions": question_items,
            })

        elif self.path == "/api/rules":
            rule_id = (data.get("id") or "").strip()
            conditions = data.get("if") or []
            then_fact = (data.get("then_fact") or "").strip()
            fault = (data.get("fault") or "").strip()
            solution = (data.get("solution") or "").strip()

            if not rule_id or not conditions or not then_fact:
                self._send_json(
                    {"ok": False, "error": "Rule ID, IF conditions, and THEN fact are required."},
                    status=400,
                )
                return

            with RULES_LOCK:
                if any(r["id"].lower() == rule_id.lower() for r in RULES):
                    self._send_json(
                        {"ok": False, "error": f"Rule ID '{rule_id}' already exists."},
                        status=400,
                    )
                    return

                new_rule = {"id": rule_id, "if": conditions, "then_fact": then_fact}
                if fault:
                    new_rule["fault"] = fault
                if solution:
                    new_rule["solution"] = solution

                RULES.append(new_rule)
                total = len(RULES)

            self._send_json({"ok": True, "rule": new_rule, "total_rules": total})

        elif self.path == "/api/assistant":
            message = (data.get("message") or "").strip()
            symptoms = data.get("symptoms", [])
            if not message:
                self._send_json({"ok": False, "error": "Please enter a question."}, status=400)
                return

            reply = build_ukash_ai_reply(message, symptoms, rules_snapshot)
            self._send_json({"ok": True, "reply": reply})

        else:
            self._send_json({"ok": False, "error": "Endpoint Not Found"}, status=404)

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    HOST, PORT = "127.0.0.1", 5000
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((HOST, PORT), ExpertSystemHandler)
    url = f"http://{HOST}:{PORT}"
    print(f"Car Fault Diagnosis Expert System running at {url}")
    print("Press CTRL + C to stop.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()

