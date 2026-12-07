import streamlit as st
from evaluate_system import (
    build_evaluation_cases,
    evaluate_backward_chaining,
    evaluate_forward_chaining,
    preprocess_rules,
)
from inference_engine import backward_chaining, forward_chaining
from knowledge_base import GOAL_OPTIONS, INITIAL_RULES, SAMPLE_SCENARIOS, SYMPTOM_LABELS

st.set_page_config(page_title="CAR MECHANICS", layout="wide")

st.markdown("""
<style>
  .stApp {
    background: radial-gradient(circle at top right, rgba(255, 77, 0, 0.14), transparent 35%), #06080f;
    color: #f8fafc;
  }
  .cm-card {
    background: rgba(15, 22, 38, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
  }
  .cm-title {
    font-weight: 700;
    font-size: 1.05rem;
    color: #ff7a2f;
    margin-bottom: 6px;
  }
  .cm-muted {
    color: #94a3b8;
    font-size: 0.85rem;
  }
</style>
""", unsafe_allow_html=True)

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

if "rules" not in st.session_state:
    st.session_state.rules = [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]
if "selected_syms" not in st.session_state:
    st.session_state.selected_syms = []
if "bc_answers" not in st.session_state:
    st.session_state.bc_answers = {}
if "chat_msgs" not in st.session_state:
    st.session_state.chat_msgs = [
        {"role": "assistant", "text": "HI!\nI Am UKASH AI. How Can I Help You?"}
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
        return "You're very welcome!\nTell me any car symptom or scenario to test."
    if any(k in msg_l for k in ["bye", "goodbye", "see you"]):
        return "Goodbye!\nDrive safely and come back anytime."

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


st.markdown("""
<div class="cm-card">
  <div class="cm-title">CAR MECHANICS — Automotive Fault Diagnosis Expert System</div>
  <div class="cm-muted">Forward &amp; Backward Chaining Engine • Knowledge Base • System Evaluation • UKASH AI Advisor</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Quick Fault Scenarios")
    for sc_name, sc_syms in SAMPLE_SCENARIOS.items():
        if st.button(sc_name, key=f"sc_{sc_name}", use_container_width=True):
            st.session_state.selected_syms = list(sc_syms)
            st.session_state.bc_answers = {}
            st.rerun()

    if st.button("Clear Symptoms", key="clear_syms", use_container_width=True):
        st.session_state.selected_syms = []
        st.session_state.bc_answers = {}
        st.rerun()

    st.markdown("### Vehicle Symptoms")
    selected_syms = st.multiselect(
        "Select observed symptoms:",
        options=list(SYMPTOM_LABELS.keys()),
        default=[s for s in st.session_state.selected_syms if s in SYMPTOM_LABELS],
        format_func=lambda k: SYMPTOM_LABELS.get(k, k),
        key="sym_multiselect",
    )
    if selected_syms != st.session_state.selected_syms:
        st.session_state.selected_syms = selected_syms
        st.session_state.bc_answers = {}

tab_diag, tab_kb, tab_eval, tab_ai = st.tabs([
    "Diagnostic Console",
    f"Knowledge Base ({len(st.session_state.rules)})",
    "Evaluation",
    "UKASH AI",
])

with tab_diag:
    mode = st.radio(
        "Select Inference Mode",
        ["Forward Chaining (Symptoms → Fault & Fix)", "Backward Chaining (Goal Verification)"],
        horizontal=True,
        key="inf_mode",
    )

    if mode.startswith("Forward"):
        if st.button("Run Fault Diagnosis", key="btn_run_fc", type="primary"):
            st.session_state["fc_ran"] = True

        if not st.session_state.selected_syms:
            st.info("Select at least one symptom or quick scenario from the sidebar, then click Run Fault Diagnosis.")
        elif st.session_state.get("fc_ran", True):
            final_facts, fired_items, diagnoses = forward_chaining(
                st.session_state.rules, st.session_state.selected_syms
            )
            fired_ids = {item["rule"]["id"] for item in fired_items}
            partials = find_partials(st.session_state.rules, set(final_facts), fired_ids)

            st.markdown("#### Diagnosed Faults & Repair Solutions")
            if diagnoses:
                for d in diagnoses:
                    st.success(f"**{d['fault']}** (`{d['id']}`)\n\n**Recommended Fix:** {d.get('solution', '')}")
            else:
                st.warning("No complete fault rule matched yet. Check partial matches below.")

            if partials:
                st.markdown("#### Partial Matches (Additional Checks)")
                for p in partials:
                    miss_txt = ", ".join(SYMPTOM_LABELS.get(m, m) for m in p["missing"])
                    st.write(f"- **{p['fault']}** (`{p['id']}`, {p['score']}% match) — Also verify: {miss_txt}")

            st.markdown(f"#### Fired Rules ({len(fired_items)})")
            if fired_items:
                for idx, item in enumerate(fired_items, 1):
                    r = item["rule"]
                    st.code(f"{idx}. [{r['id']}] IF ({' AND '.join(r['if'])}) THEN {r['then_fact']}")
            else:
                st.write("No rules fired for this selection.")
    else:
        goal = st.selectbox(
            "Select Target Fault Goal",
            options=list(GOAL_OPTIONS.keys()),
            format_func=lambda k: GOAL_OPTIONS.get(k, k),
            key="bc_goal_select",
        )
        c_btn1, c_btn2 = st.columns([1, 1])
        if c_btn1.button("Verify Goal", key="btn_run_bc", type="primary"):
            st.session_state["bc_ran"] = True
        if c_btn2.button("Reset Answers", key="btn_reset_bc"):
            st.session_state.bc_answers = {}
            st.session_state["bc_ran"] = False
            st.rerun()

        if st.session_state.get("bc_ran", False) or st.session_state.bc_answers:
            proven, trace, chain_rules, questions = backward_chaining(
                st.session_state.rules, goal, st.session_state.selected_syms, st.session_state.bc_answers
            )

            if not proven and questions:
                st.markdown("#### Follow-Up Inspection Prompts")
                for q in questions:
                    q_col, y_col, n_col = st.columns([5, 1, 1])
                    q_col.write(SYMPTOM_LABELS.get(q, q))
                    if y_col.button("Yes", key=f"bc_y_{goal}_{q}"):
                        st.session_state.bc_answers[q] = "yes"
                        st.rerun()
                    if n_col.button("No", key=f"bc_n_{goal}_{q}"):
                        st.session_state.bc_answers[q] = "no"
                        st.rerun()

            if proven:
                st.success(f"**PROVEN:** {GOAL_OPTIONS.get(goal, goal)}")
            else:
                st.warning(f"**NOT PROVEN YET:** {GOAL_OPTIONS.get(goal, goal)}")

            for r in chain_rules:
                if r.get("fault") and r.get("solution"):
                    st.info(f"**{r['fault']}** (`{r['id']}`)\n\n**Recommended Fix:** {r['solution']}")

            st.markdown("#### Inference Trace")
            st.code("\n".join(trace) if trace else "No trace steps generated.")

with tab_kb:
    st.markdown("### Add New Rule to Knowledge Base")
    with st.form("kb_add_rule_form"):
        f1, f2, f3 = st.columns(3)
        r_id = f1.text_input("Rule ID", placeholder="e.g. R27")
        r_if = f2.text_input("IF Conditions (comma-separated)", placeholder="e.g. rough_idle, poor_acceleration")
        r_then = f3.text_input("THEN Fact", placeholder="e.g. fuel_injector_clog")
        r_fault = st.text_input("Fault Title (optional)", placeholder="e.g. Clogged Fuel Injector")
        r_sol = st.text_input("Repair Solution (optional)", placeholder="e.g. Clean or inspect fuel injectors.")
        submitted = st.form_submit_button("Add Rule")
        if submitted:
            conds = [c.strip() for c in r_if.split(",") if c.strip()]
            if not r_id.strip() or not conds or not r_then.strip():
                st.error("Rule ID, IF conditions, and THEN fact are required.")
            elif any(r["id"].lower() == r_id.strip().lower() for r in st.session_state.rules):
                st.error(f"Rule ID '{r_id.strip()}' already exists.")
            else:
                new_r = {"id": r_id.strip(), "if": conds, "then_fact": r_then.strip()}
                if r_fault.strip():
                    new_r["fault"] = r_fault.strip()
                if r_sol.strip():
                    new_r["solution"] = r_sol.strip()
                st.session_state.rules.append(new_r)
                st.success(f"Added {new_r['id']} to Knowledge Base.")
                st.rerun()

    st.markdown("### Current Rules")
    st.dataframe(
        [
            {
                "ID": r["id"],
                "IF Conditions": " AND ".join(r["if"]),
                "THEN Fact": r["then_fact"],
                "Fault / Role": r.get("fault", "Intermediate Fact"),
            }
            for r in st.session_state.rules
        ],
        use_container_width=True,
    )

with tab_eval:
    st.markdown("### Dataset Preprocessing & Evaluation Metrics")
    clean_rules, prep = preprocess_rules(st.session_state.rules)
    fc = evaluate_forward_chaining(clean_rules, build_evaluation_cases())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clean Rules", prep["final_count"])
    m2.metric("Exact Match Accuracy", f"{fc['exact_match_accuracy'] * 100:.1f}%")
    m3.metric("F1 Score", fc["f1_score"])
    m4.metric("Avg Latency (ms)", fc["avg_latency_ms"])

    st.dataframe(
        [
            {
                "Test Case": c["case"],
                "Expected Faults": ", ".join(c["expected"]) or "None",
                "Predicted Faults": ", ".join(c["predicted"]) or "None",
                "Fired": c["fired_count"],
                "Latency (ms)": c["latency_ms"],
                "Status": "PASS" if c["exact_match"] else "CHECK",
            }
            for c in fc["cases"]
        ],
        use_container_width=True,
    )

with tab_ai:
    st.markdown("### UKASH AI • VIP Automotive Advisor")
    for m in st.session_state.chat_msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["text"].replace("\n", "  \n"))

    prompt = st.chat_input("Ask UKASH AI about any car fault (e.g. my car engine was not starting)...")
    if prompt:
        st.session_state.chat_msgs.append({"role": "user", "text": prompt})
        reply = build_ukash_reply(prompt, st.session_state.selected_syms, st.session_state.rules)
        st.session_state.chat_msgs.append({"role": "assistant", "text": reply})
        st.rerun()
