import json
import streamlit as st
from evaluate_system import build_evaluation_cases, evaluate_backward_chaining, evaluate_forward_chaining, preprocess_rules
from inference_engine import backward_chaining, forward_chaining
from knowledge_base import GOAL_OPTIONS, INITIAL_RULES, SAMPLE_SCENARIOS, SYMPTOM_LABELS
from server import build_ukash_ai_reply, find_partial_matches

st.set_page_config(page_title="CAR MECHANICS — Expert System", layout="wide")

if "rules" not in st.session_state:
    st.session_state.rules = [dict(r, **{"if": list(r["if"])}) for r in INITIAL_RULES]
if "selected_syms" not in st.session_state:
    st.session_state.selected_syms = []
if "bc_answers" not in st.session_state:
    st.session_state.bc_answers = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        ("bot", "HI!\nI Am UKASH AI. How Can I Help You?")
    ]

st.title("CAR MECHANICS — Automotive Fault Diagnosis Expert System")
st.caption("Forward & Backward Chaining Inference • UKASH AI Senior Advisor")

with st.sidebar:
    st.subheader("Quick Fault Scenarios")
    for sc_name, sc_syms in SAMPLE_SCENARIOS.items():
        if st.button(sc_name, use_container_width=True):
            st.session_state.selected_syms = list(sc_syms)
            st.session_state.bc_answers = {}

    if st.button("Clear All Symptoms", use_container_width=True):
        st.session_state.selected_syms = []
        st.session_state.bc_answers = {}

    st.subheader("Vehicle Symptoms")
    selected = st.multiselect(
        "Select observed symptoms:",
        options=list(SYMPTOM_LABELS.keys()),
        default=[s for s in st.session_state.selected_syms if s in SYMPTOM_LABELS],
        format_func=lambda k: SYMPTOM_LABELS.get(k, k),
    )
    if selected != st.session_state.selected_syms:
        st.session_state.selected_syms = selected
        st.session_state.bc_answers = {}

tab_diag, tab_kb, tab_eval, tab_ai = st.tabs([
    "Diagnostic Console",
    f"Knowledge Base ({len(st.session_state.rules)})",
    "Evaluation",
    "UKASH AI Advisor",
])

with tab_diag:
    mode = st.radio(
        "Inference Mode",
        ["Forward Chaining (Symptoms → Fault & Fix)", "Backward Chaining (Goal Verification)"],
        horizontal=True,
    )

    if mode.startswith("Forward"):
        if not st.session_state.selected_syms:
            st.info("Select at least one symptom or preset scenario from the left sidebar.")
        else:
            final_facts, fired_items, diagnoses = forward_chaining(
                st.session_state.rules, st.session_state.selected_syms
            )
            fired_ids = {item["rule"]["id"] for item in fired_items}
            partials = find_partial_matches(st.session_state.rules, set(final_facts), fired_ids)

            st.subheader("Diagnosed Faults & Repair Solutions")
            if diagnoses:
                for d in diagnoses:
                    st.success(f"**[{d['id']}] {d['fault']}**\n\n**Recommended Fix:** {d.get('solution', '')}")
            else:
                st.warning("No complete fault rule matched yet. Check partial matches below.")

            if partials:
                st.subheader("Partial Matches (Additional Checks)")
                for p in partials:
                    missing_txt = ", ".join(SYMPTOM_LABELS.get(m, m) for m in p["missing"])
                    st.write(f"- **{p['fault']}** ({p['score']}% match) — Also verify: {missing_txt}")

            st.subheader(f"Fired Rules ({len(fired_items)})")
            for idx, item in enumerate(fired_items, 1):
                r = item["rule"]
                st.code(f"{idx}. [{r['id']}] IF ({' AND '.join(r['if'])}) THEN {r['then_fact']}")
    else:
        goal = st.selectbox(
            "Select target fault goal:",
            options=list(GOAL_OPTIONS.keys()),
            format_func=lambda k: GOAL_OPTIONS.get(k, k),
        )
        if st.button("Reset Answers"):
            st.session_state.bc_answers = {}

        proven, trace, chain_rules, questions = backward_chaining(
            st.session_state.rules, goal, st.session_state.selected_syms, st.session_state.bc_answers
        )

        if not proven and questions:
            st.subheader("Follow-Up Inspection Checks")
            for q in questions:
                col1, col2, col3 = st.columns([4, 1, 1])
                col1.write(SYMPTOM_LABELS.get(q, q))
                if col2.button("Yes", key=f"yes_{goal}_{q}"):
                    st.session_state.bc_answers[q] = "yes"
                    st.rerun()
                if col3.button("No", key=f"no_{goal}_{q}"):
                    st.session_state.bc_answers[q] = "no"
                    st.rerun()

        if proven:
            st.success(f"**PROVEN:** {GOAL_OPTIONS.get(goal, goal)}")
        else:
            st.warning(f"**NOT PROVEN YET:** {GOAL_OPTIONS.get(goal, goal)}")

        for r in chain_rules:
            if r.get("fault") and r.get("solution"):
                st.info(f"**[{r['id']}] {r['fault']}** — {r['solution']}")

        st.subheader("Inference Trace")
        st.code("\n".join(trace))

with tab_kb:
    st.subheader("Add New Production Rule")
    with st.form("add_rule_form"):
        c1, c2, c3 = st.columns(3)
        rid = c1.text_input("Rule ID (e.g. R27)")
        rif = c2.text_input("IF Conditions (comma-separated)")
        rthen = c3.text_input("THEN Fact")
        rfault = st.text_input("Fault Title (optional)")
        rsol = st.text_input("Repair Solution (optional)")
        if st.form_submit_button("Add Rule"):
            conds = [x.strip() for x in rif.split(",") if x.strip()]
            if not rid.strip() or not conds or not rthen.strip():
                st.error("Rule ID, IF conditions, and THEN fact are required.")
            elif any(r["id"].lower() == rid.strip().lower() for r in st.session_state.rules):
                st.error(f"Rule ID '{rid.strip()}' already exists.")
            else:
                new_r = {"id": rid.strip(), "if": conds, "then_fact": rthen.strip()}
                if rfault.strip():
                    new_r["fault"] = rfault.strip()
                if rsol.strip():
                    new_r["solution"] = rsol.strip()
                st.session_state.rules.append(new_r)
                st.success(f"Added {new_r['id']} to Knowledge Base.")
                st.rerun()

    st.table([
        {
            "ID": r["id"],
            "IF Conditions": " AND ".join(r["if"]),
            "THEN Fact": r["then_fact"],
            "Fault / Role": r.get("fault", "Intermediate Fact"),
        }
        for r in st.session_state.rules
    ])

with tab_eval:
    clean_rules, prep = preprocess_rules(st.session_state.rules)
    fc = evaluate_forward_chaining(clean_rules, build_evaluation_cases())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clean Rules", prep["final_count"])
    m2.metric("Accuracy", f"{fc['exact_match_accuracy'] * 100:.1f}%")
    m3.metric("F1 Score", fc["f1_score"])
    m4.metric("Avg Latency (ms)", fc["avg_latency_ms"])
    st.table([
        {
            "Test Case": c["case"],
            "Expected": ", ".join(c["expected"]) or "None",
            "Predicted": ", ".join(c["predicted"]) or "None",
            "Fired": c["fired_count"],
            "Status": "PASS" if c["exact_match"] else "CHECK",
        }
        for c in fc["cases"]
    ])

with tab_ai:
    st.subheader("UKASH AI • VIP Automotive Advisor")
    for role, text in st.session_state.chat_history:
        with st.chat_message("assistant" if role == "bot" else "user"):
            st.text(text)

    user_msg = st.chat_input("Describe your car problem (e.g. my car engine was not starting)...")
    if user_msg:
        st.session_state.chat_history.append(("user", user_msg))
        reply = build_ukash_ai_reply(user_msg, st.session_state.selected_syms, st.session_state.rules)
        st.session_state.chat_history.append(("bot", reply))
        st.rerun()
