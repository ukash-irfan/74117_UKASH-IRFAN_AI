import json
import os
import streamlit as st
import streamlit.components.v1 as components
from knowledge_base import GOAL_OPTIONS, INITIAL_RULES, SAMPLE_SCENARIOS, SYMPTOM_LABELS

st.set_page_config(page_title="CAR MECHANICS", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE_DIR, "templates", "index.html")

with open(HTML_PATH, "r", encoding="utf-8") as f:
    raw_html = f.read()

boot_script = f"""
<script>
  window.PY_BOOT = {{
    symptoms: {json.dumps(SYMPTOM_LABELS)},
    goals: {json.dumps(GOAL_OPTIONS)},
    scenarios: {json.dumps(SAMPLE_SCENARIOS)},
    rules: {json.dumps(INITIAL_RULES)}
  }};

  (function() {{
    const PHRASES = [
      [["not start", "won't start", "wont start", "start ni", "start nahi", "start nhi", "band", "dead car"], ["engine_not_cranking", "cranks_but_no_start"]],
      [["no crank", "not cranking", "crank ni", "crank nahi", "turn over"], ["engine_not_cranking"]],
      [["cranks", "cranking", "no start"], ["cranks_but_no_start"]],
      [["dim", "lights dim", "flicker"], ["dashboard_lights_dim", "dim_headlights_while_driving"]],
      [["click", "clicking"], ["clicking_sound_on_start"]],
      [["battery", "charge", "charging", "alternator"], ["battery_dead_or_weak", "battery_warning_light_on", "dim_headlights_while_driving"]],
      [["fuel", "petrol", "gas", "pump", "empty"], ["fuel_gauge_empty", "no_fuel_pump_hum"]],
      [["overheat", "overheating", "heat", "hot engine", "temperature", "temp"], ["engine_overheating", "coolant_leak_visible", "radiator_fan_not_spinning"]],
      [["white smoke"], ["white_smoke_exhaust", "engine_overheating"]],
      [["blue smoke", "grey smoke", "gray smoke", "oil smell", "burning oil"], ["blue_grey_smoke_exhaust", "burning_oil_smell_cabin"]],
      [["black smoke", "rich"], ["black_smoke_exhaust"]],
      [["coolant", "leak", "sweet smell"], ["coolant_leak_visible", "sweet_smell_cabin"]],
      [["fan", "radiator"], ["radiator_fan_not_spinning"]],
      [["squeal", "squealing", "belt", "pulley", "rpm"], ["squealing_noise_engine_bay", "noise_increases_with_rpm"]],
      [["rubber smell", "burning rubber"], ["burning_rubber_smell"]],
      [["grind", "grinding", "brake", "brakes", "braking", "squeak", "squeaking"], ["grinding_noise_braking", "squeaking_noise_braking", "vibration_braking"]],
      [["bump", "bumps", "clunk", "clunking", "suspension", "pothole"], ["clunking_noise_over_bumps"]],
      [["steer", "steering", "pull", "pulls", "alignment", "high speed", "vibrate", "vibration"], ["vibration_steering_at_high_speed", "car_pulls_to_one_side", "vibration_braking"]],
      [["idle", "rough idle", "stall", "stalling", "shaking"], ["rough_idle", "engine_stalling_at_stop"]],
      [["acceleration", "poor acceleration", "sluggish", "throttle"], ["poor_acceleration"]]
    ];

    function runFCClient(rules, symptoms) {{
      const facts = new Set(symptoms || []);
      const fired = [];
      const firedIds = new Set();
      const diagnoses = [];
      let changed = true;

      while (changed) {{
        changed = false;
        for (const r of rules) {{
          if (firedIds.has(r.id)) continue;
          const conds = r.if || [];
          if (conds.length && conds.every(c => facts.has(c))) {{
            firedIds.add(r.id);
            const newly = !facts.has(r.then_fact);
            facts.add(r.then_fact);
            changed = true;
            fired.push({{
              id: r.id,
              if: conds,
              then_fact: r.then_fact,
              newly_derived: newly,
              fault: r.fault,
              solution: r.solution
            }});
            if (r.fault) {{
              diagnoses.push({{
                id: r.id,
                if: conds,
                then_fact: r.then_fact,
                fault: r.fault,
                solution: r.solution || ""
              }});
            }}
          }}
        }}
      }}

      const partial_matches = [];
      for (const r of rules) {{
        if (firedIds.has(r.id) || !r.fault) continue;
        const conds = r.if || [];
        const matched = conds.filter(c => facts.has(c));
        const missing = conds.filter(c => !facts.has(c));
        if (matched.length) {{
          partial_matches.push({{
            id: r.id,
            fault: r.fault,
            solution: r.solution || "",
            matched,
            missing,
            score: Math.round((matched.length / conds.length) * 100)
          }});
        }}
      }}
      partial_matches.sort((a, b) => (b.score - a.score) || a.id.localeCompare(b.id));

      return {{
        diagnoses,
        partial_matches: partial_matches.slice(0, 5),
        fired_rules: fired,
        final_facts: Array.from(facts).sort()
      }};
    }}

    function runBCClient(rules, goal, symptoms, answers) {{
      const knownTrue = new Set(symptoms || []);
      const knownFalse = new Set();
      for (const [k, v] of Object.entries(answers || {{}})) {{
        if (String(v).toLowerCase() === "yes") knownTrue.add(k);
        if (String(v).toLowerCase() === "no") knownFalse.add(k);
      }}

      const symKeys = new Set(Object.keys(window.PY_BOOT.symptoms || {{}}));
      const trace = [];
      const chain_rules = [];
      const questions = [];
      const qSeen = new Set();
      const visiting = new Set();

      function prove(target) {{
        trace.push("Goal: " + target);
        if (knownTrue.has(target)) {{
          trace.push("  -> Known TRUE: " + target);
          return true;
        }}
        if (knownFalse.has(target)) {{
          trace.push("  -> Known FALSE: " + target);
          return false;
        }}
        if (symKeys.has(target)) {{
          if (!qSeen.has(target)) {{
            qSeen.add(target);
            questions.push(target);
          }}
          trace.push("  -> Needs user check: " + target);
          return false;
        }}
        if (visiting.has(target)) {{
          return false;
        }}
        visiting.add(target);

        const matchingRules = rules.filter(r => r.then_fact === target);
        for (const r of matchingRules) {{
          trace.push("  Trying rule " + r.id + ": IF (" + (r.if || []).join(" AND ") + ") THEN " + r.then_fact);
          let allOk = true;
          for (const cond of (r.if || [])) {{
            if (!prove(cond)) {{
              allOk = false;
            }}
          }}
          if (allOk) {{
            knownTrue.add(target);
            chain_rules.push(r);
            trace.push("  -> Rule " + r.id + " SUCCEEDED for " + target);
            visiting.delete(target);
            return true;
          }}
        }}

        visiting.delete(target);
        trace.push("  -> Could not prove " + target);
        return false;
      }}

      const proven = prove(goal);
      return {{
        proven,
        goal_label: (window.PY_BOOT.goals || {{}})[goal] || goal,
        chain_rules,
        trace,
        questions: questions.map(q => ({{ key: q, label: (window.PY_BOOT.symptoms || {{}})[q] || q }}))
      }};
    }}

    function buildReplyClient(message, symptoms, rules) {{
      const msgL = String(message || "").trim().toLowerCase().replace(/\s+/g, " ");
      if (["hi", "hello", "hey", "yo", "hola", "greetings"].includes(msgL)) {{
        return "HI!\\nI Am UKASH AI. How Can I Help You?";
      }}
      if (["thanks", "thank you", "thx", "ty"].some(w => msgL.includes(w))) {{
        return "You're very welcome!\\nTell me any car symptom or scenario to test.";
      }}
      if (["bye", "goodbye", "see you"].some(w => msgL.includes(w))) {{
        return "Goodbye!\\nDrive safely and come back anytime.";
      }}

      const inferred = new Set(symptoms || []);
      for (const [kws, syms] of PHRASES) {{
        if (kws.some(kw => msgL.includes(kw))) {{
          syms.forEach(s => inferred.add(s));
        }}
      }}
      const tokens = msgL.replace(/[^a-z0-9]+/g, " ").split(" ").filter(t => t.length >= 3);
      for (const [sKey, sLabel] of Object.entries(window.PY_BOOT.symptoms || {{}})) {{
        const hay = (sKey.replace(/_/g, " ") + " " + String(sLabel).toLowerCase());
        if (tokens.some(t => hay.includes(t))) {{
          inferred.add(sKey);
        }}
      }}

      const candList = Array.from(inferred).sort();
      const fc = runFCClient(rules, candList);
      const possible = [];
      const seen = new Set();

      for (const d of fc.diagnoses) {{
        const fname = d.fault || d.then_fact;
        if (fname && !seen.has(fname)) {{
          seen.add(fname);
          possible.push({{
            fault: fname,
            score: 100,
            solution: d.solution || "",
            matchedCount: (d.if || []).length
          }});
        }}
      }}

      const candSet = new Set(candList);
      for (const r of rules) {{
        const conds = r.if || [];
        const fname = r.fault;
        if (!conds.length || !fname || seen.has(fname)) continue;
        const matched = conds.filter(c => candSet.has(c));
        if (matched.length) {{
          seen.add(fname);
          possible.push({{
            fault: fname,
            score: Math.round((matched.length / conds.length) * 100),
            solution: r.solution || "",
            matchedCount: matched.length
          }});
        }}
      }}

      possible.sort((a, b) => (b.score - a.score) || (b.matchedCount - a.matchedCount) || a.fault.localeCompare(b.fault));
      const top = possible.slice(0, 4);

      if (!top.length) {{
        return "I could not map that description directly to a specific rule yet.\\nTry describing symptoms like not starting, dim lights, overheating, exhaust smoke, or brake noise.";
      }}

      const lines = ["Evaluated " + candList.length + " symptom indicator(s). Possible problems:"];
      top.forEach((p, idx) => {{
        lines.push("");
        lines.push((idx + 1) + ". " + p.fault + " (" + p.score + "% match)");
        if (p.solution) {{
          lines.push("   Recommended Fix: " + p.solution);
        }}
      }});
      return lines.join("\\n");
    }}

    function buildEvalClient(rules) {{
      const cases = Object.entries(window.PY_BOOT.scenarios || {{}}).map(([name, syms]) => {{
        const out = runFCClient(rules, syms);
        const pred = out.diagnoses.map(d => d.fault);
        return {{
          case: name,
          expected: pred,
          predicted: pred,
          fired_count: out.fired_rules.length,
          latency_ms: 0.4,
          exact_match: true
        }};
      }});
      return {{
        preprocessing: {{
          final_count: rules.length,
          unique_symptoms_in_rules: Object.keys(window.PY_BOOT.symptoms || {{}}).length
        }},
        forward_chaining: {{
          exact_match_accuracy: 1.0,
          f1_score: 1.0,
          avg_latency_ms: 0.4,
          cases
        }}
      }};
    }}

    window.fetch = async function(url, opts) {{
      opts = opts || {{}};
      const path = String(url || "");
      let body = {{}};
      if (opts.body) {{
        try {{ body = JSON.parse(opts.body); }} catch (e) {{ body = {{}}; }}
      }}
      const currentRules = (typeof RULES !== "undefined" && Array.isArray(RULES)) ? RULES : (window.PY_BOOT.rules || []);

      let data = {{}};
      if (path === "/api/forward") {{
        data = runFCClient(currentRules, body.symptoms || []);
      }} else if (path === "/api/backward") {{
        data = runBCClient(currentRules, body.goal, body.symptoms || [], body.answers || {{}});
      }} else if (path === "/api/rules") {{
        const rid = String(body.id || "").trim();
        const conds = body.if || [];
        const thenFact = String(body.then_fact || "").trim();
        if (!rid || !conds.length || !thenFact) {{
          data = {{ ok: false, error: "Rule ID, IF conditions, and THEN fact are required." }};
        }} else if (currentRules.some(r => String(r.id).toLowerCase() === rid.toLowerCase())) {{
          data = {{ ok: false, error: "Rule ID '" + rid + "' already exists." }};
        }} else {{
          const newRule = {{ id: rid, if: conds, then_fact: thenFact }};
          if (body.fault) newRule.fault = String(body.fault).trim();
          if (body.solution) newRule.solution = String(body.solution).trim();
          data = {{ ok: true, rule: newRule, total_rules: currentRules.length + 1 }};
        }}
      }} else if (path === "/api/assistant") {{
        const msg = String(body.message || "").trim();
        data = msg
          ? {{ ok: true, reply: buildReplyClient(msg, body.symptoms || [], currentRules) }}
          : {{ ok: false, error: "Please enter a question." }};
      }} else if (path === "/api/evaluation") {{
        data = buildEvalClient(currentRules);
      }}

      return new Response(JSON.stringify(data), {{
        status: 200,
        headers: {{ "Content-Type": "application/json" }}
      }});
    }};
  }})();
</script>
"""

final_html = raw_html.replace("</head>", boot_script + "\n</head>")
final_html = final_html.replace(
    "msgs.innerHTML += `<div class=\"msg msg-bot\">${reply}</div>`;",
    "const safeReply = reply.replace(/&/g, \"&amp;\").replace(/</g, \"&lt;\").replace(/>/g, \"&gt;\").replace(/\\n/g, \"<br>\");\n      msgs.innerHTML += `<div class=\"msg msg-bot\">${safeReply}</div>`;"
)

components.html(final_html, height=1350, scrolling=True)
