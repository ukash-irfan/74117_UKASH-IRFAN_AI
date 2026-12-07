def forward_chaining(rules, initial_symptoms):
    facts = set(s.strip() for s in (initial_symptoms or []) if s and s.strip())
    fired_items = []
    fired_ids = set()
    diagnoses = []

    changed = True
    while changed:
        changed = False
        for rule in rules or []:
            rid = rule.get("id")
            if rid in fired_ids:
                continue
            conds = rule.get("if") or []
            if conds and all(c in facts for c in conds):
                then_fact = rule.get("then_fact")
                newly_derived = bool(then_fact and then_fact not in facts)
                if then_fact:
                    facts.add(then_fact)
                fired_ids.add(rid)
                fired_items.append({
                    "rule": rule,
                    "newly_derived": newly_derived,
                })
                if rule.get("fault"):
                    diagnoses.append(rule)
                changed = True

    return facts, fired_items, diagnoses


def backward_chaining(rules, goal, initial_symptoms=None, answers=None):
    known_yes = set(s.strip() for s in (initial_symptoms or []) if s and s.strip())
    known_no = set()
    for k, v in (answers or {}).items():
        ans = str(v or "").strip().lower()
        if ans in {"yes", "y", "true", "1"}:
            known_yes.add(k)
        elif ans in {"no", "n", "false", "0"}:
            known_no.add(k)

    trace = []
    chain_rules = []
    chain_rule_ids = set()
    questions = []
    visited = set()

    rules_by_conclusion = {}
    for r in rules or []:
        tf = r.get("then_fact")
        if tf:
            rules_by_conclusion.setdefault(tf, []).append(r)

    def prove(target, depth=0):
        indent = "  " * depth
        if target in known_yes:
            trace.append(f"{indent}[TRUE] {target} is confirmed.")
            return True
        if target in known_no:
            trace.append(f"{indent}[FALSE] {target} was ruled out.")
            return False
        if target in visited:
            trace.append(f"{indent}[SKIP] Already visited {target}.")
            return False

        visited.add(target)
        matching_rules = rules_by_conclusion.get(target, [])
        if not matching_rules:
            trace.append(f"{indent}[ASK] Need user confirmation for symptom: {target}")
            if target not in questions:
                questions.append(target)
            visited.remove(target)
            return False

        for rule in matching_rules:
            rid = rule.get("id", "?")
            conds = rule.get("if") or []
            trace.append(f"{indent}Trying rule {rid}: IF ({' AND '.join(conds)}) THEN {target}")
            all_ok = True
            for cond in conds:
                if not prove(cond, depth + 1):
                    all_ok = False
            if all_ok:
                known_yes.add(target)
                if rid not in chain_rule_ids:
                    chain_rule_ids.add(rid)
                    chain_rules.append(rule)
                trace.append(f"{indent}[PROVEN] Goal {target} satisfied via {rid}.")
                visited.remove(target)
                return True

        visited.remove(target)
        return False

    proven = prove(goal, 0)
    return proven, trace, chain_rules, questions
