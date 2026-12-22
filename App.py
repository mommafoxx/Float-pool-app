import json
import os
from datetime import datetime
import pandas as pd
import streamlit as st
from ortools.sat.python import cp_model

st.set_page_config(page_title="Float Pool Assigner", page_icon="🏥", layout="centered")

DATA_FILE = "float_pool_state.json"

# ==============================================================================
# 1. DEFAULT UNITS & ROSTER (PRE-LOADED FROM YOUR SHEET & VOICE NOTES)
# ==============================================================================
TIER_1_UNITS = [
    "STICU", "MICU", "NNICU", "TCV ICU", "CCU",
    "6 North", "5 North", "8 West", "ED Support"
]

TIER_2_UNITS = [
    "3 East", "3 Central", "3 North", "3 West",
    "4 East", "4 Central", "4 West", "4 North",
    "5 Central", "5 West", "6 Central", "6 West", "2 North"
]

ALL_UNITS = TIER_1_UNITS + TIER_2_UNITS

DEFAULT_NURSES = [
    {
        "id": "Erin N", "role": "STAFF",
        "preferred": ["ED Support", "NNICU"], "avoid": ["TCV ICU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 1
    },
    {
        "id": "Jess Z", "role": "STAFF",
        "preferred": ["ED Support", "MICU"], "avoid": ["TCV ICU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 2
    },
    {
        "id": "Lovely G", "role": "STAFF",
        "preferred": ["MICU"], "avoid": ["CCU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 3
    },
    {
        "id": "Rachel B", "role": "STAFF",
        "preferred": ["MICU", "NNICU"], "avoid": ["TCV ICU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 4
    },
    {
        "id": "Kevin", "role": "STAFF",
        "preferred": [], "avoid": [],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 5
    },
    {
        "id": "Mashuq", "role": "STAFF",
        "preferred": ["CCU"], "avoid": ["TCV ICU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 6
    },
    {
        "id": "Laura M", "role": "TRAVELER",
        "preferred": ["NNICU", "6 North", "5 North"], "avoid": ["CCU", "MICU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 7
    },
    {
        "id": "Laura L", "role": "TRAVELER",
        "preferred": ["6 North"], "avoid": ["5 North"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 8
    },
    {
        "id": "Jett D", "role": "TRAVELER",
        "preferred": ["MICU"], "avoid": ["CCU"],
        "history": [], "tier3_30d": 0, "tier1_30d": 0, "total_30d": 0, "queue": 9
    },
]

# ==============================================================================
# 2. STATE PERSISTENCE (TRACKS FLOATS MOVING FORWARD)
# ==============================================================================
def load_state():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {"nurses": DEFAULT_NURSES, "shift_logs": []}

def save_state(state):
    with open(DATA_FILE, "w") as f:
        json.dump(state, f, indent=2)

if "app_state" not in st.session_state:
    st.session_state.app_state = load_state()

state = st.session_state.app_state

# ==============================================================================
# 3. OPTIMIZATION SOLVER (GOOGLE OR-TOOLS)
# ==============================================================================
def run_solver(active_nurses, extra_shift_ids, unit_needs, locked_pairs):
    model = cp_model.CpModel()
    SCALE = 100
    needed_units = [u for u, count in unit_needs.items() if count > 0]

    if not active_nurses or not needed_units:
        return None, "Select at least 1 working nurse and 1 unit need."

    total_slots = sum(unit_needs[u] for u in needed_units)
    if total_slots > len(active_nurses):
        return None, f"You requested {total_slots} slots, but only {len(active_nurses)} nurses are checked in."

    assign = {}
    for n in active_nurses:
        for u in needed_units:
            assign[(n["id"], u)] = model.NewBoolVar(f"x_{n['id']}_{u}")

    # Hard Constraint 1: Max 1 unit per nurse
    for n in active_nurses:
        model.Add(sum(assign[(n["id"], u)] for u in needed_units) <= 1)

    # Hard Constraint 2: Exact headcount per unit
    for u in needed_units:
        model.Add(sum(assign[(n["id"], u)] for n in active_nurses) == unit_needs[u])

    # Hard Constraint 3: Day-of Manual Lock-Ins (e.g., Resource/RST or continuity)
    for n_id, locked_u in locked_pairs.items():
        if locked_u in needed_units and any(n["id"] == n_id for n in active_nurses):
            model.Add(assign[(n_id, locked_u)] == 1)

    # Hard Constraint 4: Never send Core Staff to a Disliked unit twice in a row (unless no other option)
    for u in needed_units:
        fresh_nurses = [
            n for n in active_nurses
            if not n["history"] or n["history"][-1] not in n["avoid"]
        ]
        if fresh_nurses:
            for n in active_nurses:
                if n["role"] == "STAFF" and u in n["avoid"]:
                    if n["history"] and n["history"][-1] in n["avoid"]:
                        if locked_pairs.get(n["id"]) != u:
                            model.Add(assign[(n["id"], u)] == 0)

    objective_terms = []
    reason_lookup = {}

    for n in active_nurses:
        mult = 1.0 if n["role"] == "STAFF" else 0.2
        hist = n["history"]
        last_u = hist[-1] if len(hist) >= 1 else None
        prev_u = hist[-2] if len(hist) >= 2 else None

        for u in needed_units:
            reasons = []
            # Tier 1 Mandatory Priority (+1000 so Tier 1 always fills before Tier 2)
            tier_bonus = 1000.0 if u in TIER_1_UNITS else 0.0

            # Base Affinity
            if u in n["preferred"]:
                base = 10.0
                reasons.append(f"Preferred (+{10*mult:g})")
            elif u in n["avoid"]:
                base = -10.0
                reasons.append(f"Low Pref ({-10*mult:g})")
            else:
                base = 0.0
                reasons.append("Neutral (0)")

            score = tier_bonus + (base * mult)

            # Fairness Ledger (Recovery from disliked units)
            if base >= 0:
                if last_u and last_u in n["avoid"]:
                    score += 25.0
                    reasons.append("Recovery Bonus (+25 after disliked unit)")
                elif prev_u and prev_u in n["avoid"]:
                    score += 12.0
                    reasons.append("Recovery Bonus (+12)")

            # Back-to-back favorite penalty
            if base == 10.0 and last_u and last_u in n["preferred"]:
                score -= 15.0
                reasons.append("Recent Favorite (-15)")

            # Anti-Repeat Variety
            recent_10 = hist[-10:]
            if last_u == u:
                score -= 20.0
                reasons.append("Same as last shift (-20)")
            if recent_10.count(u) >= 3:
                score -= 15.0
                reasons.append("3+ times in 10 shifts (-15)")
            if u not in recent_10 and hist:
                score += 8.0
                reasons.append("Fresh unit rotation (+8)")

            # Tier 2 Overflow Protection (Avoid sending same nurse to Tier 2 back-to-back)
            if u in TIER_2_UNITS and last_u in TIER_2_UNITS:
                score -= 25.0
                reasons.append("Back-to-back Tier 2 penalty (-25)")

            # 4-Step Tie-Breaker Ladder
            tie = 0.0
            if base == 10.0:
                tie += n["tier3_30d"] * 0.10
                pct_fav = (n["tier1_30d"] / n["total_30d"] * 100) if n["total_30d"] > 0 else 0
                tie += (100 - pct_fav) * 0.001
                if n["id"] in extra_shift_ids:
                    tie += 0.05
                    reasons.append("Extra shift priority")
                tie += n["queue"] * 0.0001

            reason_lookup[(n["id"], u)] = " | ".join(reasons)
            objective_terms.append(assign[(n["id"], u)] * int(round((score + tie) * SCALE)))

    model.Maximize(sum(objective_terms))
    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        results = []
        for u in needed_units:
            for n in active_nurses:
                if solver.Value(assign[(n["id"], u)]) == 1:
                    results.append({
                        "Unit": u,
                        "Tier": "Tier 1" if u in TIER_1_UNITS else "Tier 2",
                        "Nurse": n["id"],
                        "Role": n["role"],
                        "Why": reason_lookup[(n["id"], u)]
                    })
        return results, None
    return None, "No valid assignment found. Check manual lock-ins vs. unit headcounts."

# ==============================================================================
# 4. MOBILE-FRIENDLY UI TABS
# ==============================================================================
st.title("🏥 Float Pool Shift Assigner")

tab_shift, tab_roster, tab_history = st.tabs(["📋 Day-Of Shift", "👩‍⚕️ Roster & Prefs", "📊 Float History"])

with tab_shift:
    st.subheader("1. Who is Working Today?")
    active_nurses = []
    extra_shift_ids = []
    locked_pairs = {}

    cols = st.columns(2)
    for idx, n in enumerate(state["nurses"]):
        with cols[idx % 2]:
            badge = "⭐ Staff" if n["role"] == "STAFF" else "🧳 Traveler"
            working = st.checkbox(f"**{n['id']}** ({badge})", value=True, key=f"work_{n['id']}")
            if working:
                active_nurses.append(n)
                c1, c2 = st.columns([1, 1.3])
                with c1:
                    if st.checkbox("Extra shift", key=f"ext_{n['id']}"):
                        extra_shift_ids.append(n["id"])
                with c2:
                    lock = st.selectbox(
                        "Lock unit", ["Auto"] + ALL_UNITS,
