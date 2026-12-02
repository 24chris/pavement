"""Budget-constrained pavement projections for A006, A002 and A001."""
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
P_REPORTED = {
    "A006": np.array([
        [0.8713, 0.0947, 0.0189, 0.0151],
        [0, 0.5314, 0.1879, 0.2808],
        [0, 0, 0.1445, 0.8555],
        [0, 0, 0, 1],
    ]),
    "A002": np.array([
        [0.9110, 0.0589, 0.0159, 0.0142],
        [0, 0.4158, 0.2102, 0.3740],
        [0, 0, 0.1219, 0.8781],
        [0, 0, 0, 1],
    ]),
    "A001": np.array([
        [0.8856, 0.0585, 0.0343, 0.0216],
        [0, 0.2239, 0.3404, 0.4358],
        [0, 0, 0.2310, 0.7690],
        [0, 0, 0, 1],
    ]),
    "BM": np.array([
        [0.8828, 0.0744, 0.0246, 0.0182],
        [0, 0.3807, 0.2527, 0.3666],
        [0, 0, 0.1704, 0.8296],
        [0, 0, 0, 1],
    ]),
}

# Table 4-13: 2023 segment counts by condition state [Good, Fair, Poor, Bad]
INITIAL_2023 = {
    "A006": np.array([797, 101, 27, 21]),   # Kawempe-Luweero-Kafu, total 946
    "A002": np.array([611, 41, 17, 24]),    # Kibuye-Masaka (Kampala-Masaka corridor), total 693
    "A001": np.array([717, 68, 32, 22]),    # Lugazi-Jinja-Malaba, total 839
}



# ── Road physical / cost parameters ──
ROAD_LENGTH_KM = {"A006": 161.0, "A002": 127.0, "A001": 165.0}
ROAD_ESAL = {"A006": 390.16, "A002": 601.92, "A001": 833.50}

# Unit costs, USD '000 / km (Table 3-7), low-high traffic tier
PATCH_LOW, PATCH_HIGH = 8.4, 17.5
OVERLAY_LOW, OVERLAY_HIGH = 280.0, 497.5
ESAL_LOW, ESAL_HIGH = 390.16, 833.50


def unit_costs(esal):
    frac = np.clip((esal - ESAL_LOW) / (ESAL_HIGH - ESAL_LOW), 0, 1)
    patch = PATCH_LOW + frac * (PATCH_HIGH - PATCH_LOW)
    overlay = OVERLAY_LOW + frac * (OVERLAY_HIGH - OVERLAY_LOW)
    return patch, overlay  # USD '000 / km


DISCOUNT_RATE = 0.10
T = 10
ALPHA = 0.80  # minimum Good+Fair fraction
DEFICIT_PENALTY = 1.0e7  # Strong preference for minimizing serviceability shortfall.

# Funding scenarios (Table 3-9-ish)
SCENARIOS = {"Optimistic (100% Mt)": 1.00, "Realistic (44.6% Mt)": 0.446, "Pessimistic (30% Mt)": 0.30}

# Mt = UGX 2.868 billion / year for the sampled network (453 km); split by road length share.
MT_TOTAL_UGX = 2.868e9
TOTAL_SAMPLED_KM = 161.0 + 127.0 + 165.0
UGX_PER_USD = 3700.0  # ASSUMPTION -- not stated in the thesis draft, clearly flagged


def road_annual_budget_usd(road, scenario_frac):
    share = ROAD_LENGTH_KM[road] / TOTAL_SAMPLED_KM
    mt_road_ugx = MT_TOTAL_UGX * share
    mt_road_usd_thousand = (mt_road_ugx * scenario_frac) / UGX_PER_USD / 1000.0  # USD '000
    return mt_road_usd_thousand


def post_treatment_state(s, k):
    return max(1, s - k)


def allowed_k(s):
    return [0] if s == 4 else [0, 1, 2]


def normalized_transition(road):
    matrix = P_REPORTED[road]
    return matrix / matrix.sum(axis=1, keepdims=True)


def solve_msilum(road, scenario_frac, alpha=ALPHA, T=T, verbose=False):
    P = normalized_transition(road)
    n0 = INITIAL_2023[road].astype(float)
    N_total = n0.sum()
    avg_len = ROAD_LENGTH_KM[road] / N_total
    patch_unit, overlay_unit = unit_costs(ROAD_ESAL[road])
    cost_k = {0: 0.0, 1: patch_unit * avg_len, 2: overlay_unit * avg_len}  # USD '000 / segment

    # ── variable index map ──
    var_index = {}
    idx = 0
    for t in range(1, T + 1):
        for s in (1, 2, 3, 4):
            for k in allowed_k(s):
                var_index[(s, k, t)] = idx
                idx += 1
    # one deficit slack var per year
    deficit_index = {}
    for t in range(1, T + 1):
        deficit_index[t] = idx
        idx += 1
    n_vars = idx

    c = np.zeros(n_vars)
    for (s, k, t), j in var_index.items():
        rho_t = 1.0 / (1.0 + DISCOUNT_RATE) ** t
        c[j] = rho_t * cost_k[k]
    for t, j in deficit_index.items():
        c[j] = DEFICIT_PENALTY

    A_eq_rows, b_eq = [], []
    A_ub_rows, b_ub = [], []

    budget = road_annual_budget_usd(road, scenario_frac)

    for t in range(1, T + 1):
        # (1) conservation / flow constraint per state
        for s in (1, 2, 3, 4):
            row = np.zeros(n_vars)
            for k in allowed_k(s):
                row[var_index[(s, k, t)]] += 1.0
            if t == 1:
                rhs = (n0 @ P)[s - 1]
            else:
                rhs = 0.0
                for s0 in (1, 2, 3, 4):
                    for k0 in allowed_k(s0):
                        s_mid = post_treatment_state(s0, k0)
                        coeff = P[s_mid - 1, s - 1]
                        if coeff != 0.0:
                            row[var_index[(s0, k0, t - 1)]] -= coeff
            A_eq_rows.append(row)
            b_eq.append(rhs)

        # (2) budget constraint
        row = np.zeros(n_vars)
        for s in (1, 2, 3):
            for k in (1, 2):
                row[var_index[(s, k, t)]] += cost_k[k]
        A_ub_rows.append(row)
        b_ub.append(budget)

        # (3) soft minimum-performance constraint:
        #     (Good[t]+Fair[t]) + deficit[t] >= alpha * N_total
        #  -> -(Good[t]+Fair[t]) - deficit[t] <= -alpha*N_total
        row = np.zeros(n_vars)
        for s in (1, 2, 3, 4):
            for k in allowed_k(s):
                if post_treatment_state(s, k) <= 2:
                    row[var_index[(s, k, t)]] -= 1.0
        row[deficit_index[t]] -= 1.0
        A_ub_rows.append(row)
        b_ub.append(-alpha * N_total)

    A_eq = np.array(A_eq_rows)
    b_eq = np.array(b_eq)
    A_ub = np.array(A_ub_rows)
    b_ub = np.array(b_ub)

    integrality = np.zeros(n_vars)  # expected segment flows are fractional
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, N_total)
    bounds = Bounds(lb, ub)

    constraints = [
        LinearConstraint(A_eq, b_eq, b_eq),
        LinearConstraint(A_ub, -np.inf, b_ub),
    ]

    res = milp(c=c, constraints=constraints, integrality=integrality, bounds=bounds)
    if verbose:
        print(road, scenario_frac, res.status, res.message)
    return res, var_index, deficit_index, cost_k, N_total, budget

BASE_YEAR = 2023
CSV_NAME = "MSLIM_Budget_Scenarios_2023-2033.csv"


def run_budget_scenarios():
    """Return annual post-treatment results and the Do-Nothing baseline."""
    rows = []
    for road, initial in INITIAL_2023.items():
        length = ROAD_LENGTH_KM[road]
        count = initial.sum()
        for scenario, fraction in {"Do-Nothing": 0.0, **SCENARIOS}.items():
            result, variables, deficits, costs, _, budget = solve_msilum(road, fraction)
            if not result.success:
                raise RuntimeError(f"{road}, {scenario}: {result.message}")
            for t in range(T + 1):
                condition = initial.astype(float).copy() if t == 0 else np.zeros(4)
                treated = np.zeros(3)
                spend = 0.0
                for (s, k, year), index in variables.items():
                    if year == t:
                        value = result.x[index]
                        condition[post_treatment_state(s, k) - 1] += value
                        treated[k] += value
                        spend += costs[k] * value
                annual_budget = budget if t else 0
                assert abs(sum(condition) - count) < 1e-6
                assert spend - annual_budget < 1e-6
                if t:
                    assert abs(treated.sum() - count) < 1e-6
                    assert abs(max(0, ALPHA * count - sum(condition[:2])) - result.x[deficits[t]]) < 1e-6
                row = {"Corridor": road, "Scenario": scenario, "Funding fraction": fraction, "Year": BASE_YEAR + t,
                       "Corridor length km": length, "Segment count": count, "Mean segment length km": length / count,
                       "Annual cap UGX": annual_budget * UGX_PER_USD * 1000,
                       "Annual cap UGX per modeled segment": annual_budget * UGX_PER_USD * 1000 / count,
                       "Patching cost UGX per treated segment": costs[1] * UGX_PER_USD * 1000,
                       "Overlay cost UGX per treated segment": costs[2] * UGX_PER_USD * 1000,
                       "Spend UGX": spend * UGX_PER_USD * 1000,
                       "Unspent UGX": max(0, annual_budget - spend) * UGX_PER_USD * 1000,
                       "Discounted spend UGX (2023 base)": spend * UGX_PER_USD * 1000 / (1 + DISCOUNT_RATE) ** t,
                       "Untreated segment equivalents": treated[0] if t else count,
                       "Patched segment equivalents": treated[1], "Overlaid segment equivalents": treated[2],
                       **dict(zip(("Good", "Fair", "Poor", "Bad"), condition)),
                       "Good + Fair percent": 100 * sum(condition[:2]) / count,
                       "Bad percent": 100 * condition[3] / count,
                       "Shortfall below 80 percent (pp)": max(0, 80 - 100 * sum(condition[:2]) / count)}
                rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = run_budget_scenarios()
    results.to_csv(CSV_NAME, index=False, float_format="%.6f")
    summary = results.loc[results["Year"] == BASE_YEAR + T, [
        "Corridor", "Scenario", "Annual cap UGX", "Good + Fair percent", "Bad percent"
    ]]
    print(summary.round(2).to_string(index=False))
    print(f"\nWrote {len(results)} annual records to {CSV_NAME}.")
