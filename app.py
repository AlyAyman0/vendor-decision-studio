from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Vendor Decision Studio", page_icon="V", layout="wide")

# Restrained warm-paper, ink, and sage palette.
INK = "#24302B"
SAGE = "#557466"
GOLD = "#A77B42"

st.markdown(
    """
    <style>
    .stApp { background: #F5F4EF; color: #24302B; }
    [data-testid="stHeader"] { background: rgba(245,244,239,.94); }
    .block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem; }
    .hero { background: #E8ECE5; border: 1px solid #D8DED6; border-radius: 16px;
            padding: 1.35rem 1.55rem; margin-bottom: 1.25rem; }
    .hero h1 { color: #24302B; margin: 0; font-size: 2rem; letter-spacing: -.025em; }
    .hero p { color: #5E6A63; margin: .4rem 0 0; font-size: 1rem; }
    .step-kicker { color: #557466; font-size: .78rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
    div.stButton > button[kind="primary"] { background: #557466; border-color: #557466; }
    div.stButton > button { border-radius: 9px; }
    [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E4E3DC; border-radius: 12px; padding: 1rem; }
    </style>
    <div class="hero"><h1>Vendor Decision Studio</h1>
    <p>A guided supplier comparison using the Weighted Decision Matrix and TOPSIS.</p></div>
    """,
    unsafe_allow_html=True,
)

STEPS = ["Alternatives", "Criteria", "Scores", "Results"]


def init_state() -> None:
    if "step" not in st.session_state:
        st.session_state.step = 1
    if "alternatives" not in st.session_state:
        st.session_state.alternatives = ["", ""]
    elif isinstance(st.session_state.alternatives, pd.DataFrame):
        st.session_state.alternatives = st.session_state.alternatives.get("Alternative", pd.Series(dtype=str)).fillna("").astype(str).tolist()
    if "criteria_config" not in st.session_state:
        st.session_state.criteria_config = pd.DataFrame({
            "Criterion": ["Criterion 1", "Criterion 2"],
            "Weight (%)": [50.0, 50.0],
            "Direction": ["Benefit", "Benefit"],
        })
    if "scores" not in st.session_state:
        st.session_state.scores = pd.DataFrame(columns=["Alternative"])


def calculate(matrix: pd.DataFrame, config: pd.DataFrame) -> dict[str, Any]:
    alternatives = matrix["Alternative"].tolist()
    criteria = config["Criterion"].tolist()
    x = matrix[criteria].astype(float).to_numpy()
    weights = config["Weight (%)"].astype(float).to_numpy()
    weights = weights / weights.sum()
    benefit = config["Direction"].eq("Benefit").to_numpy()

    # Weighted Decision Matrix: 0..1 min-max score, reversed for cost criteria.
    low, high = x.min(axis=0), x.max(axis=0)
    span = high - low
    normalized = np.divide(x - low, span, out=np.ones_like(x), where=span != 0)
    normalized[:, ~benefit] = 1 - normalized[:, ~benefit]
    contributions = normalized * weights
    dm_scores = contributions.sum(axis=1)

    # TOPSIS: vector normalization, weights, ideal profiles, and Euclidean distances.
    norms = np.linalg.norm(x, axis=0)
    r = np.divide(x, norms, out=np.zeros_like(x), where=norms != 0)
    weighted = r * weights
    ideal = np.where(benefit, weighted.max(axis=0), weighted.min(axis=0))
    anti = np.where(benefit, weighted.min(axis=0), weighted.max(axis=0))
    d_plus = np.linalg.norm(weighted - ideal, axis=1)
    d_minus = np.linalg.norm(weighted - anti, axis=1)
    closeness = np.divide(d_minus, d_plus + d_minus, out=np.zeros_like(d_minus), where=(d_plus + d_minus) != 0)

    results = pd.DataFrame({
        "Alternative": alternatives,
        "Decision Matrix score": dm_scores,
        "Decision Matrix rank": pd.Series(dm_scores).rank(ascending=False, method="min").astype(int),
        "TOPSIS score": closeness,
        "TOPSIS rank": pd.Series(closeness).rank(ascending=False, method="min").astype(int),
        "Distance to ideal": d_plus,
        "Distance to anti-ideal": d_minus,
    })
    results["Rank difference"] = (results["Decision Matrix rank"] - results["TOPSIS rank"]).abs()
    return {
        "results": results.sort_values("TOPSIS rank"),
        "contributions": pd.DataFrame(contributions, index=alternatives, columns=criteria),
        "normalized": pd.DataFrame(normalized, index=alternatives, columns=criteria),
        "weights": weights,
    }


def step_header(step: int) -> None:
    st.progress(step / len(STEPS), text=f"Step {step} of {len(STEPS)}  ·  {STEPS[step - 1]}")
    cols = st.columns(len(STEPS))
    for index, (col, label) in enumerate(zip(cols, STEPS), start=1):
        with col:
            if index < step:
                st.markdown(f"✓  **{label}**")
            elif index == step:
                st.markdown(f"**{index:02d}  {label}**")
            else:
                st.caption(f"{index:02d}  {label}")


def go_back() -> None:
    st.session_state.step = max(1, st.session_state.step - 1)


def go_forward(target: int) -> None:
    st.session_state.step = target


init_state()
with st.sidebar:
    st.markdown("### Supplier evaluation")
    st.divider()
    st.caption("Enter suppliers, criteria, weights, and scores. Compare both methods at the end.")
    if st.button("Start a new decision", use_container_width=True):
        for key in ["step", "alternatives", "criteria_config", "scores"]:
            st.session_state.pop(key, None)
        st.rerun()

step_header(st.session_state.step)
st.divider()

# STEP 1 · ALTERNATIVES -------------------------------------------------------
if st.session_state.step == 1:
    st.markdown("<div class='step-kicker'>Step 1</div>", unsafe_allow_html=True)
    st.header("Enter supplier names")
    st.write("Type each supplier into a field below. Add another field when you need it.")
    names = []
    for index, current_name in enumerate(st.session_state.alternatives):
        names.append(st.text_input(
            f"Supplier {index + 1}",
            value=current_name,
            placeholder=f"Enter supplier {index + 1} name",
            key=f"supplier_name_{index}",
        ))
    st.session_state.alternatives = names
    add_col, remove_col, _ = st.columns([1.4, 1.7, 2.9])
    with add_col:
        if st.button("＋ Add supplier", use_container_width=True):
            st.session_state.alternatives = names + [""]
            st.rerun()
    with remove_col:
        if st.button("− Remove last", disabled=len(names) <= 2, use_container_width=True):
            st.session_state.alternatives = names[:-1]
            st.rerun()
    filled_names = [name.strip() for name in names if name.strip()]
    ready = len(filled_names) >= 2 and len(filled_names) == len(set(filled_names))
    if len(filled_names) >= 2 and len(filled_names) != len(set(filled_names)):
        st.error("Each supplier name must be unique.")
    elif len(filled_names) < 2:
        st.info("Add at least two supplier names to continue.")
    back, _, nxt = st.columns([1, 4, 1])
    with back:
        st.button("← Back", on_click=go_back, use_container_width=True)
    with nxt:
        if st.button("Continue →", type="primary", use_container_width=True, disabled=not ready):
            go_forward(2)
            st.rerun()

# STEP 2 · CRITERIA -----------------------------------------------------------
elif st.session_state.step == 2:
    st.markdown("<div class='step-kicker'>Step 2</div>", unsafe_allow_html=True)
    st.header("Choose your criteria")
    st.write("Name each criterion, set its importance weight, and choose whether a higher or lower value is better.")
    edited_rows = []
    st.caption("Criterion name                         Weight (%)                 Better when")
    for index, row in st.session_state.criteria_config.iterrows():
        name_col, weight_col, direction_col = st.columns([2.2, 1, 1.25])
        with name_col:
            criterion_name = st.text_input("Criterion", value=str(row["Criterion"]), key=f"criterion_name_{index}", label_visibility="collapsed", placeholder=f"Criterion {index + 1}")
        with weight_col:
            criterion_weight = st.number_input("Weight (%)", min_value=0.0, max_value=1000000.0, value=float(row["Weight (%)"]), step=1.0, key=f"criterion_weight_{index}", label_visibility="collapsed")
        with direction_col:
            criterion_direction = st.selectbox("Direction", ["Benefit", "Cost"], index=0 if row["Direction"] == "Benefit" else 1, key=f"criterion_direction_{index}", label_visibility="collapsed")
        edited_rows.append({"Criterion": criterion_name, "Weight (%)": criterion_weight, "Direction": criterion_direction})
    st.session_state.criteria_config = pd.DataFrame(edited_rows)
    add_col, remove_col, _ = st.columns([1.4, 1.7, 2.9])
    with add_col:
        if st.button("＋ Add criterion", use_container_width=True):
            st.session_state.criteria_config = pd.concat([st.session_state.criteria_config, pd.DataFrame([{"Criterion": "", "Weight (%)": 0.0, "Direction": "Benefit"}])], ignore_index=True)
            st.rerun()
    with remove_col:
        if st.button("− Remove last", disabled=len(edited_rows) <= 2, use_container_width=True):
            st.session_state.criteria_config = st.session_state.criteria_config.iloc[:-1].reset_index(drop=True)
            st.rerun()
    config = st.session_state.criteria_config
    weights = pd.to_numeric(config["Weight (%)"], errors="coerce").fillna(0)
    criterion_names = config["Criterion"].fillna("").astype(str).str.strip().tolist()
    valid_criteria = len(criterion_names) >= 2 and all(criterion_names) and len(criterion_names) == len(set(criterion_names)) and weights.sum() > 0
    if len(criterion_names) < 2:
        st.info("Add at least two criteria.")
    elif any(not name for name in criterion_names):
        st.error("Every criterion needs a name.")
    elif len(criterion_names) != len(set(criterion_names)):
        st.error("Criterion names must be unique.")
    elif weights.sum() <= 0:
        st.error("The total weight must be greater than zero.")
    else:
        st.caption(f"Current weights total {weights.sum():g}; the app will normalize them automatically.")
    back, _, nxt = st.columns([1, 4, 1])
    with back:
        st.button("← Back", on_click=go_back, use_container_width=True)
    with nxt:
        if st.button("Continue →", type="primary", use_container_width=True, disabled=not valid_criteria):
            go_forward(3)
            st.rerun()

# STEP 3 · SCORES -------------------------------------------------------------
elif st.session_state.step == 3:
    st.markdown("<div class='step-kicker'>Step 3</div>", unsafe_allow_html=True)
    st.header("Enter the scores")
    st.write("Fill in how each supplier performs on every criterion. Use consistent units for each column.")
    alternatives = [name.strip() for name in st.session_state.alternatives if name.strip()]
    config = st.session_state.criteria_config.copy()
    config["Criterion"] = config["Criterion"].astype(str).str.strip()
    criteria = config["Criterion"].tolist()

    old_scores = st.session_state.scores.copy()
    if "Alternative" in old_scores.columns:
        old_scores = old_scores.drop_duplicates("Alternative").set_index("Alternative")
    else:
        old_scores = pd.DataFrame(index=[])
    score_rows = []
    for alt_index, alternative in enumerate(alternatives):
        with st.container(border=True):
            st.markdown(f"#### {alternative}")
            criterion_columns = st.columns(min(3, len(criteria)))
            row_values = {"Alternative": alternative}
            for criterion_index, criterion in enumerate(criteria):
                with criterion_columns[criterion_index % len(criterion_columns)]:
                    previous = old_scores.at[alternative, criterion] if alternative in old_scores.index and criterion in old_scores.columns else 0.0
                    row_values[criterion] = st.number_input(
                        criterion,
                        min_value=0.0,
                        value=float(previous) if pd.notna(previous) else 0.0,
                        step=0.1,
                        format="%.2f",
                        key=f"score_{alt_index}_{criterion_index}",
                    )
            score_rows.append(row_values)
    edited_scores = pd.DataFrame(score_rows, columns=["Alternative", *criteria])
    st.session_state.scores = edited_scores.copy()
    ready_scores = edited_scores[criteria].notna().all().all()
    back, _, nxt = st.columns([1, 4, 1])
    with back:
        st.button("← Back", on_click=go_back, use_container_width=True)
    with nxt:
        if st.button("Calculate results →", type="primary", use_container_width=True, disabled=not ready_scores):
            go_forward(4)
            st.rerun()

# STEP 4 · RESULTS ------------------------------------------------------------
else:
    st.markdown("<div class='step-kicker'>Step 4</div>", unsafe_allow_html=True)
    st.header("Results and recommendation")
    st.caption("Comparison based on the supplier scores, criterion directions, and weights you entered.")
    config = st.session_state.criteria_config.copy()
    config["Criterion"] = config["Criterion"].astype(str).str.strip()
    config["Weight (%)"] = pd.to_numeric(config["Weight (%)"], errors="coerce").fillna(0)
    score_frame = st.session_state.scores.copy()
    matrix = score_frame[["Alternative", *config["Criterion"].tolist()]].copy()
    result_data = calculate(matrix, config)
    results = result_data["results"]
    dm_winner = results.loc[results["Decision Matrix rank"].idxmin(), "Alternative"]
    topsis_winner = results.loc[results["TOPSIS rank"].idxmin(), "Alternative"]
    agreement = dm_winner == topsis_winner
    dm_score = results.loc[results["Alternative"].eq(dm_winner), "Decision Matrix score"].iloc[0]
    top_score = results.loc[results["Alternative"].eq(topsis_winner), "TOPSIS score"].iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Decision Matrix recommendation", dm_winner, f"Score {dm_score:.3f} / 1")
    m2.metric("TOPSIS recommendation", topsis_winner, f"Closeness {top_score:.3f}")
    m3.metric("Method agreement", "Same supplier" if agreement else "Different suppliers")
    if agreement:
        st.success(f"Both methods rank **{dm_winner}** first.")
    else:
        st.info(f"The methods differ: the Decision Matrix ranks **{dm_winner}** first and TOPSIS ranks **{topsis_winner}** first. Review their criterion contributions and distances before deciding.")

    chart_data = results.melt(id_vars="Alternative", value_vars=["Decision Matrix score", "TOPSIS score"], var_name="Method", value_name="Score")
    fig = px.bar(chart_data, x="Alternative", y="Score", color="Method", barmode="group", range_y=[0, 1.08],
        text_auto=".3f", color_discrete_map={"Decision Matrix score": SAGE, "TOPSIS score": GOLD})
    fig.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)", font_color=INK,
        legend_title_text="", margin=dict(t=20, b=16), yaxis_title="Score (higher is better)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Ranking comparison")
    st.dataframe(results[["Alternative", "Decision Matrix score", "Decision Matrix rank", "TOPSIS score", "TOPSIS rank", "Rank difference"]],
        hide_index=True, use_container_width=True,
        column_config={"Decision Matrix score": st.column_config.NumberColumn(format="%.4f"), "TOPSIS score": st.column_config.NumberColumn(format="%.4f")})
    with st.expander("How the two methods calculated these results"):
        st.markdown("**Weighted Decision Matrix**")
        st.write("Each criterion is min-max scaled to 0–1; cost criteria are reversed. The scaled values are multiplied by normalized weights and added. The highest total ranks first.")
        st.latex(r"S_i = \sum_{j=1}^{n} w_j r_{ij}, \qquad \sum_j w_j = 1")
        contributions = result_data["contributions"].copy()
        contributions.insert(0, "Alternative", contributions.index)
        contributions["Total"] = result_data["contributions"].sum(axis=1).values
        st.dataframe(contributions.reset_index(drop=True).style.format(precision=3), hide_index=True, use_container_width=True)
        st.markdown("**TOPSIS**")
        st.write("TOPSIS vector-normalizes the values, applies the weights, then measures each supplier's distance to the ideal and anti-ideal profiles. Higher relative closeness is better.")
        st.latex(r"C_i = \frac{D_i^-}{D_i^+ + D_i^-}")
        st.dataframe(results[["Alternative", "Distance to ideal", "Distance to anti-ideal", "TOPSIS score"]].style.format(precision=4), hide_index=True, use_container_width=True)
    st.caption("Decision support only: check the entered data, supplier requirements, and business context before selecting a supplier.")
    back, _, restart = st.columns([1, 4, 1])
    with back:
        st.button("← Edit scores", on_click=go_back, use_container_width=True)
    with restart:
        if st.button("New decision", type="primary", use_container_width=True):
            for key in ["step", "alternatives", "criteria_config", "scores"]:
                st.session_state.pop(key, None)
            st.rerun()
