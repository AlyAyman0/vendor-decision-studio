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

STEPS = ["Decision", "Alternatives", "Criteria", "Scores", "Results"]


def init_state() -> None:
    if "step" not in st.session_state:
        st.session_state.step = 1
    if "company" not in st.session_state:
        st.session_state.company = ""
    if "problem" not in st.session_state:
        st.session_state.problem = ""
    if "alternatives" not in st.session_state:
        st.session_state.alternatives = pd.DataFrame({"Alternative": ["", ""]})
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


def clean_names(frame: pd.DataFrame, column: str) -> list[str]:
    return frame[column].fillna("").astype(str).str.strip().tolist()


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
    st.markdown("### Your decision")
    if st.session_state.company:
        st.write(st.session_state.company)
    if st.session_state.problem:
        st.caption(st.session_state.problem)
    st.divider()
    st.caption("Enter your data one step at a time. The comparison appears after the score matrix is complete.")
    if st.button("Start a new decision", use_container_width=True):
        for key in ["step", "company", "problem", "alternatives", "criteria_config", "scores"]:
            st.session_state.pop(key, None)
        st.rerun()

step_header(st.session_state.step)
st.divider()

# STEP 1 ---------------------------------------------------------------------
if st.session_state.step == 1:
    st.markdown("<div class='step-kicker'>Step 1</div>", unsafe_allow_html=True)
    st.header("What decision are you making?")
    st.write("Add a little context. These details label the results page.")
    with st.form("decision_form"):
        company = st.text_input("Organization or project", value=st.session_state.company, placeholder="e.g. Northstar Manufacturing")
        problem = st.text_input("Decision question", value=st.session_state.problem, placeholder="e.g. Choose a supplier for the new production line")
        submitted = st.form_submit_button("Continue to alternatives", type="primary", use_container_width=True)
    if submitted:
        st.session_state.company = company.strip()
        st.session_state.problem = problem.strip()
        go_forward(2)
        st.rerun()

# STEP 2 ---------------------------------------------------------------------
elif st.session_state.step == 2:
    st.markdown("<div class='step-kicker'>Step 2</div>", unsafe_allow_html=True)
    st.header("Name the alternatives")
    st.write("Enter every supplier you want to compare. Add or remove rows in the table.")
    alternatives = st.data_editor(
        st.session_state.alternatives,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key="alternatives_editor",
        column_config={"Alternative": st.column_config.TextColumn("Supplier / alternative name", required=True)},
    )
    st.session_state.alternatives = alternatives
    names = clean_names(alternatives, "Alternative")
    ready = len([n for n in names if n]) >= 2 and len([n for n in names if n]) == len(set(n for n in names if n))
    if len([n for n in names if n]) >= 2 and len([n for n in names if n]) != len(set(n for n in names if n)):
        st.error("Each supplier name must be unique.")
    elif len([n for n in names if n]) < 2:
        st.info("Add at least two supplier names to continue.")
    back, _, nxt = st.columns([1, 4, 1])
    with back:
        st.button("← Back", on_click=go_back, use_container_width=True)
    with nxt:
        if st.button("Continue →", type="primary", use_container_width=True, disabled=not ready):
            go_forward(3)
            st.rerun()

# STEP 3 ---------------------------------------------------------------------
elif st.session_state.step == 3:
    st.markdown("<div class='step-kicker'>Step 3</div>", unsafe_allow_html=True)
    st.header("Choose your criteria")
    st.write("Name what matters, give each criterion a weight, and mark it as a benefit or a cost.")
    config = st.data_editor(
        st.session_state.criteria_config,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        key="criteria_editor",
        column_config={
            "Criterion": st.column_config.TextColumn("Criterion", required=True),
            "Weight (%)": st.column_config.NumberColumn("Importance weight", min_value=0.0, step=1.0, format="%.1f"),
            "Direction": st.column_config.SelectboxColumn("Better when", options=["Benefit", "Cost"], required=True),
        },
    )
    st.session_state.criteria_config = config
    weights = pd.to_numeric(config["Weight (%)"], errors="coerce").fillna(0)
    criterion_names = clean_names(config, "Criterion")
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
            go_forward(4)
            st.rerun()

# STEP 4 ---------------------------------------------------------------------
elif st.session_state.step == 4:
    st.markdown("<div class='step-kicker'>Step 4</div>", unsafe_allow_html=True)
    st.header("Enter the scores")
    st.write("Fill in how each supplier performs on every criterion. Use consistent units for each column.")
    alternatives = [name for name in clean_names(st.session_state.alternatives, "Alternative") if name]
    config = st.session_state.criteria_config.copy()
    config["Criterion"] = config["Criterion"].astype(str).str.strip()
    criteria = config["Criterion"].tolist()

    old_scores = st.session_state.scores.copy()
    if "Alternative" in old_scores.columns:
        old_scores = old_scores.drop_duplicates("Alternative").set_index("Alternative")
    else:
        old_scores = pd.DataFrame(index=[])
    score_values = old_scores.reindex(index=alternatives, columns=criteria).fillna(0.0).reset_index(names="Alternative")
    schema_key = str(abs(hash((tuple(alternatives), tuple(criteria)))))
    edited_scores = st.data_editor(
        score_values,
        num_rows="fixed",
        hide_index=True,
        use_container_width=True,
        key=f"scores_editor_{schema_key}",
        column_config={
            "Alternative": st.column_config.TextColumn("Supplier", disabled=True),
            **{criterion: st.column_config.NumberColumn(criterion, min_value=0.0, step=0.1, format="%.2f", required=True) for criterion in criteria},
        },
    )
    st.session_state.scores = edited_scores.copy()
    numeric = edited_scores[criteria].apply(pd.to_numeric, errors="coerce")
    ready_scores = not numeric.isna().any().any() and (numeric >= 0).all().all()
    if not ready_scores:
        st.error("Enter a zero or positive number in every score cell.")
    back, _, nxt = st.columns([1, 4, 1])
    with back:
        st.button("← Back", on_click=go_back, use_container_width=True)
    with nxt:
        if st.button("Calculate results →", type="primary", use_container_width=True, disabled=not ready_scores):
            go_forward(5)
            st.rerun()

# STEP 5 ---------------------------------------------------------------------
else:
    st.markdown("<div class='step-kicker'>Step 5</div>", unsafe_allow_html=True)
    st.header("Results and recommendation")
    st.caption(f"{st.session_state.company}  ·  {st.session_state.problem}")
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
            for key in ["step", "company", "problem", "alternatives", "criteria_config", "scores"]:
                st.session_state.pop(key, None)
            st.rerun()
