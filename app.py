from __future__ import annotations

from typing import Any
import io
import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Vendor Decision Studio", page_icon="◈", layout="wide")
BLUE, TEAL, INK = "#3457D5", "#078A83", "#17233B"

SAMPLE = pd.DataFrame({
    "Alternative": ["Nile Supplies", "Delta Industrial", "Cedar Partners", "Pioneer Trade"],
    "Price (USD)": [9400, 10100, 8900, 9700],
    "Quality (1-10)": [8.4, 9.2, 7.8, 8.7],
    "Delivery (days)": [12, 9, 15, 10],
    "Support (1-10)": [8.8, 7.9, 9.1, 8.3],
    "Reliability (1-10)": [8.5, 9.0, 7.6, 8.8],
})
SAMPLE_CONFIG = pd.DataFrame({
    "Criterion": ["Price (USD)", "Quality (1-10)", "Delivery (days)", "Support (1-10)", "Reliability (1-10)"],
    "Weight (%)": [30.0, 25.0, 15.0, 10.0, 20.0],
    "Direction": ["Cost", "Benefit", "Cost", "Benefit", "Benefit"],
})


def clean_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    frame = frame.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    if "Alternative" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "Alternative"})
    frame["Alternative"] = frame["Alternative"].astype(str).str.strip()
    criteria = [c for c in frame.columns if c != "Alternative"]
    for criterion in criteria:
        frame[criterion] = pd.to_numeric(frame[criterion], errors="coerce")
    return frame, criteria


def calculate(matrix: pd.DataFrame, config: pd.DataFrame) -> dict[str, Any]:
    names = matrix["Alternative"].tolist()
    criteria = config["Criterion"].tolist()
    x = matrix[criteria].astype(float).to_numpy()
    weights = config["Weight (%)"].astype(float).to_numpy()
    weights /= weights.sum()
    benefit = config["Direction"].eq("Benefit").to_numpy()

    # Min-max normalize to 0..1 and reverse costs; weighted sum is the DM score.
    low, high = x.min(axis=0), x.max(axis=0)
    span = high - low
    normalized = np.divide(x - low, span, out=np.ones_like(x), where=span != 0)
    normalized[:, ~benefit] = 1 - normalized[:, ~benefit]
    contributions = normalized * weights
    dm_score = contributions.sum(axis=1)

    # TOPSIS vector normalization, weighted matrix, ideal points, and distances.
    norms = np.linalg.norm(x, axis=0)
    r = np.divide(x, norms, out=np.zeros_like(x), where=norms != 0)
    v = r * weights
    ideal = np.where(benefit, v.max(axis=0), v.min(axis=0))
    anti = np.where(benefit, v.min(axis=0), v.max(axis=0))
    d_plus, d_minus = np.linalg.norm(v - ideal, axis=1), np.linalg.norm(v - anti, axis=1)
    closeness = np.divide(d_minus, d_plus + d_minus, out=np.zeros_like(d_minus), where=(d_plus + d_minus) != 0)
    result = pd.DataFrame({
        "Alternative": names,
        "Decision Matrix score": dm_score,
        "Decision Matrix rank": pd.Series(dm_score).rank(ascending=False, method="min").astype(int),
        "TOPSIS score": closeness,
        "TOPSIS rank": pd.Series(closeness).rank(ascending=False, method="min").astype(int),
        "Distance to ideal": d_plus,
        "Distance to anti-ideal": d_minus,
    })
    result["Rank difference"] = (result["Decision Matrix rank"] - result["TOPSIS rank"]).abs()
    return {"results": result.sort_values("TOPSIS rank"),
            "normalized": pd.DataFrame(normalized, index=names, columns=criteria),
            "dm_contrib": pd.DataFrame(contributions, index=names, columns=criteria),
            "topsis_weighted": pd.DataFrame(v, index=names, columns=criteria),
            "weights": weights, "ideal": ideal, "anti": anti,
            "d_plus": d_plus, "d_minus": d_minus}


st.markdown("""
<style>
.stApp {background:#F4F6FA;color:#17233B} [data-testid="stHeader"] {background:rgba(244,246,250,.88)}
.hero {padding:1.3rem 1.6rem;border-radius:18px;color:white;background:linear-gradient(115deg,#17233B,#3457D5 65%,#078A83 130%);margin-bottom:1rem}
.hero h1 {margin:0;font-size:2rem}.hero p {margin:.45rem 0 0;opacity:.88}.small-note {font-size:.88rem;color:#64728B}
</style><div class="hero"><h1>Vendor Decision Studio</h1>
<p>Compare suppliers with a weighted Decision Matrix and TOPSIS, using the same criteria and weights.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Project setup")
    company = st.text_input("Organization", "Northstar Manufacturing")
    problem = st.text_input("Decision problem", "Select the best supplier")
    st.markdown("---")
    st.markdown("**Quick guide**")
    st.caption("Edit the alternatives and values, then set each criterion's weight and whether higher or lower is better. Both methods recalculate automatically.")

st.markdown("### 1 · Enter your alternatives and scores")
upload = st.file_uploader("Upload a CSV decision matrix (first column = Alternative)", type=["csv"])
if "matrix" not in st.session_state:
    st.session_state.matrix = SAMPLE.copy()
if "config" not in st.session_state:
    st.session_state.config = SAMPLE_CONFIG.copy()
if "schema_version" not in st.session_state:
    st.session_state.schema_version = 0
left, right = st.columns([3, 1])
with right:
    if st.button("↺ Load sample data", use_container_width=True):
        st.session_state.matrix, st.session_state.config = SAMPLE.copy(), SAMPLE_CONFIG.copy()
        st.session_state.schema_version += 1
        st.session_state.pop("loaded_signature", None)
        st.rerun()
    st.download_button("↓ Download sample CSV", SAMPLE.to_csv(index=False).encode("utf-8"), "sample_vendors.csv", "text/csv", use_container_width=True)
with left:
    if upload is not None:
        try:
            raw = upload.getvalue()
            signature = hashlib.sha256(raw).hexdigest()
            if signature != st.session_state.get("loaded_signature"):
                loaded, loaded_criteria = clean_matrix(pd.read_csv(io.BytesIO(raw)))
                st.session_state.matrix = loaded
                st.session_state.config = pd.DataFrame({"Criterion": loaded_criteria,
                    "Weight (%)": [100 / max(len(loaded_criteria), 1)] * len(loaded_criteria),
                    "Direction": ["Benefit"] * len(loaded_criteria)})
                st.session_state.loaded_signature = signature
                st.session_state.schema_version += 1
                st.success("CSV loaded. Review whether each criterion should be treated as a cost or benefit.")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")
    current_matrix, current_criteria = clean_matrix(st.session_state.matrix)
    st.markdown("#### Manage criteria")
    manage_left, manage_right = st.columns([2, 2])
    with manage_left:
        with st.form("add_criterion_form", clear_on_submit=True):
            new_criterion = st.text_input("New criterion name")
            new_direction = st.selectbox("Direction", ["Benefit", "Cost"], key="new_criterion_direction")
            if st.form_submit_button("＋ Add criterion"):
                name = new_criterion.strip()
                if not name or name == "Alternative" or name in current_criteria:
                    st.error("Enter a unique criterion name (not 'Alternative').")
                else:
                    current_matrix[name] = 0.0
                    st.session_state.matrix = current_matrix
                    st.session_state.config = pd.concat([st.session_state.config, pd.DataFrame({"Criterion": [name], "Weight (%)": [0.0], "Direction": [new_direction]})], ignore_index=True)
                    st.session_state.schema_version += 1
                    st.rerun()
    with manage_right:
        if current_criteria:
            old_name = st.selectbox("Rename criterion", current_criteria, key="rename_criterion_select")
            new_name = st.text_input("New name", value=old_name, key="rename_criterion_input")
            if st.button("Rename criterion"):
                new_name = new_name.strip()
                if not new_name or new_name == "Alternative" or (new_name != old_name and new_name in current_criteria):
                    st.error("Enter a unique criterion name (not 'Alternative').")
                elif new_name != old_name:
                    current_matrix = current_matrix.rename(columns={old_name: new_name})
                    st.session_state.matrix = current_matrix
                    st.session_state.config.loc[st.session_state.config["Criterion"] == old_name, "Criterion"] = new_name
                    st.session_state.schema_version += 1
                    st.rerun()
        if current_criteria:
            remove_name = st.selectbox("Remove criterion", current_criteria, key="remove_criterion_select")
            if st.button("Remove selected criterion"):
                st.session_state.matrix = current_matrix.drop(columns=[remove_name])
                st.session_state.config = st.session_state.config[st.session_state.config["Criterion"] != remove_name].reset_index(drop=True)
                st.session_state.schema_version += 1
                st.rerun()
    st.session_state.matrix = st.data_editor(st.session_state.matrix, num_rows="dynamic", use_container_width=True,
        hide_index=True, key=f"matrix_editor_{st.session_state.schema_version}",
        column_config={"Alternative": st.column_config.TextColumn("Alternative / supplier", required=True)})

st.markdown("### 2 · Set criterion importance and direction")
st.caption("Weights are normalized automatically. They do not need to add up to exactly 100.")
st.session_state.config = st.data_editor(st.session_state.config, num_rows="dynamic", use_container_width=True,
    hide_index=True, key=f"config_editor_{st.session_state.schema_version}", column_config={
        "Criterion": st.column_config.TextColumn("Criterion", required=True, disabled=True),
        "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=0.0, max_value=100.0, step=1.0, format="%.1f"),
        "Direction": st.column_config.SelectboxColumn("Direction", options=["Benefit", "Cost"], required=True)})

matrix, criteria = clean_matrix(st.session_state.matrix)
config = st.session_state.config.copy()
config["Criterion"] = config["Criterion"].astype(str).str.strip()
config["Weight (%)"] = pd.to_numeric(config["Weight (%)"], errors="coerce")
config = config.dropna(subset=["Weight (%)"])
config = config[config["Criterion"].isin(criteria)]
matrix = matrix.dropna(subset=["Alternative"])
matrix = matrix[matrix["Alternative"].ne("")]
issues = []
if len(matrix) < 2: issues.append("Add at least two alternatives.")
if len(criteria) < 2: issues.append("Add at least two criteria.")
if matrix["Alternative"].duplicated().any(): issues.append("Alternative names must be unique.")
if matrix[criteria].isna().any().any(): issues.append("Fill in every numeric score. Scores must be numbers.")
if (matrix[criteria] < 0).any().any(): issues.append("Use zero or positive scores; the methods require non-negative values.")
if config.empty or config["Weight (%)"].sum() <= 0: issues.append("Assign a positive weight to at least one criterion.")
if config["Criterion"].duplicated().any(): issues.append("Each criterion must appear only once in the settings.")
if issues:
    st.warning("Please fix these inputs before calculating:\n\n" + "\n".join(f"- {issue}" for issue in issues))
    st.stop()
config = config.set_index("Criterion").reindex(criteria).reset_index()
config["Weight (%)"] = config["Weight (%)"].fillna(0)
if config["Weight (%)"].sum() <= 0:
    st.error("The total criterion weight must be greater than zero.")
    st.stop()

out = calculate(matrix, config)
result = out["results"]
winner_dm = result.loc[result["Decision Matrix rank"].idxmin(), "Alternative"]
winner_topsis = result.loc[result["TOPSIS rank"].idxmin(), "Alternative"]
st.markdown("### 3 · Compare the recommendations")
st.caption(f"**{company}** · {problem} · {len(matrix)} alternatives · {len(criteria)} criteria")
cards = st.columns(3)
dm_value = result.loc[result["Alternative"].eq(winner_dm), "Decision Matrix score"].iloc[0]
top_value = result.loc[result["Alternative"].eq(winner_topsis), "TOPSIS score"].iloc[0]
cards[0].metric("Decision Matrix winner", winner_dm, f"Score {dm_value:.3f} / 1")
cards[1].metric("TOPSIS winner", winner_topsis, f"Closeness {top_value:.3f}")
cards[2].metric("Agreement", "Same top choice" if winner_dm == winner_topsis else "Different top choices",
                "Both methods agree" if winner_dm == winner_topsis else "Review the trade-offs")
if winner_dm == winner_topsis:
    st.success(f"Both methods recommend **{winner_dm}**. The ranking is consistent across the two scoring approaches.")
else:
    st.info(f"The methods differ: Decision Matrix ranks **{winner_dm}** first, while TOPSIS ranks **{winner_topsis}** first. The weighted sum rewards normalized criterion scores directly; TOPSIS also considers distance from the best and worst possible profiles.")

tab_dashboard, tab_detail, tab_method = st.tabs(["📊 Dashboard", "🔎 Calculation details", "📘 How it works"])
with tab_dashboard:
    chart_data = result.melt(id_vars="Alternative", value_vars=["Decision Matrix score", "TOPSIS score"], var_name="Method", value_name="Score")
    fig = px.bar(chart_data, x="Alternative", y="Score", color="Method", barmode="group", range_y=[0, 1.08],
        color_discrete_map={"Decision Matrix score": BLUE, "TOPSIS score": TEAL}, text_auto=".3f")
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", font_color=INK, legend_title_text="",
        margin=dict(t=25, b=20), yaxis_title="Score (higher is better)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Ranking comparison")
    st.dataframe(result[["Alternative", "Decision Matrix rank", "TOPSIS rank", "Rank difference"]].sort_values("TOPSIS rank"), hide_index=True, use_container_width=True)
    st.markdown("#### Original decision matrix")
    st.dataframe(matrix, hide_index=True, use_container_width=True)
with tab_detail:
    st.markdown("#### Weighted Decision Matrix contributions")
    dm_table = out["dm_contrib"].copy()
    dm_table.insert(0, "Alternative", dm_table.index)
    dm_table["Total score"] = out["dm_contrib"].sum(axis=1).values
    st.dataframe(dm_table.reset_index(drop=True).style.format(precision=3), hide_index=True, use_container_width=True)
    st.caption("Each criterion is min-max scaled to 0–1. For a cost criterion, the scale is reversed. The scaled value is multiplied by the normalized weight, and contributions are summed.")
    st.markdown("#### TOPSIS distances")
    st.dataframe(result[["Alternative", "Distance to ideal", "Distance to anti-ideal", "TOPSIS score", "TOPSIS rank"]].style.format({"Distance to ideal": "{:.4f}", "Distance to anti-ideal": "{:.4f}", "TOPSIS score": "{:.4f}"}), hide_index=True, use_container_width=True)
    st.caption("TOPSIS vector-normalizes each criterion, applies normalized weights, and measures Euclidean distance to ideal and anti-ideal profiles. Closeness = distance to anti-ideal ÷ (distance to ideal + distance to anti-ideal).")
    st.markdown("#### Active weights and directions")
    weight_view = config.copy()
    weight_view["Normalized weight"] = out["weights"]
    st.dataframe(weight_view.style.format({"Weight (%)": "{:.1f}", "Normalized weight": "{:.3f}"}), hide_index=True, use_container_width=True)
with tab_method:
    st.markdown("#### Decision Matrix (weighted sum)")
    st.write("This version first converts each criterion to a comparable 0–1 score using min-max normalization. Benefit criteria reward larger values; cost criteria reward smaller values. Each normalized score is multiplied by its weight, then added. The highest total wins.")
    st.latex(r"S_i = \sum_{j=1}^{n} w_j\,r_{ij}, \qquad \sum_j w_j = 1")
    st.markdown("#### TOPSIS")
    st.write("TOPSIS (Technique for Order Preference by Similarity to Ideal Solution) uses vector normalization and weighted distances. The preferred alternative is close to the ideal profile and far from the anti-ideal profile.")
    st.latex(r"C_i = \frac{D_i^-}{D_i^+ + D_i^-}")
    st.markdown("#### Reading differences")
    st.write("The Decision Matrix score is a weighted average of each supplier's position within the current set. TOPSIS compares each supplier with a combined best and worst profile across all criteria. Different winners can happen when one supplier is strong across many criteria while another has a more balanced distance profile. Check the contribution and distance tables, and confirm the weights and directions reflect your priorities.")
    st.warning("These rankings support discussion; they do not replace checking data quality, supplier qualifications, or constraints such as mandatory certifications.")

st.download_button("↓ Download ranking results", result.to_csv(index=False).encode("utf-8"), "vendor_ranking_results.csv", "text/csv")
st.markdown("<div class='small-note'>Decision support prototype · results update from the values entered above</div>", unsafe_allow_html=True)
