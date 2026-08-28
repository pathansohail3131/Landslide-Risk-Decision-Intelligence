"""Interactive GIS dashboard — Streamlit.

Run with: streamlit run dashboard/app.py

Ties together everything produced by the scripts/ pipeline: the 30m
susceptibility/consensus/uncertainty/priority-risk rasters, model
comparison metrics (including the stratified-vs-spatial CV generalization
gap), SHAP explanations, and rainfall what-if scenarios. Reads finished
outputs only — it does not retrain or re-predict anything itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import rasterio
import streamlit as st
from pyproj import Transformer

from src.config import get_path, load_config

st.set_page_config(page_title="Landslide Risk Decision Intelligence — Uttara Kannada", layout="wide")

cfg = load_config()


@st.cache_data
def read_raster_downsampled(path: Path, max_dim: int = 900):
    with rasterio.open(path) as src:
        scale = max(1, max(src.width, src.height) // max_dim)
        out_shape = (src.height // scale, src.width // scale)
        arr = src.read(1, out_shape=out_shape)
        nodata = src.nodata
        arr = np.where(arr == nodata, np.nan, arr) if nodata is not None else arr
        bounds = src.bounds
        crs = src.crs
    return arr, bounds, crs


@st.cache_data
def raster_bounds_wgs84(bounds, crs):
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon_min, lat_min = transformer.transform(bounds.left, bounds.bottom)
    lon_max, lat_max = transformer.transform(bounds.right, bounds.top)
    return lat_min, lat_max, lon_min, lon_max


def show_raster(path: Path, title: str, colorscale="RdYlGn_r", zmin=0, zmax=1):
    if not path.exists():
        st.warning(f"Not yet generated: {path.name} — run `python -m scripts.generate_maps` first.")
        return
    arr, bounds, crs = read_raster_downsampled(path)
    fig = px.imshow(arr, color_continuous_scale=colorscale, zmin=zmin, zmax=zmax, origin="upper")
    fig.update_layout(title=title, height=650, coloraxis_colorbar=dict(title=""))
    st.plotly_chart(fig, use_container_width=True)


st.title("Landslide Risk Decision Intelligence — Uttara Kannada District")
st.caption(
    "Multi-model susceptibility mapping with spatial cross-validation, model consensus/uncertainty, "
    "SHAP explainability, exposure-weighted priority risk, and rainfall what-if scenarios."
)

tabs = st.tabs([
    "Susceptibility Map", "Consensus & Uncertainty", "Priority Risk",
    "Model Comparison", "SHAP Explanations", "Rainfall Scenarios", "Methodology & Limitations",
])

maps_dir = get_path("outputs_maps_dir")
metrics_dir = get_path("outputs_metrics_dir")
shap_dir = get_path("results_shap_dir")

with tabs[0]:
    st.subheader("30m Landslide Susceptibility Probability")
    show_raster(maps_dir / "susceptibility_probability.tif", "P(landslide) — stacked ensemble")
    st.caption(
        "This is a SUSCEPTIBILITY map (terrain-based likelihood from conditioning factors), "
        "not a hazard or risk map — it carries no temporal/trigger-event probability and no "
        "exposure/consequence weighting. See the Priority Risk tab for the exposure-aware layer."
    )

with tabs[1]:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Consensus (mean probability)")
        show_raster(maps_dir / "consensus_mean.tif", "Mean of 5 base-model probabilities")
    with col2:
        st.subheader("Model Disagreement (std across 5 models)")
        show_raster(maps_dir / "uncertainty_disagreement.tif", "Std across base models", colorscale="Viridis", zmax=None)
    st.subheader("Predictive Entropy (ensemble mean probability)")
    show_raster(maps_dir / "uncertainty_entropy.tif", "Binary entropy — distance from decision boundary", colorscale="Viridis", zmax=1)
    st.caption(
        "Disagreement and entropy are DIFFERENT uncertainty signals, not interchangeable: disagreement "
        "reflects how much the 5 architecturally-different models disagree (an empirical ensemble-agreement "
        "measure, not a formal epistemic-uncertainty estimate); entropy reflects how close the combined "
        "prediction sits to the decision boundary regardless of agreement. Neither is a statistical confidence "
        "interval — no bootstrap resampling of training data was performed."
    )

with tabs[2]:
    st.subheader("Exposure-Weighted Priority Risk")
    show_raster(maps_dir / "priority_risk.tif", "Susceptibility x road-proximity exposure weight")
    st.error(
        "LIMITATION: the only exposure layer available in this project is an OSM-derived roads shapefile. "
        "No settlements, population, or critical-facility data exists. This priority-risk map reflects "
        "'high susceptibility near roads,' not comprehensive population or asset exposure — treat it as a "
        "transport-disruption proxy, not a full risk assessment.",
        icon="⚠️",
    )

with tabs[3]:
    st.subheader("Model Comparison")
    cmp_path = metrics_dir / "all_models_comparison.csv"
    if cmp_path.exists():
        cmp_df = pd.read_csv(cmp_path)
        st.dataframe(cmp_df, use_container_width=True)
        fig = px.bar(cmp_df, x="model", y=["test_auc", "test_f1", "test_recall"], barmode="group",
                     title="Locked test-set metrics by model")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Run `python -m scripts.train_models` first.")

    st.subheader("Stratified vs. Spatial Cross-Validation — Generalization Gap")
    cv_path = metrics_dir / "stratified_vs_spatial_cv.csv"
    if cv_path.exists():
        cv_df = pd.read_csv(cv_path)
        st.dataframe(cv_df, use_container_width=True)
        fig = go.Figure()
        fig.add_bar(name="Stratified CV", x=cv_df["model"], y=cv_df["stratified_mean_fold_auc"],
                    error_y=dict(array=cv_df["stratified_std_fold_auc"]))
        fig.add_bar(name="Spatial block CV", x=cv_df["model"], y=cv_df["spatial_mean_fold_auc"],
                    error_y=dict(array=cv_df["spatial_std_fold_auc"]))
        fig.update_layout(barmode="group", title="Mean fold AUC: stratified vs. spatial CV")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "A lower spatial-CV AUC than stratified-CV AUC indicates the model relies partly on spatial "
            "autocorrelation (nearby points looking similar) rather than pure feature-based generalization — "
            "see outputs/metrics/spatial_leakage_audit.json for the underlying nearest-neighbour distance analysis."
        )

    leakage_path = metrics_dir / "spatial_leakage_audit.json"
    if leakage_path.exists():
        with st.expander("Spatial leakage audit (train/test nearest-neighbour distances)"):
            st.json(json.loads(leakage_path.read_text()))

    stacked_path = metrics_dir / "stacked_ensemble_final_results.csv"
    if stacked_path.exists():
        st.subheader("Stacked Ensemble — Locked Test Set")
        st.dataframe(pd.read_csv(stacked_path), use_container_width=True)

with tabs[4]:
    st.subheader("SHAP Feature Importance — Cross-Model Comparison")
    comp_path = shap_dir / "full_5model_shap_comparison.csv"
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path, index_col=0)
        fig = px.bar(comp_df.reset_index(), x="index", y="mean_normalized_importance",
                     title="Mean normalized SHAP importance across all 5 models")
        fig.update_layout(xaxis_title="Conditioning factor", yaxis_title="Normalized |SHAP|")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Run `python -m scripts.run_shap` first.")

    st.subheader("Per-model SHAP importance")
    model_choice = st.selectbox("Model", ["random_forest", "xgboost", "catboost", "svm", "ann", "meta_learner"])
    imp_path = shap_dir / f"{model_choice}_shap_importance.csv"
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path).head(20)
        fig = px.bar(imp_df, x="mean_abs_shap", y="feature", orientation="h", title=f"{model_choice} — top SHAP features")
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

with tabs[5]:
    st.subheader("Rainfall What-If Scenarios")
    st.info(
        "Experimental model-based sensitivity experiments — NOT climate projections. Rainfall is scaled by a "
        "fixed percentage; every other conditioning factor is held constant."
    )
    scenario_dir = maps_dir / "rainfall_scenarios"
    scenario_names = list(cfg["rainfall_scenarios"]["scenarios"].keys())
    choice = st.selectbox("Scenario", [s for s in scenario_names if s != "baseline"])
    col1, col2 = st.columns(2)
    with col1:
        show_raster(scenario_dir / f"susceptibility_{choice}.tif", f"Susceptibility — {choice}")
    with col2:
        show_raster(scenario_dir / f"delta_{choice}_vs_baseline.tif", f"Delta vs. baseline — {choice}",
                     colorscale="RdBu_r", zmin=-0.3, zmax=0.3)

with tabs[6]:
    st.subheader("Methodology & Documented Limitations")
    st.markdown("""
- **Susceptibility vs. hazard vs. risk**: this system produces landslide *susceptibility* (terrain-based
  likelihood) and an exposure-weighted *priority-risk* layer. It does not model trigger events (rainfall
  intensity-duration thresholds, seismic triggers), so it is not a hazard model in the formal sense, and the
  priority-risk layer uses a single, limited exposure proxy (roads) rather than full population/asset exposure.
- **Spatial cross-validation**: implemented as spatial block K-Means CV (see `src/validation/spatial_cv.py`),
  chosen after directly measuring spatial leakage risk in the locked train/test split
  (`outputs/metrics/spatial_leakage_audit.json`) — nearest train-test landslide points were found as close as
  0.65m apart under the original plain-random stratified split.
- **The locked test set** (`models/splits/train_test_split.csv`) is the ORIGINAL split from the inherited
  project, reused as-is (already correctly stratified/seeded/untouched) — it was not regenerated. Spatial CV is
  applied only as an additional generalization diagnostic on the training set.
- **Uncertainty**: disagreement (std across 5 models) and entropy (of the ensemble mean) are empirical
  ensemble-agreement statistics, not formal confidence intervals — no bootstrap resampling was performed.
- **Data provenance gap**: the original landslide inventory construction and per-factor raster derivation code
  is not present in this repository's version control history — only the already-derived rasters and the
  modeling-stage code were available to build on.
""")
