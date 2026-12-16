"""GharValue Karachi - historical Karachi asking-price explorer. Built by Shahzaib Soomro."""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import AREA_UNIT_TO_SQYD, load_artifacts, predict_property, format_pkr

APP_NAME = "GharValue Karachi"
AUTHOR = "Shahzaib Soomro"
ACCENT, ACCENT2, MUTED = "#14b8a6", "#f59e0b", "#8fa3bf"
GENERAL, TYPED = "General (72 localities)", "House / Apartment (9 localities)"

st.set_page_config(page_title=f"{APP_NAME} | Property Price Estimator", page_icon="🏙️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
.stMainBlockContainer { max-width: 1200px; padding-top: 3.2rem; }
[data-testid="stSidebar"] { border-right: 1px solid #22304a; }
.brand { display:flex; align-items:center; gap:.6rem; margin-bottom:.2rem; }
.brand .logo { width:38px; height:38px; border-radius:10px; display:grid; place-items:center; font-size:1.3rem;
  background:linear-gradient(135deg,#14b8a6,#0ea5e9); }
.brand .name { font-size:1.25rem; font-weight:700; letter-spacing:-.02em; }
.by { color:#8fa3bf; font-size:.8rem; margin-bottom:1rem; }
.banner { border-radius:18px; padding:1.8rem 2rem; margin-bottom:1.2rem;
  background:radial-gradient(circle at 90% 10%, rgba(20,184,166,.28), transparent 45%),
             linear-gradient(135deg,#131c2e,#0f2a3d); border:1px solid #22304a; }
.banner .tag { color:#14b8a6; font-size:.78rem; letter-spacing:.12em; text-transform:uppercase; font-weight:600; }
.banner h1 { font-size:clamp(1.8rem,4vw,2.6rem); font-weight:700; letter-spacing:-.03em; margin:.3rem 0 .4rem; padding:0; }
.banner p { color:#9fb2cc; margin:0; }
.kpi { background:#131c2e; border:1px solid #22304a; border-radius:16px; padding:1.1rem 1.2rem; height:100%; }
.kpi.main { background:linear-gradient(135deg,#0f766e,#0e7490); border-color:#14b8a6; }
.kpi .l { font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; color:#8fa3bf; }
.kpi.main .l { color:#c8f5ef; }
.kpi .v { font-size:clamp(1.3rem,2.4vw,1.8rem); font-weight:700; margin:.45rem 0; overflow-wrap:anywhere; }
.kpi .d { font-size:.8rem; color:#8fa3bf; }
.kpi.main .d { color:#d8fbf6; }
.foot { text-align:center; color:#8fa3bf; font-size:.82rem; padding:1rem 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_artifacts(typed: bool = False) -> tuple[Any, dict, dict, dict]:
    return load_artifacts(PROJECT_ROOT / "models" / "typed" if typed else None)


def build_locality_frame(stats: dict) -> pd.DataFrame:
    cols = ["Locality", "Listings", "Median asking price (PKR)", "Median price / sq yd (PKR)"]
    rows = [{cols[0]: n, cols[1]: int(i.get("count", 0)), cols[2]: float(i.get("median_price_pkr", 0)),
             cols[3]: float(i.get("median_price_per_sqyd", 0))} for n, i in stats.items() if not n.startswith("_")]
    return pd.DataFrame(rows, columns=cols).sort_values(cols[2], ascending=False)


def kpi(label: str, value: str, detail: str, main: bool = False) -> None:
    st.markdown(f'<div class="kpi {"main" if main else ""}"><div class="l">{escape(label)}</div>'
                f'<div class="v">{escape(value)}</div><div class="d">{escape(detail)}</div></div>',
                unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#e6edf7"), margin=dict(l=0, r=15, t=45, b=30))
    fig.update_xaxes(gridcolor="#22304a")
    fig.update_yaxes(gridcolor="#22304a")
    return fig


def main() -> None:
    # ---------- Sidebar: brand + inputs ----------
    with st.sidebar:
        st.markdown(f'<div class="brand"><div class="logo">🏙️</div><div class="name">{APP_NAME}</div></div>'
                    f'<div class="by">Built by {AUTHOR}</div>', unsafe_allow_html=True)
        mode = st.radio("Model", [GENERAL, TYPED], key="estimate_mode",
                        help="General combines all residential types. House / Apartment is type-specific where available.")
    typed = mode == TYPED
    try:
        artifacts = get_artifacts(typed)
        _, _, stats, meta = artifacts
        interval, metrics = meta["interval_coverage"], meta["metrics"]
    except (OSError, ValueError, KeyError, ImportError, EOFError) as error:
        st.error(f"Model artifacts could not be loaded: {error}")
        st.stop()

    property_type = None
    with st.sidebar:
        if typed:
            property_type = st.radio("Property type", ["House", "Apartment"], horizontal=True, key="property_type")
            stats = meta["property_type_stats"][property_type]
        localities = sorted(n for n in stats if not n.startswith("_"))
        st.markdown("##### Property details")
        with st.form("estimate_form", border=False):
            default = localities.index("Clifton") if "Clifton" in localities else 0
            locality = st.selectbox("Locality", localities, index=default)
            area = st.number_input("Area", min_value=0.01, max_value=20000.0, value=250.0, step=1.0)
            unit = st.selectbox("Area unit", list(AREA_UNIT_TO_SQYD),
                                help="1 sq yd = 9 sq ft. 1 marla = 30.25 sq yd. 1 kanal = 605 sq yd.")
            c1, c2 = st.columns(2)
            beds = c1.number_input("Beds", min_value=1, max_value=20, value=3)
            baths = c2.number_input("Baths", min_value=1, max_value=20, value=3)
            submitted = st.form_submit_button("Estimate price", type="primary", width="stretch")
        st.caption(f"Training sizes: {meta['input_bounds']['area_sqyd_min']:,.0f}–"
                   f"{meta['input_bounds']['area_sqyd_max']:,.0f} sq yd.")

    artifacts = (artifacts[0], artifacts[1], stats, meta)
    frame = build_locality_frame(stats)

    st.markdown(f'''<div class="banner"><div class="tag">Karachi · {meta['dataset_year']} listings data</div>
    <h1>What is this property worth?</h1>
    <p>Compare an asking price with historical listings in the same locality, with a calibrated price range.</p></div>''',
                unsafe_allow_html=True)

    estimate_tab, market_tab, model_tab = st.tabs(["💰 Estimate", "📊 Market", "🧠 Model"])

    with estimate_tab:
        if submitted:
            st.session_state.pop("last_prediction", None)
            try:
                with st.spinner("Calculating…"):
                    st.session_state["last_prediction"] = predict_property(
                        locality, area, unit, beds, baths, artifacts, property_type=property_type)
            except (ValueError, TypeError, KeyError, ArithmeticError) as error:
                st.error(f"This estimate could not be calculated: {error}")
        result = st.session_state.get("last_prediction")
        if result and result.get("property_type") != property_type:
            result = None
            st.session_state.pop("last_prediction", None)
        if not result:
            st.info("👈 Fill in the property details in the sidebar and press **Estimate price**.")
        else:
            st.caption(f"{result.get('property_type') or 'Residential'} · {result['locality']} · "
                       f"{result['area_sqyd']:,.2f} sq yd · {result['bedrooms']} bed · {result['bathrooms']} bath")
            c1, c2, c3 = st.columns(3)
            with c1:
                kpi("Estimated asking price", result["estimated_formatted"], f"PKR {result['estimated_pkr']:,.0f}", True)
            with c2:
                kpi("Likely range", f"{result['low_formatted']} – {result['high_formatted']}",
                    f"{interval['target_coverage']:.0%} target coverage")
            with c3:
                kpi("Locality median", result["locality_median_formatted"],
                    f"{result['locality_count']:,} listings · {result['benchmark_locality']}")
            for w in result["warnings"]:
                st.warning(w)
            c1, c2 = st.columns([1.7, 1])
            with c1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[result["low_pkr"], result["high_pkr"]], y=[0, 0], mode="lines",
                                         line=dict(color=ACCENT, width=14), name="Likely range", hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=[result["estimated_pkr"]], y=[0], mode="markers",
                                         marker=dict(size=22, color="#fff", line=dict(color=ACCENT, width=4)),
                                         name="Estimate", hovertemplate="Estimate: PKR %{x:,.0f}<extra></extra>"))
                fig.add_trace(go.Scatter(x=[result["locality_median_pkr"]], y=[0], mode="markers",
                                         marker=dict(size=18, symbol="diamond", color=ACCENT2),
                                         name="Locality median", hovertemplate="Median: PKR %{x:,.0f}<extra></extra>"))
                fig.update_layout(title="Estimate vs. range vs. locality median", xaxis_title="Asking price (PKR)",
                                  yaxis=dict(visible=False, range=[-1, 1]), legend=dict(orientation="h", y=-0.35))
                st.plotly_chart(style_fig(fig, 280), width="stretch")
            with c2:
                st.markdown("#### Locality snapshot")
                st.write(f"Median price per sq yd: **{format_pkr(result['locality_median_ppsqyd'])}**")
                st.caption(f"Held-out test coverage of the range: {interval['oof_calibrated_test_coverage']:.2%}. "
                           "Not a guarantee for a single property.")
                st.download_button("⬇ Download estimate (JSON)", json.dumps(result, indent=2),
                                   "gharvalue-estimate.json", "application/json")
        st.caption("Houses, apartments and portions are combined in General mode." if not typed else
                   "Area is the advertised size; the source does not distinguish plot from covered area.")

    with market_tab:
        st.subheader("Locality prices")
        c1, c2, c3 = st.columns([1.2, 1, 1])
        query = c1.text_input("Search locality", placeholder="Try DHA, Clifton or Bahria Town")
        min_listings = c2.slider("Minimum listings", 1, 50, 5)
        ranking = c3.selectbox("Rank by", ["Median asking price (PKR)", "Median price / sq yd (PKR)", "Listings"])
        filtered = frame[(frame["Listings"] >= min_listings) &
                         frame["Locality"].str.contains(query.strip(), case=False, regex=False)]
        filtered = filtered.sort_values(ranking, ascending=False)
        if filtered.empty:
            st.info("No localities match. Try a shorter search or a lower listing threshold.")
        else:
            st.caption(f"{len(filtered)} localities · top {min(15, len(filtered))} shown")
            chart = px.bar(filtered.head(15).sort_values(ranking), x=ranking, y="Locality", orientation="h",
                           hover_data={"Listings": True}, color=ranking, color_continuous_scale=["#0e7490", ACCENT])
            chart.update_layout(yaxis_title=None, coloraxis_showscale=False)
            st.plotly_chart(style_fig(chart, max(300, min(15, len(filtered)) * 32 + 100)), width="stretch")
            st.dataframe(filtered, hide_index=True, width="stretch", column_config={
                "Listings": st.column_config.NumberColumn(format="%d"),
                "Median asking price (PKR)": st.column_config.NumberColumn(format="localized"),
                "Median price / sq yd (PKR)": st.column_config.NumberColumn(format="localized")})
            st.download_button("⬇ Download filtered data", filtered.to_csv(index=False),
                               "gharvalue-locality-benchmarks.csv", "text/csv")
        st.caption("Small groups give less stable comparisons.")

    with model_tab:
        st.subheader("Model and data")
        st.write(f"**{meta['selected_model']}** · chosen by lowest five-fold cross-validation MAE.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Test mean absolute error", format_pkr(metrics["test_mae_pkr"]))
        m2.metric("Test R²", f"{metrics['test_r2']:.3f}")
        m3.metric("Range coverage", f"{interval['oof_calibrated_test_coverage']:.1%}")
        st.write(f"Cleaned dataset: **{meta['train_rows'] + meta['test_rows']:,} listings** "
                 f"({meta['train_rows']:,} training / {meta['test_rows']:,} held-out test).")
        with st.expander("How the estimate and range work", expanded=True):
            st.write(("Inputs: property type, " if typed else "Inputs: ") +
                     "locality, area (sq yd), bedrooms and bathrooms. Encoders and imputers are fitted inside the "
                     "pipeline; price-derived columns are excluded.")
            st.write("Separate quantile models build the range, calibrated on out-of-fold training predictions; "
                     "the held-out test set measures coverage.")
        with st.expander("Data and limitations", expanded=True):
            st.write(f"Source: {meta['dataset_source']} ({meta['dataset_year']}).")
            st.write("These are historical asking prices, not valuations. Condition and coordinates are unavailable; "
                     "rare localities, unusual sizes and luxury homes have larger errors. R² is not percentage accuracy.")
            url = ("https://www.kaggle.com/datasets/faiqali1/karachi-pakistan-property-prices-2023" if typed
                   else "https://www.kaggle.com/datasets/swahajraza/karachi-house-prices-dataset-2023")
            st.caption(f"[Dataset source]({url})")

    st.markdown(f'<div class="foot">{APP_NAME} · Educational AI project by {AUTHOR} · Not financial advice</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
