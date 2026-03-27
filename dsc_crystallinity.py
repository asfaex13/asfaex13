import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.integrate import trapezoid
from io import StringIO
import re

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DSC Crystallinity Calculator",
    page_icon="🧪",
    layout="wide",
)

# ── Reference values ─────────────────────────────────────────────────────────
PEO_REFERENCE_DH = 196.6   # J/g, 100% crystalline PEO (most common literature value)
PEO_REFERENCE_DH_ALT = 205.4  # J/g (alternative literature value)

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_dsc_file(uploaded_file) -> pd.DataFrame | None:
    """Try to parse various DSC export formats into a (Temperature, HeatFlow) DataFrame."""
    content = uploaded_file.read()
    # Try to decode
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            text = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        st.error("Could not decode file. Please upload a UTF-8 or Latin-1 encoded file.")
        return None

    # Strip common header lines (lines that don't start with a digit or minus)
    lines = text.splitlines()
    data_lines = []
    header_found = False
    col_names = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Detect delimiter
        delimiter = "\t" if "\t" in stripped else ","
        parts = [p.strip() for p in stripped.split(delimiter)]
        # Try to parse as floats
        try:
            floats = [float(p.replace(",", ".")) for p in parts if p]
            if len(floats) >= 2:
                data_lines.append(floats[:2])
                header_found = True
        except ValueError:
            if not header_found:
                col_names = parts  # treat as header row

    if not data_lines:
        st.error("No numeric data found. Please check the file format.")
        return None

    df = pd.DataFrame(data_lines, columns=["Temperature_C", "HeatFlow_mW"])
    df = df.dropna().sort_values("Temperature_C").reset_index(drop=True)
    return df


def linear_baseline(temp, hf, t_start, t_end):
    """Return the linear baseline between two temperature points."""
    hf_start = np.interp(t_start, temp, hf)
    hf_end   = np.interp(t_end,   temp, hf)
    baseline  = np.interp(temp, [t_start, t_end], [hf_start, hf_end])
    return baseline


def integrate_peak(temp, hf, t_start, t_end, sample_mass_mg):
    """
    Integrate the corrected heat flow over the peak region.
    Returns ΔH in J/g.

    Heat flow is in mW, temperature in °C.
    We integrate HF [mW] over time; assuming a constant scan rate [°C/min]
    the integral becomes:
        ΔH [J/g] = ∫ HF [mW] / (scan_rate [°C/min]) dT [°C]
                 = ∫ HF [mW·min/°C] dT / mass [mg]  × unit_conversion

    In practice, when HF is given per unit mass (W/g or mW/mg), we integrate
    directly over T. Many DSC exports give normalised HF (mW/mg or W/g).
    We let the user choose the unit.
    """
    mask = (temp >= t_start) & (temp <= t_end)
    T_peak  = temp[mask]
    HF_peak = hf[mask]

    if len(T_peak) < 2:
        return None

    baseline = linear_baseline(T_peak, HF_peak,
                                T_peak[0], T_peak[-1])
    corrected = HF_peak - baseline

    # Area under corrected curve
    area = trapezoid(corrected, T_peak)   # units depend on HF units
    return area, corrected, baseline, T_peak


def crystallinity(delta_H_sample, delta_H_ref, peo_weight_fraction):
    """χ_c [%] = ΔH_sample / (ΔH°_PEO × w_PEO) × 100"""
    denominator = delta_H_ref * peo_weight_fraction
    if denominator == 0:
        return None
    return abs(delta_H_sample) / denominator * 100


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Settings")

ref_choice = st.sidebar.radio(
    "Reference ΔH°m for 100% crystalline PEO",
    options=[f"{PEO_REFERENCE_DH} J/g (Wunderlich)", f"{PEO_REFERENCE_DH_ALT} J/g (Hay)", "Custom"],
)
if ref_choice.startswith(str(PEO_REFERENCE_DH)):
    ref_dH = PEO_REFERENCE_DH
elif ref_choice.startswith(str(PEO_REFERENCE_DH_ALT)):
    ref_dH = PEO_REFERENCE_DH_ALT
else:
    ref_dH = st.sidebar.number_input("Custom ΔH°m (J/g)", value=196.6, min_value=1.0, step=0.1)

peo_wt_frac = st.sidebar.number_input(
    "PEO weight fraction in sample",
    value=1.0, min_value=0.01, max_value=1.0, step=0.01,
    help="1.0 = pure PEO. For PEO-salt composites enter the PEO mass fraction.",
)

hf_unit = st.sidebar.selectbox(
    "Heat flow units in file",
    ["mW/mg  (normalised)", "W/g  (normalised)", "mW  (raw — enter sample mass)"],
)

sample_mass_mg = None
if hf_unit.startswith("mW  (raw"):
    sample_mass_mg = st.sidebar.number_input(
        "Sample mass (mg)", value=5.0, min_value=0.01, step=0.01
    )

scan_rate = st.sidebar.number_input(
    "Scan rate (°C/min) — only needed for raw mW",
    value=10.0, min_value=0.1, step=0.5,
)

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("DSC Crystallinity Calculator")
st.markdown(
    """
Calculate the **degree of crystallinity** of PEO-based solid electrolytes from DSC data.

$$\\chi_c\\ (\\%) = \\frac{\\Delta H_m}{\\Delta H^\\circ_m \\times w_{\\text{PEO}}} \\times 100$$

**Workflow:** Upload file → inspect trace → set baseline limits → set peak limits → read result.
"""
)

# ── File upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload DSC data file (CSV or tab-delimited TXT)",
    type=["csv", "txt", "dat", "asc"],
)

if uploaded is None:
    # Show a demo dataset so the UI is always interactive
    st.info("No file uploaded — showing a synthetic PEO DSC trace for demonstration.")
    T_demo = np.linspace(30, 90, 600)
    # Gaussian melting peak centred at 65 °C
    peak = -2.5 * np.exp(-0.5 * ((T_demo - 65) / 4) ** 2)
    noise = np.random.default_rng(42).normal(0, 0.02, len(T_demo))
    HF_demo = -0.05 + peak + noise   # mW/mg, exothermic down convention
    df = pd.DataFrame({"Temperature_C": T_demo, "HeatFlow_mW": HF_demo})
    st.caption("Synthetic demo data — upload your own file to analyse real measurements.")
else:
    df = parse_dsc_file(uploaded)
    if df is None:
        st.stop()
    st.success(f"Loaded {len(df)} data points.")

temp = df["Temperature_C"].to_numpy()
hf_raw = df["HeatFlow_mW"].to_numpy()

# Unit conversion to J/g per °C  (i.e. normalised heat flow)
if hf_unit.startswith("mW/mg"):
    hf = hf_raw  # mW/mg → after integration over T gives mW·°C/mg = mJ/mg = J/g
    area_unit = "J/g"
elif hf_unit.startswith("W/g"):
    hf = hf_raw * 1000  # W/g → mW/g, then /1000 → J/g after integration?
    # W/g × °C = J/g  ✓
    hf = hf_raw          # W/g integrated over °C gives W·°C/g = J/g  ✓
    area_unit = "J/g"
else:
    # raw mW — need to convert to J/g
    # ΔH [J/g] = (area [mW·°C] / scan_rate [°C/min]) × 60 [s/min] / mass [mg] / 1000 [mW→W]×1000[J/kJ]
    # = area × 60 / (scan_rate × mass)    [mW·°C × s/min / (°C/min × mg)]
    # = area × 60 / scan_rate / mass      [mW·s/mg] = [mJ/mg] = [J/g]
    hf = hf_raw / (sample_mass_mg if sample_mass_mg else 1.0)
    area_unit = "mW·°C/mg  ×60/scan_rate → J/g"

# ── Temperature range sliders ─────────────────────────────────────────────────
T_min, T_max = float(temp.min()), float(temp.max())
T_range = T_max - T_min

col1, col2 = st.columns(2)

with col1:
    st.subheader("Baseline limits")
    bl_start, bl_end = st.slider(
        "Baseline temperature range (°C)",
        min_value=T_min, max_value=T_max,
        value=(T_min, T_max),
        step=0.1,
        key="baseline",
    )

with col2:
    st.subheader("Peak integration limits")
    pk_start, pk_end = st.slider(
        "Peak temperature range (°C)",
        min_value=T_min, max_value=T_max,
        value=(
            float(np.percentile(temp, 30)),
            float(np.percentile(temp, 80)),
        ),
        step=0.1,
        key="peak",
    )

# ── Compute ───────────────────────────────────────────────────────────────────
# Apply baseline over full trace
bl_full = linear_baseline(temp, hf, bl_start, bl_end)
hf_corrected = hf - bl_full

# Integrate peak
mask_peak = (temp >= pk_start) & (temp <= pk_end)
T_pk  = temp[mask_peak]
HF_pk = hf_corrected[mask_peak]

delta_H = None
chi_c   = None

if len(T_pk) >= 2:
    area = trapezoid(HF_pk, T_pk)

    # For raw mW, apply scan rate conversion
    if hf_unit.startswith("mW  (raw"):
        delta_H = abs(area) * 60.0 / scan_rate   # → J/g
    else:
        delta_H = abs(area)                        # already J/g

    chi_c = crystallinity(delta_H, ref_dH, peo_wt_frac)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=temp, y=hf, name="Raw heat flow",
    line=dict(color="#4C78A8", width=1.5),
))

fig.add_trace(go.Scatter(
    x=temp, y=bl_full, name="Baseline",
    line=dict(color="#F58518", width=1.5, dash="dash"),
))

fig.add_trace(go.Scatter(
    x=temp, y=hf_corrected, name="Baseline-corrected",
    line=dict(color="#54A24B", width=1.5),
))

if len(T_pk) >= 2:
    fig.add_trace(go.Scatter(
        x=np.concatenate([T_pk, T_pk[::-1]]),
        y=np.concatenate([HF_pk, np.zeros(len(HF_pk))]),
        fill="toself",
        fillcolor="rgba(229,134,6,0.25)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Integrated area",
        hoverinfo="skip",
    ))

# Vertical lines for limits
for x, label, color in [
    (bl_start,  "BL start",  "#636EFA"),
    (bl_end,    "BL end",    "#636EFA"),
    (pk_start,  "Peak start","#EF553B"),
    (pk_end,    "Peak end",  "#EF553B"),
]:
    fig.add_vline(x=x, line=dict(color=color, width=1, dash="dot"),
                  annotation_text=label, annotation_position="top")

fig.update_layout(
    xaxis_title="Temperature (°C)",
    yaxis_title="Heat Flow (instrument units)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    height=480,
    margin=dict(t=60),
)

st.plotly_chart(fig, use_container_width=True)

# ── Results ───────────────────────────────────────────────────────────────────
st.subheader("Results")

res_col1, res_col2, res_col3, res_col4 = st.columns(4)

with res_col1:
    st.metric(
        "ΔHm (sample)",
        f"{delta_H:.2f} J/g" if delta_H is not None else "—",
    )

with res_col2:
    st.metric(
        "ΔH°m (reference PEO)",
        f"{ref_dH:.1f} J/g",
    )

with res_col3:
    st.metric(
        "PEO weight fraction",
        f"{peo_wt_frac:.3f}",
    )

with res_col4:
    st.metric(
        "Crystallinity χc",
        f"{chi_c:.1f} %" if chi_c is not None else "—",
        help="χc = ΔHm / (ΔH°m × w_PEO) × 100",
    )

if chi_c is not None:
    if chi_c > 100:
        st.warning(
            f"Crystallinity > 100% ({chi_c:.1f}%). "
            "Check your baseline limits, peak limits, and whether the heat flow units are correct."
        )
    elif chi_c > 80:
        st.info(f"High crystallinity ({chi_c:.1f}%) — typical for pure, dry PEO.")
    else:
        st.success(f"Crystallinity: **{chi_c:.1f}%**")

# ── Equation summary ──────────────────────────────────────────────────────────
with st.expander("Calculation details"):
    st.markdown(f"""
| Parameter | Value |
|-----------|-------|
| Peak range | {pk_start:.1f} – {pk_end:.1f} °C |
| Baseline range | {bl_start:.1f} – {bl_end:.1f} °C |
| ΔHm (integrated area) | {f'{delta_H:.4f} J/g' if delta_H is not None else '—'} |
| ΔH°m (100% cryst. PEO) | {ref_dH} J/g |
| PEO weight fraction (w_PEO) | {peo_wt_frac} |
| **Crystallinity χc** | **{f'{chi_c:.2f} %' if chi_c is not None else '—'}** |

**Formula:**

$$\\chi_c = \\frac{{|\\Delta H_m|}}{{\\Delta H^\\circ_m \\times w_{{\\text{{PEO}}}}}} \\times 100$$

**Reference ΔH°m values for 100% crystalline PEO:**
- 196.6 J/g — Wunderlich, *Macromolecular Physics* (most widely used)
- 205.4 J/g — Hay, *Polymer* (alternative)

**Note on heat flow convention:** Some instruments report exothermic heat flow as positive, others as negative. The absolute value is taken for crystallinity calculation.
""")

# ── Raw data preview ──────────────────────────────────────────────────────────
with st.expander("Raw data preview"):
    st.dataframe(df.head(200), use_container_width=True)
    csv_out = df.to_csv(index=False)
    st.download_button("Download parsed data as CSV", csv_out, "dsc_parsed.csv", "text/csv")
