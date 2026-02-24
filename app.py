import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
from scipy.stats import gaussian_kde

from logic import engineer_features, load_model, generate_predictions

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="PulseIQ · Workforce Intelligence",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# =========================================================
# GLOBAL STYLES
# =========================================================
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Space+Grotesk:wght@300;400;500;600&display=swap" rel="stylesheet">

<style>
*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
    background-color: #04070f;
    color: #dce8f5;
    font-size: 14px;
    line-height: 1.6;
}

body::before {
    content: '';
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 70% 55% at 15% 5%,  rgba(6,182,212,0.09) 0%, transparent 55%),
        radial-gradient(ellipse 55% 45% at 88% 90%, rgba(139,92,246,0.08) 0%, transparent 55%),
        radial-gradient(ellipse 40% 35% at 50% 50%, rgba(6,182,212,0.03)  0%, transparent 65%);
    pointer-events: none;
    z-index: 0;
}

body::after {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(1px 1px at 12% 18%, rgba(255,255,255,0.60) 0%, transparent 100%),
        radial-gradient(1px 1px at 34% 72%, rgba(255,255,255,0.40) 0%, transparent 100%),
        radial-gradient(1px 1px at 56% 31%, rgba(255,255,255,0.50) 0%, transparent 100%),
        radial-gradient(1px 1px at 78% 58%, rgba(255,255,255,0.35) 0%, transparent 100%),
        radial-gradient(1px 1px at 91% 14%, rgba(255,255,255,0.55) 0%, transparent 100%),
        radial-gradient(1px 1px at 23% 89%, rgba(255,255,255,0.30) 0%, transparent 100%),
        radial-gradient(1.5px 1.5px at 67% 82%, rgba(255,255,255,0.45) 0%, transparent 100%),
        radial-gradient(1px 1px at 45% 5%,  rgba(255,255,255,0.40) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    max-width: 880px !important;
    padding: 2.5rem 2rem 5rem !important;
    margin: 0 auto !important;
}

/* HERO */
.hero {
    position: relative;
    text-align: center;
    padding: 3rem 2rem 2.8rem;
    margin-bottom: 2rem;
    border-radius: 20px;
    background: linear-gradient(160deg, #07101f 0%, #0b1628 100%);
    border: 1px solid rgba(6,182,212,0.22);
    overflow: hidden;
    animation: fadeSlide 0.9s ease both;
}
.hero::before {
    content: '';
    position: absolute;
    top: -80px; left: 50%; transform: translateX(-50%);
    width: 500px; height: 260px;
    background: radial-gradient(ellipse, rgba(6,182,212,0.14) 0%, transparent 68%);
    pointer-events: none;
}
.hero-pill {
    display: inline-block;
    padding: 4px 14px;
    border: 1px solid rgba(6,182,212,0.4);
    border-radius: 100px;
    font-size: 10px;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #22d3ee;
    margin-bottom: 1.1rem;
    font-weight: 500;
}
.hero-title {
    font-family: 'Orbitron', monospace !important;
    font-size: 2.2rem !important;
    font-weight: 900 !important;
    color: #f0f8ff !important;
    letter-spacing: 0.04em !important;
    line-height: 1.15 !important;
    margin-bottom: 0.8rem !important;
}
.hero-title .accent { color: #06b6d4; }
.hero-desc {
    font-size: 13.5px;
    color: #7a9ab8;
    max-width: 480px;
    margin: 0 auto 1.4rem;
}
.hero-warn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 16px;
    background: rgba(251,191,36,0.08);
    border: 1px solid rgba(251,191,36,0.28);
    border-radius: 8px;
    font-size: 11.5px;
    color: #fbbf24;
    font-weight: 500;
}

/* QUESTION BADGE */
.q-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 14px 5px 10px;
    background: rgba(6,182,212,0.08);
    border: 1px solid rgba(6,182,212,0.25);
    border-radius: 100px;
    font-size: 10.5px;
    color: #22d3ee;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin-bottom: 0.6rem;
}
.q-num {
    background: #06b6d4;
    color: #04070f;
    font-family: 'Orbitron', monospace;
    font-size: 9px;
    font-weight: 900;
    padding: 2px 7px;
    border-radius: 100px;
}

/* SECTION LABELS */
.sec-eyebrow {
    font-family: 'Orbitron', monospace;
    font-size: 9px;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #22d3ee;
    margin-bottom: 0.3rem;
    opacity: 0.85;
}
.sec-heading {
    font-family: 'Orbitron', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: #e8f4ff;
    margin-bottom: 1.1rem;
    letter-spacing: 0.03em;
}

/* UPLOAD */
section[data-testid="stFileUploader"] {
    background: linear-gradient(135deg, #070f1d, #0b1628);
    border: 1.5px dashed rgba(6,182,212,0.3) !important;
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    transition: border-color 0.3s;
}
section[data-testid="stFileUploader"]:hover {
    border-color: rgba(6,182,212,0.65) !important;
}

/* DIVIDER */
.hr {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(6,182,212,0.25), transparent);
    margin: 2.2rem 0;
}

/* KPI CARDS */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.8rem;
}
.kpi {
    background: linear-gradient(150deg, #08111f, #0c1829);
    border: 1px solid rgba(6,182,212,0.14);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.25s, transform 0.25s;
}
.kpi:hover { border-color: rgba(6,182,212,0.4); transform: translateY(-3px); }
.kpi::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 14px 14px 0 0;
}
.kpi-cyan::before   { background: linear-gradient(90deg, #06b6d4, #0e7490); }
.kpi-violet::before { background: linear-gradient(90deg, #8b5cf6, #6d28d9); }
.kpi-green::before  { background: linear-gradient(90deg, #10b981, #059669); }
.kpi-amber::before  { background: linear-gradient(90deg, #f59e0b, #d97706); }
.kpi-label {
    font-size: 9.5px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #5a7a9a;
    font-weight: 600;
    margin-bottom: 0.45rem;
}
.kpi-val {
    font-family: 'Orbitron', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.kpi-sub { font-size: 10.5px; color: #3a5a7a; line-height: 1.4; }

/* CHART PANEL */
.panel {
    background: linear-gradient(155deg, #070f1d, #0b1628);
    border: 1px solid rgba(6,182,212,0.12);
    border-radius: 16px;
    padding: 1.2rem 1.4rem 1rem;
    margin-bottom: 0.85rem;
    position: relative;
    overflow: hidden;
}
.panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #06b6d4 0%, #8b5cf6 50%, transparent 100%);
    border-radius: 16px 16px 0 0;
    opacity: 0.65;
}
.panel-title {
    font-family: 'Orbitron', monospace;
    font-size: 8.5px;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #4a7090;
    margin-bottom: 0.75rem;
    font-weight: 600;
}

/* TABLE */
.stDataFrame {
    border-radius: 12px !important;
    border: 1px solid rgba(6,182,212,0.14) !important;
    overflow: hidden;
}

/* ETHICS */
.ethics {
    background: linear-gradient(145deg, #06101e, #091526);
    border: 1px solid rgba(139,92,246,0.22);
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-top: 2rem;
}
.ethics-head {
    font-family: 'Orbitron', monospace;
    font-size: 0.8rem;
    font-weight: 700;
    color: #a78bfa;
    margin-bottom: 1rem;
}
.ethics-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem 1.5rem;
}
.ethics-item {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    font-size: 12px;
    color: #6a8aaa;
    line-height: 1.5;
}
.ethics-dot {
    width: 5px; height: 5px;
    background: #8b5cf6;
    border-radius: 50%;
    margin-top: 6px;
    flex-shrink: 0;
}

@keyframes fadeSlide {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# CHART THEME
# =========================================================
CHART_BG = '#070f1d'
C_CYAN   = '#06b6d4'
C_VIOLET = '#8b5cf6'
C_GREEN  = '#10b981'
C_RED    = '#f87171'
C_AMBER  = '#f59e0b'
C_TEXT   = '#8ab0cc'
C_MUTED  = '#3a5a7a'
C_LABEL  = '#5a8aaa'

FIG_W = 3.8   # standard chart width
FIG_H = 2.4   # standard chart height  ← single source of truth

def apply_theme():
    plt.rcParams.update({
        'figure.facecolor':   CHART_BG,
        'axes.facecolor':     CHART_BG,
        'axes.edgecolor':     '#0d1e30',
        'axes.labelcolor':    C_LABEL,
        'xtick.color':        C_LABEL,
        'ytick.color':        C_LABEL,
        'grid.color':         '#0d1e30',
        'grid.linestyle':     '--',
        'grid.alpha':         0.5,
        'text.color':         C_TEXT,
        'font.family':        'sans-serif',
        'font.size':          8,
        'axes.spines.top':    False,
        'axes.spines.right':  False,
        'axes.spines.left':   False,
        'axes.spines.bottom': False,
    })

apply_theme()

def finish(fig):
    fig.tight_layout(pad=0.5)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =========================================================
# HERO
# =========================================================
st.markdown("""
<div class="hero">
    <div class="hero-pill">Workforce Intelligence Platform</div>
    <div class="hero-title">PULSE<span class="accent">IQ</span></div>
    <div class="hero-desc">
        Ethical AI-powered productivity analytics — built to surface early risk signals
        and guide supportive interventions, never punitive ones.
    </div>
    <div class="hero-warn">⚠ Predictions must never be used for termination or punitive action</div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# UPLOAD
# =========================================================
st.markdown('<div class="sec-eyebrow">— Data Input</div>', unsafe_allow_html=True)
st.markdown('<div class="sec-heading">Upload Employee Dataset</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Drop your CSV file here — or click to browse", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    df["week_date"] = pd.to_datetime(
        df["week_date"], format="mixed", dayfirst=True, errors="coerce"
    )
    df = df.dropna(subset=["week_date"])
    st.success("✓  Dataset loaded and validated")

    df = engineer_features(df)
    model, scaler, metrics, feature_cols = load_model()
    df = generate_predictions(model, scaler, df, feature_cols)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # KPI ROW
    # =========================================================
    st.markdown('<div class="sec-eyebrow">— Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-heading">Evaluation Metrics</div>', unsafe_allow_html=True)

    acc   = round(metrics['accuracy'] * 100, 2)
    auc   = round(metrics['roc_auc'], 3)
    total = len(df)
    risk  = int(df["Predicted_Risk"].sum())

    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi kpi-cyan">
            <div class="kpi-label">Accuracy</div>
            <div class="kpi-val" style="color:#22d3ee">{acc}%</div>
            <div class="kpi-sub">Test-set classification</div>
        </div>
        <div class="kpi kpi-violet">
            <div class="kpi-label">ROC – AUC</div>
            <div class="kpi-val" style="color:#a78bfa">{auc}</div>
            <div class="kpi-sub">Discrimination power</div>
        </div>
        <div class="kpi kpi-green">
            <div class="kpi-label">Employees</div>
            <div class="kpi-val" style="color:#34d399">{total}</div>
            <div class="kpi-sub">Records processed</div>
        </div>
        <div class="kpi kpi-amber">
            <div class="kpi-label">At-Risk</div>
            <div class="kpi-val" style="color:#fbbf24">{risk}</div>
            <div class="kpi-sub">Flagged for support</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # Q1 — MEASURABLE & FAIR PRODUCTIVITY INDICATORS
    # =========================================================
    st.markdown("""
    <div class="q-badge"><span class="q-num">Q1</span> Measurable & Fair Productivity Indicators</div>
    <div class="sec-heading">How productivity is scored fairly across task, quality & timeliness</div>
    """, unsafe_allow_html=True)

    q1c1, q1c2 = st.columns(2, gap="medium")

    with q1c1:
        st.markdown('<div class="panel"><div class="panel-title">Fair Productivity Score — Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        scores = df["fair_productivity_score"].dropna()
        ax.hist(scores, bins=28, color=C_CYAN, alpha=0.15, edgecolor='none')
        kde_x = np.linspace(scores.min(), scores.max(), 200)
        kde_y = gaussian_kde(scores)(kde_x)
        ax2 = ax.twinx()
        ax2.plot(kde_x, kde_y, color=C_CYAN, linewidth=2.2, alpha=0.95)
        ax2.fill_between(kde_x, kde_y, alpha=0.09, color=C_CYAN)
        ax2.set_yticks([]); ax2.set_frame_on(False)
        ax.set_xlabel("Score", fontsize=8, color=C_LABEL)
        ax.set_ylabel("Count", fontsize=8, color=C_LABEL)
        ax.tick_params(labelsize=7.5, colors=C_LABEL)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with q1c2:
        st.markdown(
            '<div class="panel"><div class="panel-title">Productivity Components — Weight Breakdown</div>',
            unsafe_allow_html=True
        )
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H * 0.75))
        components = ['Task Completion', 'Quality Score', 'On-Time Rate']
        means = [
            df["task_completion_ratio"].mean(),
            df["quality_norm"].mean(),
            df["on_time_norm"].mean()
        ]
        x = np.arange(len(components))
        bars = ax.bar(x, means, color=[C_CYAN, C_VIOLET, C_GREEN],
                      alpha=0.9, width=0.42, zorder=3)
        for bar in bars:
            ax.add_patch(plt.Rectangle(
                (bar.get_x(), 0), bar.get_width(), bar.get_height(),
                color='white', alpha=0.03, zorder=2
            ))
        ax.set_xticks(x)
        ax.set_xticklabels(components, fontsize=8, color=C_LABEL)
        ax.set_ylabel("Mean Normalised Value", fontsize=8, color=C_LABEL)
        ax.tick_params(labelsize=7.5, colors=C_LABEL)
        ax.set_ylim(0, max(means) + 0.2)
        ax.yaxis.grid(True, alpha=0.25)
        ax.set_axisbelow(True)
        plt.tight_layout()
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # Q2 — SUBJECTIVE FEEDBACK → QUANTIFIABLE INSIGHTS
    # =========================================================
    st.markdown("""
    <div class="q-badge"><span class="q-num">Q2</span> Subjective Feedback → Quantifiable Insights</div>
    <div class="sec-heading">How sentiment, engagement & workload satisfaction become the Morale Index</div>
    """, unsafe_allow_html=True)

    q2c1, q2c2 = st.columns(2, gap="medium")

    with q2c1:
        st.markdown('<div class="panel"><div class="panel-title">Morale Components — Low vs High Risk</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        low_risk  = df[df["productivity_risk_flag"] == 0]
        high_risk = df[df["productivity_risk_flag"] == 1]
        morale_cols = ['engagement_norm', 'workload_norm', 'sentiment_score']
        labels_m    = ['Engagement', 'Workload Sat.', 'Sentiment']
        means_low   = [low_risk[c].mean()  for c in morale_cols]
        means_high  = [high_risk[c].mean() for c in morale_cols]
        x = np.arange(len(labels_m)); w = 0.32
        ax.bar(x - w/2, means_low,  width=w, color=C_GREEN, alpha=0.85, label='Low Risk',  zorder=3)
        ax.bar(x + w/2, means_high, width=w, color=C_RED,   alpha=0.85, label='High Risk', zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(labels_m, fontsize=8, color=C_LABEL)
        ax.set_ylabel("Mean Score", fontsize=8, color=C_LABEL)
        ax.tick_params(labelsize=7.5, colors=C_LABEL)
        ax.set_ylim(0, 1.15); ax.yaxis.grid(True, alpha=0.4)
        ax.legend(fontsize=7.5, framealpha=0, labelcolor=C_TEXT)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with q2c2:
        st.markdown('<div class="panel"><div class="panel-title">Morale Index vs Productivity Score</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        colors_s = [C_RED if v == 1 else C_GREEN for v in df["productivity_risk_flag"]]
        ax.scatter(df["morale_index"], df["fair_productivity_score"],
                   c=colors_s, s=8, alpha=0.55, linewidths=0)
        z = np.polyfit(df["morale_index"].dropna(), df["fair_productivity_score"].dropna(), 1)
        xline = np.linspace(df["morale_index"].min(), df["morale_index"].max(), 100)
        ax.plot(xline, np.poly1d(z)(xline), color=C_AMBER, linewidth=1.5,
                linestyle='--', alpha=0.85)
        ax.set_xlabel("Morale Index",      fontsize=8, color=C_LABEL)
        ax.set_ylabel("Productivity Score", fontsize=8, color=C_LABEL)
        ax.tick_params(labelsize=7.5, colors=C_LABEL)
        handles = [mpatches.Patch(facecolor=C_GREEN, label='Low Risk'),
                   mpatches.Patch(facecolor=C_RED,   label='High Risk')]
        ax.legend(handles=handles, fontsize=7.5, framealpha=0, labelcolor=C_TEXT)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # Q3 — ETHICAL PREDICTIONS
    # =========================================================
    st.markdown("""
    <div class="q-badge"><span class="q-num">Q3</span> Ethical Predictions Without Damaging Morale</div>
    <div class="sec-heading">Model confidence calibration — uncertainty shown, not hidden</div>
    """, unsafe_allow_html=True)

    q3c1, q3c2 = st.columns(2, gap="medium")

    with q3c1:
        st.markdown('<div class="panel"><div class="panel-title">Risk Probability — Sorted View</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        probs_sorted = df["Risk_Probability"].sort_values().values
        pt_colors    = [C_RED if v >= 0.5 else C_GREEN for v in probs_sorted]
        ax.scatter(range(len(probs_sorted)), probs_sorted,
                   c=pt_colors, s=5, alpha=0.75, linewidths=0)
        ax.axhline(0.5, color=C_AMBER, linewidth=1.3, linestyle='--', alpha=0.8)
        ax.axhspan(0.35, 0.65, alpha=0.05, color=C_AMBER)
        ax.text(len(probs_sorted) * 0.02, 0.52, 'Uncertainty zone',
                fontsize=6.5, color=C_AMBER, alpha=0.8)
        ax.set_xlabel("Employees (sorted)", fontsize=8, color=C_LABEL)
        ax.set_ylabel("Risk Probability",   fontsize=8, color=C_LABEL)
        ax.set_ylim(-0.06, 1.06)
        ax.tick_params(labelsize=7.5, colors=C_LABEL)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with q3c2:
        st.markdown('<div class="panel"><div class="panel-title">Confusion Matrix — Model Reliability</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        sns.heatmap(
            metrics["confusion_matrix"], annot=True, fmt="d", ax=ax,
            cmap="Blues", cbar=False,
            linewidths=1.2, linecolor=CHART_BG,
            annot_kws={"size": 13, "weight": "bold", "color": "#e8f4ff"}
        )
        ax.set_xlabel("Predicted", fontsize=8, color=C_LABEL)
        ax.set_ylabel("Actual",    fontsize=8, color=C_LABEL)
        ax.set_xticklabels(['Low', 'High'], fontsize=8, color=C_TEXT)
        ax.set_yticklabels(['Low', 'High'], fontsize=8, color=C_TEXT, rotation=0)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # Q4 — LEADING INDICATORS
    # =========================================================
    st.markdown("""
    <div class="q-badge"><span class="q-num">Q4</span> Leading Indicators for Early Risk Detection</div>
    <div class="sec-heading">Which engineered signals drive the model's risk predictions most</div>
    """, unsafe_allow_html=True)

    q4c1, q4c2 = st.columns(2, gap="medium")

    with q4c1:
        st.markdown('<div class="panel"><div class="panel-title">Feature Importance — Top Predictors</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H + 0.4))
        label_map = {
            'task_completion_ratio':   'Task Completion',
            'quality_norm':            'Quality Score',
            'on_time_norm':            'On-Time Rate',
            'hours_logged':            'Hours Logged',
            'overtime_hours':          'Overtime Hours',
            'engagement_norm':         'Engagement',
            'workload_norm':           'Workload Sat.',
            'morale_index':            'Morale Index',
            'experience_years':        'Experience',
            'project_complexity_score':'Complexity',
            'burnout_index':           'Burnout Index',
            'performance_instability': 'Perf. Instability',
        }
        fi_df = (pd.DataFrame({'feature': feature_cols,
                               'importance': model.feature_importances_})
                   .sort_values('importance', ascending=True).tail(8))
        fi_df['label'] = fi_df['feature'].map(label_map).fillna(fi_df['feature'])
        threshold = fi_df['importance'].max() * 0.6
        bar_cols  = [C_RED if v > threshold else C_CYAN for v in fi_df['importance']]
        ax.barh(fi_df['label'], fi_df['importance'],
                color=bar_cols, alpha=0.85, height=0.55, zorder=3)
        ax.set_xlabel("Importance", fontsize=8, color=C_LABEL)
        ax.tick_params(axis='y', labelsize=7.5, colors=C_TEXT)
        ax.tick_params(axis='x', labelsize=7,   colors=C_LABEL)
        ax.xaxis.grid(True, alpha=0.4)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with q4c2:
        st.markdown('<div class="panel"><div class="panel-title">Burnout Index — Leading Indicator by Risk</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H + 0.4))
        risk_order = sorted(df["productivity_risk_flag"].unique())
        box_colors = [C_GREEN if v == 0 else C_RED for v in risk_order]
        sns.boxplot(
            x="productivity_risk_flag", y="burnout_index",
            data=df, palette=box_colors, order=risk_order,
            width=0.42, linewidth=1.1, ax=ax,
            flierprops=dict(marker='o', markersize=2.5,
                            markerfacecolor=C_MUTED, alpha=0.5)
        )
        ax.set_xlabel("Risk Flag  (0 = Low · 1 = High)", fontsize=8, color=C_LABEL)
        ax.set_ylabel("Burnout Index", fontsize=8, color=C_LABEL)
        ax.tick_params(labelsize=7.5, colors=C_LABEL)
        handles = [mpatches.Patch(facecolor=C_GREEN, label='Low Risk'),
                   mpatches.Patch(facecolor=C_RED,   label='High Risk')]
        ax.legend(handles=handles, fontsize=7.5, framealpha=0, labelcolor=C_TEXT)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # Q5 — PREDICTIONS → ACTIONABLE INTERVENTIONS
    # =========================================================
    st.markdown("""
    <div class="q-badge"><span class="q-num">Q5</span> Predictions → Actionable Intervention Strategies</div>
    <div class="sec-heading">How model output translates into three tiers of HR support actions</div>
    """, unsafe_allow_html=True)

    q5c1, q5c2 = st.columns(2, gap="medium")

    with q5c1:
        st.markdown('<div class="panel"><div class="panel-title">Intervention Tier Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        tier_counts = df["Recommended_Action"].value_counts()
        tier_labels = [t[:30] + '…' if len(t) > 30 else t for t in tier_counts.index]
        tier_colors = [C_RED, C_AMBER, C_GREEN][:len(tier_counts)]
        wedges, _, autotexts = ax.pie(
            tier_counts.values, labels=None,
            colors=tier_colors, autopct='%1.0f%%',
            startangle=140, pctdistance=0.75,
            wedgeprops=dict(linewidth=1.5, edgecolor=CHART_BG)
        )
        for at in autotexts:
            at.set_fontsize(8); at.set_color('#e8f4ff'); at.set_fontweight('bold')
        ax.legend(wedges, tier_labels,
                  loc='lower center', bbox_to_anchor=(0.5, -0.18),
                  fontsize=6.5, framealpha=0, labelcolor=C_TEXT, ncol=1)
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    with q5c2:
        st.markdown('<div class="panel"><div class="panel-title">Burnout Severity by Intervention Tier</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
        tier_order  = (df.groupby("Recommended_Action")["burnout_index"]
                         .median().sort_values(ascending=False).index.tolist())
        short_order = [t[:20] + '…' if len(t) > 20 else t for t in tier_order]
        df["_sa"]   = df["Recommended_Action"].apply(
            lambda x: x[:20] + '…' if len(x) > 20 else x)
        tier_pal    = {short_order[i]: [C_RED, C_AMBER, C_GREEN][i]
                       for i in range(len(short_order))}
        sns.boxplot(
            x="_sa", y="burnout_index",
            data=df, order=short_order, palette=tier_pal,
            width=0.45, linewidth=1.1, ax=ax,
            flierprops=dict(marker='o', markersize=2.5,
                            markerfacecolor=C_MUTED, alpha=0.5)
        )
        ax.set_xlabel("", fontsize=7)
        ax.set_ylabel("Burnout Index", fontsize=8, color=C_LABEL)
        ax.tick_params(axis='x', labelsize=6.5, colors=C_TEXT, rotation=10)
        ax.tick_params(axis='y', labelsize=7.5, colors=C_LABEL)
        df.drop(columns=["_sa"], inplace=True, errors='ignore')
        finish(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

    # =========================================================
    # FINAL PREDICTIONS TABLE
    # =========================================================
    st.markdown('<div class="sec-eyebrow">— Final Output</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-heading">Predictions & Recommended Actions</div>', unsafe_allow_html=True)

    display_df = df[["employee_id", "Predicted_Risk",
                      "Risk_Probability", "Recommended_Action"]].copy()
    display_df["Risk_Probability"] = display_df["Risk_Probability"].round(3)

    st.dataframe(
        display_df,
        use_container_width=True,
        height=320,
        column_config={
            "employee_id":        st.column_config.TextColumn("Employee ID"),
            "Predicted_Risk":     st.column_config.NumberColumn("Risk Flag", format="%d"),
            "Risk_Probability":   st.column_config.ProgressColumn(
                "Risk Probability", min_value=0, max_value=1, format="%.3f"),
            "Recommended_Action": st.column_config.TextColumn("Action", width="large"),
        },
        hide_index=True
    )

else:
    st.markdown("""
    <div style="text-align:center;padding:3.5rem 1rem;color:#1a2e44;
                font-family:'Orbitron',monospace;font-size:0.85rem;letter-spacing:0.1em;">
        ↑ UPLOAD A DATASET TO INITIALIZE ANALYSIS
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# ETHICS FOOTER
# =========================================================
st.markdown("""
<div class="ethics">
    <div class="ethics-head">⚖ Ethical Safeguards</div>
    <div class="ethics-grid">
        <div class="ethics-item"><div class="ethics-dot"></div>Predictions are probabilistic, not deterministic</div>
        <div class="ethics-item"><div class="ethics-dot"></div>Must NOT be used for termination or salary reduction</div>
        <div class="ethics-item"><div class="ethics-dot"></div>Designed for early support and wellbeing monitoring</div>
        <div class="ethics-item"><div class="ethics-dot"></div>AI insights must be combined with human HR review</div>
        <div class="ethics-item"><div class="ethics-dot"></div>No individual profiling or long-term data retention</div>
        <div class="ethics-item"><div class="ethics-dot"></div>This system is for support — not surveillance</div>
    </div>
</div>
""", unsafe_allow_html=True)
