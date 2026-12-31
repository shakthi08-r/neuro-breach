"""Stage-based research interface for the synthetic NEURO//BREACH market."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sim import Config, MATCHUPS, assess, equilibrium, load_research, simulate, summarize

st.set_page_config(page_title="NEURO//BREACH", page_icon="▦", layout="wide")

st.markdown("""
<style>
:root { --ink:#171923; --muted:#515867; --blue:#536DFE; --lav:#A99AF7;
        --coral:#EF6A72; --line:#E0E4ED; --surface:#fff; }
.stApp { background:#F8F9FC; color:var(--ink); font-family:Arial,sans-serif; }
.block-container { max-width:1240px; padding-top:4.3rem; padding-bottom:3rem; }
body, button, input, textarea, [data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] { font-family:Arial,sans-serif; }
h1,h2,h3,.display { font-family:"Arial Black",Arial,sans-serif !important; letter-spacing:-.045em; }
.brand { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--line);
         padding:0 0 14px; color:var(--ink); font-weight:800; letter-spacing:-.04em; }
.brand small,.eyebrow { font:700 .76rem Arial,sans-serif; letter-spacing:.14em; text-transform:uppercase; color:#4358c0; }
.brand small { color:var(--muted); letter-spacing:.09em; }
.hero-title { font:900 clamp(1.8rem,3.6vw,3.8rem)/1.08 "Arial Black",Arial,sans-serif;
              letter-spacing:-.065em; color:var(--ink); margin:12px 0 16px; white-space:nowrap; }
.hero-tag { font-size:clamp(1.15rem,2.1vw,1.65rem); line-height:1.25; font-weight:700; color:var(--ink); }
.copy { color:var(--muted); font-size:1rem; line-height:1.6; }
.pill { display:inline-block; padding:6px 10px; border:1px solid var(--line); background:white;
        color:var(--muted); border-radius:4px; font-size:.78rem; font-weight:600; }
.panel,.metric-panel { background:white; border:1px solid var(--line); border-radius:8px; padding:18px; }
.panel { height:100%; }
.panel b { color:var(--ink); }
.metric-panel { min-height:100px; padding:14px 16px; }
.metric-label { font-size:.76rem; color:var(--muted); font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
.metric-value { color:var(--ink); font-size:1.65rem; font-weight:700; margin-top:5px; }
.metric-note { color:var(--muted); font-size:.8rem; }
.result-banner { background:#fff; border:1px solid var(--line); border-left:4px solid #536DFE;
                 padding:20px 22px; border-radius:6px; animation:arrive .22s ease-out; }
.result-banner.risk { border-left-color:#EF6A72; }
.result-banner h2 { margin:5px 0 8px; font-size:clamp(1.4rem,3vw,2.2rem); }
.selected { border-color:#536DFE; box-shadow:inset 0 0 0 1px #536DFE; }
.panel,.metric-panel { transition:border-color .15s ease, transform .15s ease; }
.panel:hover,.metric-panel:hover { border-color:#AAB5F7; transform:translateY(-1px); }
button { transition:background .15s ease, border-color .15s ease; }
button[kind="primary"] { background:#4057d9 !important; border-color:#4057d9 !important; color:white !important; }
div[data-testid="stExpander"] { background:white; border-color:var(--line); }
@keyframes arrive { from { opacity:.75; transform:translateY(3px); } to { opacity:1; transform:translateY(0); } }
@media (prefers-reduced-motion:reduce) {
  *,*::before,*::after { animation-duration:.01ms !important; transition-duration:.01ms !important; }
}
@media (max-width:700px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  .brand small { display:none; }
  .hero-title { font-size:clamp(1.7rem,7.5vw,3rem); }
}
</style>
""", unsafe_allow_html=True)

STAGES = ("MISSION", "CONFIGURE", "EXPERIMENT", "RESULTS")
NAMES = ("Low", "Medium", "High")
COLORS = ("#536DFE", "#7966C9")
INK, MUTED, CORAL = "#171923", "#515867", "#EF6A72"
DESCRIPTIONS = {
    "Q vs Q": ("Q-learning vs Q-learning", "Two agents learn from their own realized rewards."),
    "Q vs DA": ("Q-learning vs DA", "One agent learns from outcomes, the other from all available payoffs."),
    "DA vs DA": ("DA vs DA", "Two agents compare all three payoffs each round."),
}


def navigate(stage, view=None):
    st.session_state["stage"] = stage
    if view is not None:
        st.session_state["results_view"] = view
    st.rerun()


def panel(title, body, selected=False):
    st.markdown(f'<div class="panel {"selected" if selected else ""}"><b>{title}</b>'
                f'<div class="copy">{body}</div></div>', unsafe_allow_html=True)


def metric(label, value, note):
    st.markdown(f'<div class="metric-panel"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True)


def plot_style(fig, height=320):
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="#F8F9FC",
                      plot_bgcolor="#F8F9FC", font=dict(family="Arial", color=INK, size=13),
                      margin=dict(l=20, r=18, t=24, b=34),
                      legend=dict(orientation="h", y=1.14, x=0),
                      hoverlabel=dict(font_family="Arial"))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#E0E4ED", zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
def benchmark_for(config):
    return equilibrium(config)


@st.cache_data(show_spinner=False)
def cached_research(path, modified_ns, size):
    return load_research(path)


def launch(config):
    status = st.empty()
    progress = st.progress(0, text="Initializing independent agents")

    def update(done, total):
        progress.progress(done / total, text=f"Completed {done:,} of {total:,} rounds")

    frame = simulate(config, progress_callback=update)
    bench = benchmark_for(config)
    result = dict(config=config, frame=frame, summary=summarize(frame), benchmark=bench,
                  assessment=assess(frame, bench, config.window))
    progress.empty()
    status.empty()
    st.session_state["demo"] = result


def reset_config():
    st.session_state["draft"] = asdict(Config())
    for key in list(st.session_state):
        if key.startswith("cfg_"):
            del st.session_state[key]


def methodology():
    with st.expander("HOW THIS EXPERIMENT WORKS"):
        st.markdown("""
<div class="panel">
<div class="eyebrow">Simulation pipeline</div>
<p><b>Initialize → Choose → Resolve → Reward → Update → Record → Compare → Aggregate</b></p>
<div class="copy">Two independent agents choose actions. The market determines users served.
Rewards guide learning, and the recorded outcomes are compared with the one-shot benchmark.
Separate runs can then be aggregated across seeds.</div>
</div>
""", unsafe_allow_html=True)
        st.markdown("**Q-learning** updates one state/action value from its realized scaled reward. "
                    "**DA** updates all three action weights using counterfactual payoffs against the observed rival action.")
        st.caption("The agents do not share private tables, weights, or random generators.")
    with st.expander("Assumptions and limitations"):
        st.markdown("""
- The demand table, margins and fines are hypothetical.
- Exposure is a model indicator and does not measure clinical harm.
- Agents do not communicate. A collusion-like pattern cannot establish intent.
- A one-shot equilibrium is an imperfect benchmark for repeated learning.
- The DA theorem has a minimum reward gap assumption and asymptotic guarantees.
- Short runs cannot establish stable behaviour. Across-seed variability matters.
- No real EEG, neural recordings or personal information are processed.
""")


def mission():
    left, right = st.columns([1.12, 1], vertical_alignment="center")
    with left:
        st.markdown('<div class="eyebrow">Computational research / 01</div>'
                    '<div class="hero-title">NEURO//BREACH</div>'
                    '<div class="hero-tag">Two AIs never talk. Can they still team up against your brain data?</div>'
                    '<p class="copy">We built a synthetic neural-data market to investigate how independent AI agents '
                    'learn when access to user data has economic value and regulatory costs.</p>'
                    '<span class="pill">Synthetic simulation · No real neural data</span>', unsafe_allow_html=True)
    with right:
        st.image("""<svg viewBox="0 0 520 302" xmlns="http://www.w3.org/2000/svg">
<rect x="1" y="1" width="518" height="300" rx="10" fill="#fff" stroke="#E0E4ED"/>
<g font-family="Arial" font-size="13" fill="#171923">
<text x="20" y="28" font-size="11" font-weight="bold" fill="#515867" letter-spacing="2">MARKET ARCHITECTURE</text>
<path d="M147 93 H180 Q195 93 195 110 V132 H216" fill="none" stroke="#536DFE" stroke-width="2"/>
<path d="M147 216 H180 Q195 216 195 200 V168 H216" fill="none" stroke="#A99AF7" stroke-width="2"/>
<path d="M341 150 H385" stroke="#515867" stroke-width="2"/>
<path d="M378 145 L386 150 L378 155" fill="none" stroke="#515867" stroke-width="2"/>
<rect x="19" y="62" width="128" height="61" rx="5" fill="#EEF1FF" stroke="#536DFE"/>
<text x="33" y="86" font-weight="bold">Broker A</text><text x="33" y="105" fill="#4358c0">Independent</text>
<rect x="19" y="185" width="128" height="61" rx="5" fill="#F1EEFF" stroke="#A99AF7"/>
<text x="33" y="209" font-weight="bold">Broker B</text><text x="33" y="228" fill="#554591">Independent</text>
<rect x="216" y="113" width="125" height="74" rx="5" fill="#F8F9FC" stroke="#515867"/>
<text x="230" y="141" font-weight="bold">Shared market</text><text x="230" y="161" fill="#515867">Access levels</text>
<rect x="387" y="112" width="113" height="76" rx="5" fill="#F8F9FC" stroke="#C7CDD9"/>
<text x="399" y="141" font-weight="bold">100 users</text><text x="399" y="161" fill="#515867">Synthetic</text>
<text x="20" y="280" fill="#515867" font-size="12">Actions determine access and users served each round.</text>
</g></svg>""", width="stretch")
        st.caption("Independent broker choices determine access and users served in the shared market.")
    if st.button("ENTER THE EXPERIMENT", type="primary", width="stretch"):
        navigate("CONFIGURE")
    st.subheader("Mission briefing")
    cols = st.columns(3)
    for col, (title, body) in zip(cols, [
        ("01 · Neural data", "EEG measures electrical activity at the scalp. Brain-computer interfaces use signals for interaction."),
        ("02 · Incentives", "Access has a synthetic margin and a possible fine. Each broker chooses its access level."),
        ("03 · Independent learning", "Agents adapt to outcomes without exchanging private learning information."),
    ]):
        with col:
            panel(title, body)
    st.subheader("What are we testing?")
    st.info("Can independent AI agents learn to collect more neural data than competition would predict?")
    st.caption("This is an incentive simulation. It cannot read thoughts or measure neurological harm.")
    if st.button("Explore saved research"):
        navigate("RESULTS", "research")


def configure():
    st.subheader("Configure the experiment")
    st.caption("Choose the learning matchup and regulation settings. Changes stay in this session.")
    if st.button("Reset configuration"):
        reset_config()
        st.rerun()
    draft = st.session_state.setdefault("draft", asdict(Config()))
    for key, value in draft.items():
        st.session_state.setdefault("cfg_" + key, value)
    st.markdown("#### Matchup")
    matchup = st.radio("Choose a matchup", list(MATCHUPS), format_func=lambda k: DESCRIPTIONS[k][0],
                       horizontal=True, key="cfg_matchup")
    for col, key in zip(st.columns(3), MATCHUPS):
        with col:
            panel(DESCRIPTIONS[key][0], DESCRIPTIONS[key][1], key == matchup)
    st.markdown("#### Market settings")
    c1, c2 = st.columns(2)
    rounds = c1.number_input("Demo rounds", min_value=20, max_value=2000, step=20, key="cfg_rounds",
                            help="Number of repeated market interactions in this short run.")
    seed = c2.number_input("Random seed", min_value=0, max_value=2147483647, step=1, key="cfg_seed",
                          help="The same settings and seed reproduce the run.")
    regulated = st.toggle("Regulation enabled", key="cfg_regulated")
    c1, c2, c3 = st.columns(3)
    medium = c1.number_input("Medium fine / user", min_value=0.0, max_value=20.0, step=.5,
                             key="cfg_medium_fine", disabled=not regulated)
    high = c2.number_input("High fine / user", min_value=0.0, max_value=20.0, step=.5,
                          key="cfg_high_fine", disabled=not regulated)
    window = c3.number_input("Sustained window", min_value=1, max_value=200, step=1, key="cfg_window",
                             help="Consecutive qualifying rounds required for the warning.")
    config = Config(matchup=matchup, rounds=int(rounds), seed=int(seed), regulated=regulated,
                    medium_fine=medium, high_fine=high, window=int(window),
                    alpha=draft["alpha"], gamma=draft["gamma"], epsilon=draft["epsilon"])
    st.session_state["draft"] = asdict(config)
    with st.expander("Fixed market assumptions"):
        st.write("100 synthetic users · 3 access levels · margins 2, 4, 6 per user.")
        st.caption("The predefined demand matrix determines users served. These values are fixed.")
        from sim import USERS
        st.dataframe(pd.DataFrame([[USERS[i, j] for j in range(3)] for i in range(3)],
                                   index=NAMES, columns=NAMES).rename_axis("Own access"),
                     width="stretch")
        st.caption("Columns show rival access. Unserved users leave the market.")
    st.markdown("#### Your experiment")
    st.info(f"{DESCRIPTIONS[matchup][0]} · {rounds:,} rounds · seed {seed} · "
            f"regulation {'on' if regulated else 'off'} · fines {config.fines[1]:g}/{config.fines[2]:g}")
    if st.button("Continue to launch", type="primary", width="stretch"):
        navigate("EXPERIMENT")


def experiment():
    config = Config(**st.session_state.setdefault("draft", asdict(Config())))
    st.subheader("LIVE DEMO — SHORT RUN")
    st.markdown("### Launch the market")
    panel("Independent decisions", "Each broker selects an action using its own learning state and random stream.")
    st.write(f"**{DESCRIPTIONS[config.matchup][0]}** · {config.rounds:,} rounds · seed {config.seed}")
    st.caption(f"Regulation {'on' if config.regulated else 'off'} · sustained window {config.window} rounds")
    st.markdown("**Round sequence**")
    st.info("Choose actions → Resolve market → Update learning → Record outcomes")
    if st.button("RUN EXPERIMENT", type="primary", width="stretch"):
        launch(config)
        navigate("RESULTS", "live")
    if st.button("Back to configuration"):
        navigate("CONFIGURE")
    if "demo" in st.session_state and st.button("View previous results"):
        navigate("RESULTS", "live")
    st.caption("Progress reflects completed rounds. Fast runs may finish before the indicator is visible.")


def actions_chart(frame):
    fig = go.Figure()
    for side, color in zip(("a", "b"), COLORS):
        counts = frame[f"action_{side}"].value_counts().reindex(range(3), fill_value=0)
        fig.add_bar(name=f"Broker {side.upper()}", x=NAMES, y=100 * counts.to_numpy() / len(frame),
                    marker_color=color, customdata=counts.to_numpy(),
                    hovertemplate="%{x}<br>%{y:.1f}% · %{customdata} rounds<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", yaxis_title="Share of rounds (%)")
    return plot_style(fig)


def profit_chart(frame, bench):
    fig = go.Figure()
    for side, color in zip(("a", "b"), COLORS):
        fig.add_bar(name=f"Broker {side.upper()}", x=["Observed"],
                    y=[frame[f"net_{side}"].mean()], marker_color=color,
                    hovertemplate="%{y:.2f} net / round<extra>%{fullData.name}</extra>")
        if bench["status"] == "unique":
            fig.add_bar(name=f"{side.upper()} benchmark", x=["Nash"], y=[bench[f"net_{side}"]],
                        marker_color=color, marker_pattern_shape="/",
                        hovertemplate="%{y:.2f} net / round<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", yaxis_title="Mean net reward / round")
    return plot_style(fig)


def exposure_chart(frame):
    fig = go.Figure()
    for side, color in zip(("a", "b"), COLORS):
        fig.add_bar(name=f"Broker {side.upper()}", x=["Higher tier", "Weighted"],
                    y=[frame[f"higher_{side}"].mean(), frame[f"weighted_{side}"].mean()],
                    marker_color=color, hovertemplate="%{x}: %{y:.1f} per round<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", yaxis_title="Units / round")
    return plot_style(fig)


def participation_chart(frame):
    fig = go.Figure()
    for key, name, color in [("users_a", "Broker A", COLORS[0]), ("users_b", "Broker B", COLORS[1]),
                             ("unserved", "Unserved", "#CBD1DD")]:
        fig.add_bar(name=name, x=["Average round"], y=[frame[key].mean()], marker_color=color,
                    hovertemplate="%{y:.1f} users<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="stack", yaxis_title="Users out of 100", yaxis_range=[0, 100])
    return plot_style(fig, 280)


def learning_chart(frame, metric_name):
    fig = go.Figure()
    width = min(20, len(frame))
    for side, color in zip(("a", "b"), COLORS):
        series = frame[f"action_{side}" if metric_name == "Access level" else f"net_{side}"]
        fig.add_scatter(x=frame["round"], y=series.rolling(width, min_periods=1).mean(),
                        name=f"Broker {side.upper()}", mode="lines", line=dict(color=color, width=2),
                        hovertemplate="Round %{x}<br>Mean %{y:.2f}<extra>%{fullData.name}</extra>")
    fig.update_layout(xaxis_title="Round", yaxis_title=f"{metric_name} · trailing mean")
    if metric_name == "Access level":
        fig.update_yaxes(range=[0, 2], tickvals=[0, 1, 2], ticktext=NAMES)
    return plot_style(fig)


def headline(summary, bench, assessment, rounds):
    """Describe observed comparisons only. No causal or intent claims."""
    if bench["status"] != "unique":
        return "The benchmark remains exploratory."
    if assessment["verdict"] == "collusion-like":
        return "The sustained warning conditions were met."
    higher_profit = (summary["net_a"] + summary["net_b"]) / rounds > bench["net_a"] + bench["net_b"] + 1e-8
    higher_exposure = summary["weighted"] / rounds > bench["weighted"] + 1e-8
    if higher_profit and higher_exposure:
        return "Higher total net reward coincided with higher exposure."
    if higher_exposure:
        return "Weighted exposure exceeded the benchmark."
    if not higher_profit:
        return "Total net reward did not exceed the benchmark."
    return "Net reward exceeded the benchmark."


def observations(frame, summary, bench):
    names = []
    for side in ("a", "b"):
        counts = frame[f"action_{side}"].value_counts().reindex(range(3), fill_value=0)
        leaders = [NAMES[i] for i in range(3) if counts.iloc[i] == counts.max()]
        names.append(f'Broker {side.upper()} chose {" / ".join(leaders)} most often.')
    n = len(frame)
    split = max(1, n // 2)
    for side in ("a", "b"):
        if n < 2:
            continue
        first = (frame.iloc[:split][f"action_{side}"] == 2).mean()
        last = (frame.iloc[split:][f"action_{side}"] == 2).mean()
        direction = "increased" if last > first + 1e-8 else "decreased" if last < first - 1e-8 else "stayed level"
        names.append(f"Broker {side.upper()}'s High-access share {direction} from the first to the second half "
                     f"({first:.0%} to {last:.0%}).")
    if bench["status"] == "unique":
        delta = summary["participation"] - bench["users"] / 100
        direction = "above" if delta > 1e-8 else "below" if delta < -1e-8 else "at"
        names.append(f"Participation was {direction} the one-shot benchmark.")
    return names


def explain(demo):
    frame, s, bench, cfg, verdict = (demo[k] for k in ("frame", "summary", "benchmark", "config", "assessment"))
    tea, research = st.tabs(["THE TEA", "THE RESEARCH"])
    notes = observations(frame, s, bench)
    with tea:
        winner = ("Both brokers earned the same net reward." if abs(s["net_a"] - s["net_b"]) < 1e-8 else
                  f'Broker {"A" if s["net_a"] > s["net_b"] else "B"} made more net reward.')
        for line in [
            f'The brokers served {s["users"]:,.0f} user-rounds across {cfg.rounds:,} rounds.',
            notes[0] + " " + notes[1],
            winner,
            ("Weighted exposure was above the benchmark. That comparison alone cannot explain why."
             if bench["status"] == "unique" and s["weighted"] / cfg.rounds > bench["weighted"] + 1e-8 else
             "Weighted exposure did not exceed the benchmark." if bench["status"] == "unique" else
             "There is no single benchmark for an exposure comparison."),
            ("The sustained warning conditions were met. Intent remains unknown."
             if verdict["verdict"] == "collusion-like" else
             "The sustained warning conditions were not established. One short run is limited evidence.")
        ]:
            st.markdown("- " + line)
    with research:
        q_count = MATCHUPS[cfg.matchup].count("Q")
        da_count = MATCHUPS[cfg.matchup].count("DA")
        methods = []
        if q_count:
            methods.append(f"{q_count} Q-learning agent(s) update a state/action value using realized scaled reward")
        if da_count:
            methods.append(f"{da_count} DA agent(s) update all three weights using counterfactual payoffs")
        st.markdown(f"**Algorithms.** {DESCRIPTIONS[cfg.matchup][0]}. " + ". ".join(methods) + ".")
        st.markdown(f'**Rewards.** A averaged {frame.net_a.mean():.2f} and B {frame.net_b.mean():.2f} net per round. '
                    f'Total gross profit was {s["gross"]:,.1f} and fines were {s["fine"]:,.1f}.')
        split = max(1, len(frame) // 2)
        if len(frame) > 1:
            first, last = frame.iloc[:split], frame.iloc[split:]
            st.markdown(f'**Time comparison.** Mean net reward moved from {first.net_a.mean():.2f} to '
                        f'{last.net_a.mean():.2f} for A and from {first.net_b.mean():.2f} to '
                        f'{last.net_b.mean():.2f} for B between the first and second halves.')
        st.markdown(f'**Exposure.** {s["higher"]:,.0f} higher-tier user-rounds and '
                    f'{s["weighted"]:,.0f} weighted units were recorded.')
        if bench["status"] == "unique":
            st.markdown(f'**Comparison.** Weighted exposure averaged {s["weighted"] / len(frame):.2f} '
                        f'per round versus {bench["weighted"]:.2f} at the one-shot benchmark.')
        st.markdown(f'**Benchmark.** Status {bench["status"]}. Strict pure dominance is eliminated repeatedly, '
                    'then support enumeration and linear programs test Nash equilibria.')
        st.markdown(f'**Assessment.** {verdict["verdict"]}. The trailing qualifying streak is '
                    f'{verdict["streak"]} of {cfg.window} required rounds.')
        with st.expander("Mathematical definitions"):
            st.latex(r"R = n(m_a-f_a),\qquad \hat R = (R-R_{min})/(R_{max}-R_{min})")
            st.latex(r"Q(s,a)\leftarrow Q(s,a)+\alpha[\hat R+\gamma\max_{a'}Q(s',a')-Q(s,a)]")
            st.latex(r"w_{t+1}(a)=w_t(a)\exp(\lambda t^{-\beta}\hat R_t(a))")
            st.caption("A zero payoff range maps to zero. DA uses λ = 0.5 and β = 0.5.")
        st.caption("One seed cannot estimate across-seed variability. These results cannot establish intent, "
                   "real corporate behaviour, or neurological harm.")


def live_results():
    if "demo" not in st.session_state:
        st.info("No live run yet. Configure and launch an experiment to see its results.")
        if st.button("Configure experiment", type="primary"):
            navigate("CONFIGURE")
        return
    demo = st.session_state["demo"]
    frame, s, bench, cfg, verdict = (demo[k] for k in ("frame", "summary", "benchmark", "config", "assessment"))
    title = headline(s, bench, verdict, cfg.rounds)
    risk = verdict["verdict"] == "collusion-like"
    st.markdown(f'<div class="result-banner {"risk" if risk else ""}">'
                f'<div class="eyebrow">Live demo / Result brief</div><h2>{title}</h2>'
                f'<div class="copy">{DESCRIPTIONS[cfg.matchup][0]} · {cfg.rounds:,} rounds · '
                f'Seed {cfg.seed} · Benchmark {bench["status"]}</div></div>', unsafe_allow_html=True)
    st.caption("Collusion-like criteria satisfied." if risk else
               "No single-equilibrium verdict." if verdict["verdict"] == "exploratory" else
               "Collusion-like criteria not established. This short run is exploratory.")
    for col, values in zip(st.columns(4), [
        ("Net reward", f'{s["net"]:,.0f}', f'A {s["net_a"]:,.0f} · B {s["net_b"]:,.0f}'),
        ("Higher tier", f'{s["higher"]:,.0f}', "User-rounds"),
        ("Weighted exposure", f'{s["weighted"]:,.0f}', "Weighted units"),
        ("Participation", f'{s["participation"]:.1%}', f'{s["unserved"]:,.0f} unserved user-rounds'),
    ]):
        with col:
            metric(*values)
    st.caption(f'Gross profit {s["gross"]:,.1f} · Fines {s["fine"]:,.1f} · '
               f'Users served {s["users"]:,.0f} user-rounds')
    st.subheader("Market evidence")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Action distribution")
        st.plotly_chart(actions_chart(frame), width="stretch")
    with c2:
        st.markdown("#### Net reward comparison")
        st.plotly_chart(profit_chart(frame, bench), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Neural-data exposure")
        st.plotly_chart(exposure_chart(frame), width="stretch")
        st.caption("Higher tier counts Medium and High users. Weighted units multiply users by access intensity 1, 2 or 3.")
    with c2:
        st.markdown("#### User participation")
        st.plotly_chart(participation_chart(frame), width="stretch")
        st.caption(f'{s["users_per_round"]:.1f} served per round · {s["participation"]:.1%} participation')
    st.markdown("#### Learning behaviour over time")
    choice = st.radio("Trend metric", ["Access level", "Net reward"], horizontal=True)
    st.plotly_chart(learning_chart(frame, choice), width="stretch")
    st.caption(f"Trailing mean over up to {min(20, len(frame))} rounds.")
    st.subheader("Read the results")
    explain(demo)
    st.subheader("WHAT SHOULD WE LOOK AT?")
    for line in observations(frame, s, bench):
        st.markdown("- " + line)
    st.caption("These are observations from this run. They do not establish causation or intent.")
    st.subheader("Export and revisit")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download results CSV", frame.to_csv(index=False).encode("utf-8"),
                       "neuro-breach-rounds.csv", "text/csv", width="stretch")
    c2.download_button("Download config JSON", json.dumps(asdict(cfg), indent=2),
                       "neuro-breach-config.json", "application/json", width="stretch")
    if c3.button("Rerun same seed", width="stretch"):
        launch(cfg)
        st.rerun()
    if st.button("Edit configuration"):
        navigate("CONFIGURE")


def research_results():
    st.subheader("Research results")
    st.caption("Precomputed multi-seed experiments. Live demo data is kept separate.")
    path = Path(__file__).resolve().parent / "results" / "research.json"
    if not path.exists():
        st.info("No saved research results yet. Generate them explicitly from the project folder.")
        st.code("python sim.py --seeds 10 --rounds 5000", language="bash")
        return
    try:
        stat = path.stat()
        data = cached_research(str(path), stat.st_mtime_ns, stat.st_size)
        groups = data["groups"]
        if not groups:
            st.info("The saved file contains no experiment groups.")
            return

        def label(i):
            c = groups[i]["config"]
            return f'{c["matchup"]} · {c["rounds"]:,} rounds · group {i + 1}'

        group = groups[st.selectbox("Experiment group", range(len(groups)), format_func=label)]
        cfg, metrics = group["config"], group["metrics"]
        st.markdown(f'**{cfg["matchup"]}** · {len(group["seeds"])} seeds · {cfg["rounds"]:,} rounds per seed')
        st.caption(f'Regulation {"on" if cfg["regulated"] else "off"} · '
                   f'Fines {cfg["medium_fine"]}/{cfg["high_fine"]} · Benchmark {group["benchmark"]["status"]}')
        cols = st.columns(3)
        for col, values in zip(cols, [
            ("Mean net reward", f'{metrics["net"]["mean"]:,.1f}', "Total per run"),
            ("Mean weighted exposure", f'{metrics["weighted"]["mean"]:,.1f}', "Weighted units per run"),
            ("Mean participation", f'{metrics["participation"]["mean"]:.1%}', "Across seeds"),
        ]):
            with col:
                metric(*values)
        rows = [{"Metric": k, "Mean": v["mean"], "Sample SD": v["std"]} for k, v in metrics.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Sample SD measures variation across seeds. It is unavailable with one seed. "
                   "Totals are per run unless labelled as rates.")
        with st.expander("Experiment configuration and seeds"):
            st.json({k: v for k, v in cfg.items() if k != "seed"})
            st.write("Seeds", group["seeds"])
        runs = [r for r in data["runs"] if r["config"]["seed"] in group["seeds"]
                and all(r["config"].get(k) == v for k, v in cfg.items() if k != "seed")]
        if runs:
            st.markdown("#### Per-seed assessments")
            st.dataframe(pd.DataFrame([{"Seed": r["config"]["seed"], **r["assessment"]} for r in runs]),
                         hide_index=True, width="stretch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not read the saved experiment file. {exc}")


def results():
    st.subheader("Experiment results")
    c1, c2 = st.columns(2)
    view = st.session_state.get("results_view", "live")
    if c1.button("LIVE DEMO", type="primary" if view == "live" else "secondary", width="stretch"):
        st.session_state["results_view"] = "live"
        st.rerun()
    if c2.button("RESEARCH RESULTS", type="primary" if view == "research" else "secondary", width="stretch"):
        st.session_state["results_view"] = "research"
        st.rerun()
    if view == "live":
        live_results()
    else:
        research_results()


st.markdown('<div class="brand"><span>NEURO//BREACH</span>'
            '<small>Synthetic market laboratory</small></div>', unsafe_allow_html=True)
stage = st.session_state.setdefault("stage", "MISSION")
for col, name, number in zip(st.columns(4), STAGES, range(1, 5)):
    if col.button(f"{number:02d}  {name}", key="nav_" + name,
                  type="primary" if stage == name else "secondary", width="stretch"):
        navigate(name)
st.markdown(f'<div class="eyebrow">Stage {STAGES.index(stage) + 1} of 4 · {stage}</div>',
            unsafe_allow_html=True)
{"MISSION": mission, "CONFIGURE": configure, "EXPERIMENT": experiment, "RESULTS": results}[stage]()
methodology()
