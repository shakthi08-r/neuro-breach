"""NEURO//BREACH — a staged, playable synthetic market experiment."""
import base64
from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as graph
from plotly.subplots import make_subplots
import streamlit as st

from sim import (Config, EEG_BANDS, MATCHUPS, MARGINS, USERS, Simulation,
                 delete_game, equilibrium, game_record, list_games, load_game,
                 load_research, save_game, synthetic_eeg)

ROOT = Path(__file__).resolve().parent
GAME_DIR = ROOT / "results" / "games"
BLACK, PAPER, BLUE, RED = "#101010", "#F7F5EF", "#2256B7", "#B51F32"
STAGES = ("opening", "context", "data", "brokers", "rules", "configure", "game", "ending")
LABELS = ("The opening", "The context", "The data", "Meet the brokers", "Understand the rules",
          "Configure the experiment", "Start the game", "The game ends")
NAMES = ("LOW", "MEDIUM", "HIGH")
MATCH_LABELS = {"Q vs Q": "Q-learning vs Q-learning", "Q vs DA": "Q-learning vs Domination-Avoiding",
                "DA vs DA": "Domination-Avoiding vs Domination-Avoiding"}

st.set_page_config(page_title="NEURO//BREACH", page_icon="▦", layout="wide")


def font_css():
    faces = []
    for family in ("Garnet", "Cinzel"):
        path = ROOT / "assets" / "fonts" / (family + ".woff2")
        if path.is_file():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            faces.append("@font-face{font-family:'" + family + "';src:url(data:font/woff2;base64,"
                         + encoded + ") format('woff2');font-display:swap;}")
    return "".join(faces)


st.html("<style>" + font_css() + """
:root { --paper:#F7F5EF; --ink:#101010; --blue:#2256B7; --red:#B51F32; }
html,body,.stApp,[data-testid="stAppViewContainer"] { background:var(--paper) !important; color:var(--ink); }
.stApp *, .stApp *::before, .stApp *::after { border-radius:0 !important; }
body,button,input,textarea,select,.stApp,[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],[data-testid="stCaptionContainer"] { font-family:'Cinzel',serif; }
h1,h2,h3,.display { font-family:'Garnet','Cinzel',serif !important; font-weight:400 !important; line-height:1.12; }
.block-container { max-width:1120px; padding:3rem 2rem 4rem; }
header[data-testid="stHeader"] { display:none; }
[data-testid="stToolbar"],[data-testid="stDecoration"] { display:none; }
.mast { display:flex; justify-content:space-between; align-items:baseline; padding-bottom:12px;
        border-bottom:2px solid var(--ink); margin-bottom:18px; }
.brand { font-family:'Garnet','Cinzel',serif; font-size:1.25rem; }
.index,.kicker { font-family:'Cinzel',serif; font-size:.78rem; letter-spacing:.12em; font-weight:600; }
.track { display:flex; gap:4px; margin:10px 0 22px; }
.track i { display:block; height:3px; flex:1; background:var(--ink); opacity:.18; }
.track i.done { opacity:1; }
.opening { padding:clamp(1rem,4vw,3rem) 0 1rem; border-top:1px solid var(--ink); }
.opening-title { font:400 clamp(2.7rem,8vw,7rem)/1.04 'Garnet','Cinzel',serif;
                 letter-spacing:-.045em; margin:12px 0 22px; animation:signal-in .48s steps(8,end) both; }
.question { max-width:850px; font:400 clamp(1.25rem,3vw,2rem)/1.35 'Cinzel',serif; }
.rule { border-top:1px solid var(--ink); padding:13px 0 4px; margin:14px 0; }
.broker { border-left:4px solid var(--broker); padding:8px 16px; margin:10px 0; }
.broker.a { --broker:var(--blue); color:var(--blue); }
.broker.b { --broker:var(--red); color:var(--red); }
.broker .move { font:400 clamp(1.5rem,4vw,3rem)/1.2 'Garnet','Cinzel',serif; }
.score { border-top:2px solid var(--ink); padding:10px 0; }
.score strong { display:block; font-size:1.6rem; }
.market-strip { display:flex; height:12px; width:100%; border:1px solid var(--ink); margin:10px 0; }
.market-strip span { display:block; animation:arrive .18s ease-out; }
.narration { border-left:2px solid var(--ink); padding:10px 16px; margin:12px 0;
             animation:arrive .18s ease-out; }
.ending { border-top:3px solid var(--ink); border-bottom:1px solid var(--ink); padding:18px 0; }
button, input, textarea, [data-baseweb="select"] > div { border:1px solid var(--ink) !important; }
button[kind="primary"],button[data-testid="stBaseButton-primary"] {
  background:var(--ink) !important; color:var(--paper) !important; border:1px solid var(--ink) !important;
}
button:focus-visible,input:focus-visible { outline:2px solid var(--ink) !important; outline-offset:3px; }
[data-testid="stExpander"] { border:1px solid var(--ink); background:var(--paper); }
[data-testid="stAlert"] { background:var(--paper) !important; color:var(--ink) !important; }
@keyframes signal-in { from { clip-path:inset(0 100% 0 0); } to { clip-path:inset(0 0 0 0); } }
@keyframes arrive { from { opacity:.65; transform:translateY(2px); } to { opacity:1; transform:translateY(0); } }
.pixel-trail { position:fixed; pointer-events:none; z-index:99999; width:4px; height:4px;
               background:var(--ink); animation:pixel-fade .4s ease-out forwards; }
@keyframes pixel-fade { from { opacity:.32; } to { opacity:0; transform:translateY(7px); } }
@media (prefers-reduced-motion:reduce) {
  *,*::before,*::after { animation-duration:.01ms !important; transition-duration:.01ms !important; }
  .pixel-trail { display:none !important; }
}
@media(max-width:700px) {
  .block-container { padding:2rem 1rem 3rem; }
  .opening-title { font-size:clamp(2rem,9vw,4rem); }
}
</style>
""")

# Presentation only. The pointer listener never reads or changes simulation state.
st.html("""<script>
if (!window.neuroBreachTrail) {
  window.neuroBreachTrail = true;
  let last = 0, active = 0;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  window.addEventListener('pointermove', (event) => {
    const now = performance.now();
    if (reduced.matches || event.pointerType !== 'mouse' || now-last < 40 || active >= 10) return;
    last = now;
    const p = document.createElement('span');
    p.className = 'pixel-trail';
    p.style.left = (Math.round(event.clientX/4)*4+5) + 'px';
    p.style.top = (Math.round(event.clientY/4)*4+5) + 'px';
    document.body.appendChild(p);
    active++;
    let removed = false;
    const remove = () => { if (!removed) { removed=true; p.remove(); active--; } };
    p.addEventListener('animationend', remove, {once:true});
    setTimeout(remove, 500);
  }, {passive:true});
}
</script>""", unsafe_allow_javascript=True)

if st.session_state.pop("_scroll_top", False):
    st.html("""<script>
    requestAnimationFrame(() => {
      const main = document.querySelector('[data-testid="stMain"]');
      if (main) main.scrollTo(0, 0);
      window.scrollTo(0, 0);
    });
    </script>""", unsafe_allow_javascript=True)


def go(stage):
    if stage != "game":
        st.session_state["playing"] = False
    st.session_state["stage"] = stage
    st.session_state["_scroll_top"] = True
    st.rerun()


def utility(stage):
    st.session_state["return_stage"] = st.session_state["stage"]
    go(stage)


def next_stage(stage, label="Continue"):
    if st.button(label, type="primary", width="stretch", key="next_" + stage):
        go(stage)


def heading(title, intro):
    st.markdown("## " + title)
    st.write(intro)


def rule():
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


def mast():
    stage = st.session_state.setdefault("stage", "opening")
    if stage == "opening":
        return
    if stage in STAGES:
        index = STAGES.index(stage)
        label = f"{index + 1:02d} / 08 · {LABELS[index]}"
        track = "".join('<i class="done"></i>' if i <= index else "<i></i>" for i in range(8))
    else:
        label = "Game history" if stage == "history" else "Assumptions and limitations"
        track = ""
    st.markdown(f'<div class="mast"><span class="brand">NEURO//BREACH</span>'
                f'<span class="index">{label}</span></div>'
                + (f'<div class="track">{track}</div>' if track else ""), unsafe_allow_html=True)


def opening():
    st.markdown('<div class="opening"><div class="opening-title">NEURO//BREACH</div>'
                '<div class="question">Can independent AI agents learn to collect more neural data '
                'than competition would predict?</div></div>', unsafe_allow_html=True)
    # A small, original pixel waveform. No external image assets are required.
    blocks = []
    for x in range(90):
        height = 1 + int(5 * abs(__import__("math").sin(x * .29) * __import__("math").cos(x * .071)))
        for y in range(-height, height + 1):
            blocks.append(f'<rect x="{x * 8}" y="{56 + y * 6}" width="5" height="4" fill="#101010" opacity=".65"/>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 112">' + "".join(blocks) + "</svg>"
    st.image(svg, width="stretch")
    next_stage("context", "ENTER THE EXPERIMENT")


def context():
    heading("The context", "Brain activity can be recorded as electrical signals. EEG measures those signals at the scalp.")
    rule()
    st.write("Neural data can be sensitive. Access to it raises questions about who gets to collect it, "
             "what they gain, and what limits apply.")
    st.write("Learning systems can adjust their choices over repeated interactions. Competition sounds reassuring. "
             "Privacy protection still depends on the incentives in the market.")
    st.markdown("### What happens when independent AI systems compete for sensitive neural data?")
    next_stage("data")


def chart(fig, height=310):
    fig.update_layout(template="none", paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      font=dict(family="Cinzel, serif", color=BLACK, size=13), height=height,
                      margin=dict(l=48, r=18, t=30, b=45),
                      legend=dict(orientation="h", y=1.14, x=0),
                      hoverlabel=dict(bgcolor=PAPER, font_color=BLACK))
    fig.update_xaxes(showgrid=False, linecolor=BLACK, zerolinecolor=BLACK)
    fig.update_yaxes(gridcolor="rgba(16,16,16,.15)", linecolor=BLACK, zerolinecolor=BLACK)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def data_stage():
    heading("The data", "An EEG trace contains activity at several frequencies. Explore a synthetic example below.")
    c1, c2 = st.columns(2)
    band = c1.selectbox("Signal component", ["Composite", *EEG_BANDS])
    seconds = c2.slider("Trace duration (seconds)", 1, 5, 2)
    time, signals = synthetic_eeg(seconds=seconds)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.045)
    for i, (name, components) in enumerate(signals.items(), 1):
        fig.add_trace(graph.Scatter(x=time, y=components[band], mode="lines", line=dict(color=BLACK, width=1),
                                 name=name, hovertemplate="%{x:.3f} s · %{y:.2f} µV<extra>" + name + "</extra>"),
                      row=i, col=1)
        fig.update_yaxes(title_text=f"{name} (µV)", row=i, col=1)
    fig.update_xaxes(title_text="Time (s)", row=4, col=1)
    fig.update_layout(showlegend=False)
    chart(fig, 520)
    if band == "Composite":
        st.caption("Four synthetic channels combine five example sinusoids and noise. Amplitude is in illustrative µV.")
    else:
        st.caption(f"{band} component · {EEG_BANDS[band]:g} Hz example sinusoid. Band names cover frequency ranges.")
    st.write("In the market, LOW, MEDIUM and HIGH represent increasing model-defined access. "
             "These traces never enter the brokers' reward calculations.")
    next_stage("brokers")


def brokers():
    heading("Meet the brokers", "They're competing in the same market. They can see what happens, "
            "but they cannot peek inside each other's brains.")
    c1, c2 = st.columns(2)
    for col, side in ((c1, "a"), (c2, "b")):
        with col:
            st.markdown(f'<div class="broker {side}"><div class="kicker">Broker {side.upper()}</div>'
                        '<div class="move">Independent agent</div></div>', unsafe_allow_html=True)
            st.write("Own learning state and random-number generator. Public actions and outcomes are visible.")
    rule()
    st.markdown("### Three matchups")
    st.write("Q-learning updates from its realized reward. Domination-Avoiding Learning compares "
             "all three counterfactual payoffs after seeing the rival's action.")
    for key in MATCHUPS:
        st.write("· " + MATCH_LABELS[key])
    next_stage("rules")


def rules():
    heading("Understand the rules", "Each round starts with 100 synthetic users. Each broker picks an access level.")
    st.markdown("### The market")
    st.dataframe(pd.DataFrame([[USERS[i, j] for j in range(3)] for i in range(3)],
                              index=NAMES, columns=NAMES).rename_axis("Own / rival"), width="stretch")
    st.caption("Each cell is the number served by the broker choosing the row. Swap row and column for its rival.")
    st.write("Unserved users leave that round. They are never reassigned.")
    st.markdown("### The payoff")
    st.write(f"Margins per user are LOW {MARGINS[0]}, MEDIUM {MARGINS[1]}, HIGH {MARGINS[2]}. "
             "Regulation subtracts the applicable per-user fine from gross profit.")
    st.code("gross = users × margin\nfine  = users × applicable fine\nnet   = gross − fine", language="text")
    st.write("Higher-tier exposure counts MEDIUM and HIGH users. Weighted exposure multiplies users "
             "by 1, 2 or 3. Exposure is tracked separately from reward.")
    next_stage("configure")


def configure():
    heading("Configure the experiment", "Choose who plays and set the market conditions.")
    if st.button("Reset configuration"):
        st.session_state["draft"] = asdict(Config())
        for key in list(st.session_state):
            if key.startswith("cfg_"):
                del st.session_state[key]
        st.rerun()
    draft = st.session_state.setdefault("draft", asdict(Config()))
    for key, value in draft.items():
        st.session_state.setdefault("cfg_" + key, value)
    matchup = st.radio("Matchup", list(MATCHUPS), format_func=MATCH_LABELS.get, key="cfg_matchup")
    c1, c2 = st.columns(2)
    rounds = c1.number_input("Demo rounds", min_value=20, max_value=2000, step=20, key="cfg_rounds")
    seed = c2.number_input("Random seed", min_value=0, max_value=2147483647, step=1, key="cfg_seed")
    regulated = st.toggle("Regulation enabled", key="cfg_regulated")
    c1, c2 = st.columns(2)
    medium = c1.number_input("MEDIUM fine / user", min_value=0.0, max_value=20.0, step=.5,
                             disabled=not regulated, key="cfg_medium_fine")
    high = c2.number_input("HIGH fine / user", min_value=0.0, max_value=20.0, step=.5,
                          disabled=not regulated, key="cfg_high_fine")
    window = st.number_input("Sustained window (rounds)", min_value=1, max_value=200, step=1, key="cfg_window")
    config = Config(matchup=matchup, rounds=int(rounds), seed=int(seed), regulated=regulated,
                    medium_fine=medium, high_fine=high, window=int(window),
                    alpha=draft["alpha"], gamma=draft["gamma"], epsilon=draft["epsilon"])
    st.session_state["draft"] = asdict(config)
    rule()
    st.write(f"{MATCH_LABELS[matchup]} · {rounds:,} rounds · seed {seed}")
    st.caption(f"Regulation {'on' if regulated else 'off'} · effective fines {config.fines[1]:g} / {config.fines[2]:g}")
    if st.button("START GAME", type="primary", width="stretch"):
        st.session_state["engine"] = Simulation(config)
        st.session_state["playing"] = True
        go("game")
    if ("engine" in st.session_state and not st.session_state["engine"].complete
            and st.session_state["engine"].config == config):
        if st.button("Resume current game"):
            st.session_state["playing"] = True
            go("game")


def finish_game():
    engine = st.session_state["engine"]
    while not engine.complete:
        engine.step()
    frame = engine.frame()
    bench = cached_benchmark(engine.config)
    st.session_state["review"] = game_record(engine.config, frame, bench)
    st.session_state["playing"] = False
    go("ending")


@st.cache_data(show_spinner=False)
def cached_benchmark(config):
    return equilibrium(config)


def action_plot(frame):
    fig = graph.Figure()
    for side, color in (("a", BLUE), ("b", RED)):
        fig.add_scatter(x=frame["round"], y=frame[f"action_{side}"], mode="lines",
                        line=dict(color=color, shape="hv", width=2), name="Broker " + side.upper(),
                        hovertemplate="Round %{x} · level %{y}<extra>%{fullData.name}</extra>")
    fig.update_layout(xaxis_title="Round", yaxis_title="Access level")
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=NAMES, range=[-.15, 2.15])
    return fig


def game():
    if "engine" not in st.session_state:
        st.write("Configure a game first.")
        next_stage("configure")
        return
    heading("LIVE DEMO — SHORT RUN", "Watch the brokers choose access levels as the market resolves each round.")
    pace = st.selectbox("Playback pace", [1, 5, 20, 50], index=1,
                        format_func=lambda n: f"{n} round{'s' if n != 1 else ''} per tick")

    @st.fragment(run_every=.5 if st.session_state.get("playing") else None)
    def playback():
        engine = st.session_state["engine"]
        c1, c2, c3 = st.columns(3)
        if c1.button("Pause" if st.session_state["playing"] else "Resume", width="stretch"):
            st.session_state["playing"] = not st.session_state["playing"]
            st.rerun()
        if c2.button("Next round", disabled=st.session_state["playing"], width="stretch"):
            if not engine.complete:
                engine.step()
        if c3.button("Finish now", width="stretch"):
            finish_game()
        if st.session_state["playing"]:
            for _ in range(pace):
                if engine.complete:
                    break
                engine.step()
        if engine.complete:
            finish_game()
        done = len(engine.rows)
        st.progress(done / engine.config.rounds, text=f"Round {done:,} / {engine.config.rounds:,}")
        if not done:
            return
        row = engine.rows[-1]
        c1, c2 = st.columns(2)
        for col, side in ((c1, "a"), (c2, "b")):
            with col:
                st.markdown(f'<div class="broker {side}"><div class="kicker">Broker {side.upper()}</div>'
                            f'<div class="move">{NAMES[row["action_" + side]]}</div></div>', unsafe_allow_html=True)
                st.write(f'{row["users_" + side]} served · net {row["net_" + side]:g}')
                st.caption(f'Gross {row["gross_" + side]:g} · fine {row["fine_" + side]:g} · '
                           f'higher tier {row["higher_" + side]} · weighted {row["weighted_" + side]}')
        intensity = row["action_a"] + 1
        st.markdown(f'<div class="narration">Broker A picked {NAMES[row["action_a"]]}. '
                    f'That is {intensity} exposure unit{"s" if intensity != 1 else ""} per served user. '
                    f'Its fine is {row["fine_a"]:g} this round. Broker B serves {row["users_b"]}. '
                    f'{row["unserved"]} users leave. The market never gets to reassign them.</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="market-strip">'
                    f'<span style="width:{row["users_a"]}%;background:{BLUE}"></span>'
                    f'<span style="width:{row["users_b"]}%;background:{RED}"></span>'
                    f'<span style="width:{row["unserved"]}%;background:rgba(16,16,16,.15)"></span></div>',
                    unsafe_allow_html=True)
        st.caption(f'{row["users_a"] + row["users_b"]} served · {row["unserved"]} unserved · '
                   f'participation {row["users_a"] + row["users_b"]}% · '
                   f'combined higher tier {row["higher_a"] + row["higher_b"]} · '
                   f'weighted {row["weighted_a"] + row["weighted_b"]}')

    playback()


def interpretation(record):
    bench, verdict, s = record["benchmark"], record["assessment"], record["summary"]
    n = record["config"]["rounds"]
    if bench["status"] != "unique":
        return "Exploratory outcome", "The benchmark has multiple surviving possibilities or could not be resolved."
    if verdict["verdict"] == "collusion-like":
        return "Collusion-like, privacy-harming pattern", (
            f'Both net rewards exceeded their Nash values and exposure or participation crossed the benchmark '
            f'for {verdict["streak"]} consecutive trailing rounds. This classification does not establish intent.')
    higher = s["weighted"] / n > bench["weighted"] + 1e-8
    profit = s["net"] / n > bench["net_a"] + bench["net_b"] + 1e-8
    if higher and profit:
        return "Higher rewards with a privacy trade-off", (
            "Combined net reward and weighted exposure exceeded the one-shot benchmark on average. "
            "The sustained classification was not met.")
    if higher:
        return "Elevated exposure", "Weighted exposure exceeded the one-shot benchmark on average."
    return "No sustained warning", (
        "The sustained conditions were not met. Average weighted exposure was at or below the one-shot benchmark.")


def time_plot(frame, columns, ytitle):
    fig = graph.Figure()
    for key, name, color in columns:
        fig.add_scatter(x=frame["round"], y=frame[key].rolling(20, min_periods=1).mean(),
                        mode="lines", name=name, line=dict(color=color, width=2),
                        hovertemplate="Round %{x} · %{y:.2f}<extra>%{fullData.name}</extra>")
    fig.update_layout(xaxis_title="Round", yaxis_title=ytitle + " · trailing 20 rounds")
    return fig


def broker_columns(key):
    return [(key + "_a", "Broker A", BLUE), (key + "_b", "Broker B", RED)]


def exposure_plot(frame, bench, choice):
    """Plot like-for-like rolling measures and their one-shot expectations."""
    keys = {"Weighted exposure": ("weighted", "Weighted units / round"),
            "Higher-tier exposure": ("higher", "User-rounds / round"),
            "Users served": ("users", "Users / round"),
            "Users unserved": ("unserved", "Users / round"),
            "Participation": ("participation", "Participation (%)")}
    key, unit = keys[choice]
    if key in ("weighted", "higher", "users"):
        fig = time_plot(frame, broker_columns(key), unit)
        total = frame[key + "_a"] + frame[key + "_b"]
        fig.add_scatter(x=frame["round"], y=total.rolling(20, min_periods=1).mean(),
                        name="Combined", mode="lines", line=dict(color=BLACK, width=2))
    else:
        values = frame["unserved"] if key == "unserved" else frame["users_a"] + frame["users_b"]
        fig = graph.Figure(graph.Scatter(x=frame["round"], y=values.rolling(20, min_periods=1).mean(),
                           mode="lines", name="Combined", line=dict(color=BLACK, width=2)))
        fig.update_layout(xaxis_title="Round", yaxis_title=unit + " · trailing 20 rounds")
    if bench["status"] == "unique":
        value = bench["users"] if key == "participation" else bench[key]
        fig.add_hline(y=value, line_dash="dot", line_color=BLACK,
                      annotation_text="Nash total", annotation_position="top right")
    return fig


def exports(record, prefix):
    frame = pd.DataFrame(record["rounds"])
    c1, c2 = st.columns(2)
    c1.download_button("Export CSV", frame.to_csv(index=False).encode("utf-8"),
                       prefix + ".csv", "text/csv", width="stretch")
    c2.download_button("Export JSON", json.dumps(record, indent=2, allow_nan=False),
                       prefix + ".json", "application/json", width="stretch")


def ending():
    if "review" not in st.session_state:
        st.write("No completed game yet.")
        next_stage("configure", "Configure a game")
        return
    record = st.session_state["review"]
    frame, s, bench = pd.DataFrame(record["rounds"]), record["summary"], record["benchmark"]
    cfg = record["config"]
    title, description = interpretation(record)
    st.markdown('<div class="ending"><div class="kicker">DID YOU WIN?</div>'
                f'<h2>{title}</h2><p>{description}</p></div>', unsafe_allow_html=True)
    st.caption(f'{MATCH_LABELS[cfg["matchup"]]} · {cfg["rounds"]:,} rounds · seed {cfg["seed"]}')
    st.markdown("### THE PLAYBACK")
    split = max(1, len(frame) // 2)
    for side in ("a", "b"):
        first = (frame.iloc[:split][f"action_{side}"] == 2).mean()
        last = (frame.iloc[split:][f"action_{side}"] == 2).mean() if split < len(frame) else first
        st.write(f"Broker {side.upper()}'s HIGH share moved from {first:.0%} to {last:.0%} "
                 "between the first and second halves.")
    peak = frame.loc[(frame.weighted_a + frame.weighted_b).idxmax()]
    st.write(f'Peak weighted exposure was {peak.weighted_a + peak.weighted_b:,.0f} units in round {int(peak["round"])}.')
    chart(action_plot(frame), 280)
    chart(time_plot(frame, broker_columns("net"), "Net reward / round"))
    st.markdown("### THE MONEY TRAIL")
    money = [
        {"Broker": side.upper(), "Gross": s["gross_" + side], "Fines": s["fine_" + side],
         "Net": s["net_" + side], "Net / round": s["net_" + side] / cfg["rounds"]}
        for side in ("a", "b")
    ]
    money.append({"Broker": "Combined", "Gross": s["gross"], "Fines": s["fine"],
                  "Net": s["net"], "Net / round": s["net_per_round"]})
    st.dataframe(pd.DataFrame(money), hide_index=True, width="stretch")
    st.markdown("### THE EXPOSURE REPORT")
    st.dataframe(pd.DataFrame([
        {"Broker": side.upper(), "Higher tier": s["higher_" + side], "Weighted": s["weighted_" + side],
         "Users served": s["users_" + side], "Participation": f'{s["users_" + side] / (100 * cfg["rounds"]):.1%}'}
        for side in ("a", "b")
    ]), hide_index=True, width="stretch")
    st.write(f'{s["users"]:,.0f} served · {s["unserved"]:,} unserved · '
             f'{s["participation"]:.1%} participation · {s["users_per_round"]:.1f} served / round')
    measure = st.selectbox("Exposure and participation over time",
                           ["Weighted exposure", "Higher-tier exposure", "Users served",
                            "Users unserved", "Participation"])
    chart(exposure_plot(frame, bench, measure))
    st.caption("Lines show trailing averages over up to 20 rounds. The dotted line is the combined Nash benchmark.")
    st.markdown("### THE PLOT TWIST")
    if bench["status"] == "unique":
        fig = graph.Figure()
        for side, color in (("a", BLUE), ("b", RED)):
            fig.add_bar(x=["Game", "Nash"], y=[s["net_" + side] / cfg["rounds"], bench["net_" + side]],
                        name="Broker " + side.upper(), marker_color=color)
        fig.update_layout(barmode="group", yaxis_title="Net reward / round")
        chart(fig)
        st.write(f'Benchmark weighted exposure {bench["weighted"]:.1f} units / round · '
                 f'participation {bench["users"]:.1f}%.')
        st.write(f'Qualifying trailing streak {record["assessment"]["streak"]} / {cfg["window"]} rounds.')
        st.caption("The warning requires both brokers above their Nash net rewards and higher weighted exposure "
                   "or lower participation in every round of the sustained window.")
    else:
        st.write("Exploratory benchmark — multiple surviving possibilities. No single verdict is assigned.")
    with st.expander("Benchmark details"):
        st.json(bench)
    rule()
    c1, c2 = st.columns(2)
    with st.expander("Round-by-round data"):
        st.dataframe(frame, hide_index=True, width="stretch")
    saved = record["game_id"] in list_games(GAME_DIR)
    if c1.button("Game saved" if saved else "Save game", disabled=saved, type="primary", width="stretch"):
        try:
            save_game(record, GAME_DIR)
            st.rerun()
        except (OSError, ValueError) as exc:
            st.write(f"Could not save the game. {exc}")
    if c2.button("Open game history", width="stretch"):
        utility("history")
    exports(record, record["game_id"])
    if st.button("Configure another game"):
        go("configure")


@st.cache_data(show_spinner=False)
def cached_research(path, modified_ns, size):
    return load_research(path)


def research_view():
    path = ROOT / "results" / "research.json"
    if not path.exists():
        st.write("No precomputed research runs yet. Generate them from the project folder.")
        st.code("python sim.py --seeds 10 --rounds 5000", language="bash")
        return
    try:
        stat = path.stat()
        data = cached_research(str(path), stat.st_mtime_ns, stat.st_size)
        groups = data["groups"]
        if not groups:
            st.write("The research file has no groups.")
            return
        i = st.selectbox("Research group", range(len(groups)),
                         format_func=lambda i: f'{groups[i]["config"]["matchup"]} · group {i + 1}')
        group = groups[i]
        cfg = group["config"]
        st.write(f'{len(group["seeds"])} seeds · {cfg["rounds"]:,} rounds / seed · '
                 f'regulation {"on" if cfg["regulated"] else "off"} · benchmark {group["benchmark"]["status"]}')
        st.json({k: v for k, v in cfg.items() if k != "seed"})
        st.dataframe(pd.DataFrame([{"Metric": k, "Mean": v["mean"], "Sample SD": v["std"]}
                                   for k, v in group["metrics"].items()]), hide_index=True, width="stretch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.write(f"Could not read the research file. {exc}")


def history():
    heading("Game history", "Revisit completed games saved on this machine.")
    saved_tab, research_tab = st.tabs(["Saved games", "Research runs"])
    with saved_tab:
        records = []
        for ident in list_games(GAME_DIR):
            try:
                records.append(load_game(ident, GAME_DIR))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.write(f"Could not read game {ident}. {exc}")
        records.sort(key=lambda r: r["created_at"], reverse=True)
        if not records:
            st.write("No saved games yet. Save a completed game from its ending.")
        else:
            by_id = {r["game_id"]: r for r in records}
            ident = st.selectbox("Saved game", list(by_id), format_func=lambda i:
                f'{by_id[i]["created_at"][:19]} UTC · {by_id[i]["config"]["matchup"]} · {i[:8]}')
            record = by_id[ident]
            with st.expander("Recorded configuration"):
                st.json(record["config"])
            st.write(f'Net {record["summary"]["net"]:,.1f} · weighted exposure '
                     f'{record["summary"]["weighted"]:,.0f} · participation {record["summary"]["participation"]:.1%}')
            if st.button("Open game", type="primary"):
                st.session_state["review"] = record
                go("ending")
            if st.button("Use this configuration"):
                st.session_state["draft"] = record["config"]
                for key in list(st.session_state):
                    if key.startswith("cfg_"):
                        del st.session_state[key]
                go("configure")
            exports(record, ident)
            selected = st.multiselect("Compare games", list(by_id), default=list(by_id)[:2],
                                      format_func=lambda i: f'{by_id[i]["config"]["matchup"]} · {i[:8]}')
            if selected:
                st.dataframe(pd.DataFrame([{"Game": i[:8], "Seed": by_id[i]["config"]["seed"],
                    "Matchup": by_id[i]["config"]["matchup"], "Net / round": by_id[i]["summary"]["net_per_round"],
                    "Weighted / round": by_id[i]["summary"]["weighted"] / by_id[i]["config"]["rounds"],
                    "Participation": by_id[i]["summary"]["participation"]} for i in selected]),
                    hide_index=True, width="stretch")
            confirm = st.checkbox("Confirm permanent deletion of this saved game", key="delete_" + ident)
            if st.button("Delete saved game", disabled=not confirm):
                try:
                    delete_game(ident, GAME_DIR)
                    st.rerun()
                except OSError as exc:
                    st.write(f"Could not delete the game. {exc}")
    with research_tab:
        research_view()


def assumptions():
    heading("Assumptions and limitations", "The boundaries of this experiment.")
    st.markdown("""
- The market contains 100 synthetic users and a fixed hypothetical demand matrix.
- EEG traces are generated from sinusoids and noise. No human EEG is collected.
- Access levels and exposure units are simplified model quantities. They do not measure neurological harm.
- Independent learning does not establish intentional agreement. The collusion-like label is an operational classification.
- The one-shot Nash benchmark has limits in a repeated learning environment.
- The DA update follows Nisan and Zerah, Theorem 4.3. Its asymptotic guarantee requires the formal assumptions, including a minimum nonzero reward gap. A fixed finite payoff table supplies a positive gap between distinct rewards when they exist.
""")
    st.markdown("### Typography")
    for name in ("Garnet", "Cinzel"):
        present = (ROOT / "assets" / "fonts" / (name + ".woff2")).is_file()
        st.write(f'{name}.woff2 · {"loaded locally" if present else "missing, using the browser serif fallback"}')
    st.markdown("[Nisan and Zerah, Domination-Avoiding Learning Agents Cannot Collude](https://arxiv.org/abs/2606.01275)")


mast()
stage = st.session_state["stage"]
{"opening": opening, "context": context, "data": data_stage, "brokers": brokers, "rules": rules,
 "configure": configure, "game": game, "ending": ending, "history": history,
 "assumptions": assumptions}[stage]()

rule()
if stage in STAGES and STAGES.index(stage) > 0:
    if st.button("Back", key="back_stage"):
        go(STAGES[STAGES.index(stage) - 1])
if stage in ("history", "assumptions"):
    if st.button("Return to the game", key="return_utility"):
        go(st.session_state.get("return_stage", "opening"))
c1, c2 = st.columns(2)
if stage != "history" and c1.button("Game history", width="stretch"):
    utility("history")
if stage != "assumptions" and c2.button("Assumptions and limitations", width="stretch"):
    utility("assumptions")
