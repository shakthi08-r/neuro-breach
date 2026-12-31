# NEURO//BREACH

An interactive scientific game about independent learning agents competing for access to synthetic neural data. The central question is whether their learned choices can produce more exposure than a one-shot competitive benchmark predicts.

## Launch

Use Python 3.11. From the project folder in PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

With an activated environment, `streamlit run app.py` also works. The optional `requirements-lock.txt` records the tested Windows environment.

## Typography

The interface loads local WOFF2 files from these exact paths

- `assets/fonts/Garnet.woff2` for the display title and headings
- `assets/fonts/Cinzel.woff2` for body text, controls and charts

Supply files you have permission to use. Neither font file is included in this project. The app uses the browser's serif fallback until the files are present and reports their status in **Assumptions and limitations**. Restart or rerun the app after adding them. No font files are fetched from a remote service.

## Play

Enter through the opening, then explore the context, synthetic EEG traces, brokers and market rules. Configure one of the three matchups, rounds, seed, regulation and fines. Start the game to watch actual Python rounds unfold. Pause, advance one round, change playback pace or finish immediately. The ending reviews actions, rewards, exposure, participation and the benchmark.

The EEG demonstration combines illustrative sinusoids at 2, 6, 10, 20 and 40 Hz with noise across four channels. Its independent generator never supplies data to the market. The component selector isolates example frequencies within the named bands.

Save a completed game to create a unique JSON record under `results/games/`. Game history can reopen records, restore configurations, compare games, export CSV or JSON, and delete a record after confirmation. Records include the seed, configuration, UTC timestamp, round data, metrics, benchmark and interpretation. Saving the same record twice cannot overwrite it. Keep the local results directory to retain history across sessions.

## Research runs

Long experiments run separately from gameplay

```powershell
python sim.py --seeds 10 --start-seed 0 --rounds 5000
python sim.py --seeds 10 --rounds 5000 --unregulated --output results/unregulated
```

The default output is `results/research.json`. Open **Game history → Research runs** to inspect it. The interface never starts research jobs automatically. The second example writes to a separate directory. To view that file, copy it to the default path after preserving any existing file. The Python `run_research` function also accepts multiple configurations and runs all three matchups for each. Sample standard deviation is reported across seeds and is undefined for a single seed.

## Scientific assumptions and limitations

- Each round has 100 synthetic users. The fixed demand matrix in `sim.py` determines each broker's users from its own and the rival's actions. Unserved users leave the round.
- Margins are 2, 4 and 6. Gross profit is users times margin. Fines are users times the applicable per-user fine. Net reward is gross minus fines. Disabled regulation sets all fines to zero.
- Higher-tier exposure counts Medium and High user-rounds. Weighted exposure uses intensities 1, 2 and 3. Participation is users served divided by 100 per round. These quantities do not measure clinical harm or actual privacy violations.
- EEG signals are synthetic. No human recordings or personal information are collected. The market uses simplified access levels and does not analyse EEG.
- Independent learning does not establish intent or agreement. A collusion-like classification is an operational flag requiring both brokers to exceed their Nash net rewards and either higher weighted exposure or lower participation for every round in the trailing window.
- One-shot Nash is an imperfect comparison for repeated learning. The solver iterates strict pure dominance and enumerates support pairs with linear programming, including mixed and degenerate cases. Floating-point tolerances limit precision. Non-unique or unresolved benchmarks remain exploratory.
- The DA theorem is asymptotic and depends on its formal assumptions. The fixed finite payoff table has a positive minimum gap between distinct scaled rewards when such rewards exist. Finite demonstrations cannot establish the theorem or real-world behaviour.

## Learning and methodology

Q-learning uses the previous public action pair in own/rival order, encoded as `3 * own + rival`, with state 9 as the initial sentinel. Epsilon-greedy selection breaks ties randomly. The update is

```text
Q(s,a) += alpha * (scaled_reward + gamma * max Q(s',·) - Q(s,a))
```

The state is generally insufficient to predict an adapting rival because its private learning history is hidden. The learning process can be nonstationary.

Domination-Avoiding Learning follows Algorithm 1 and Theorem 4.3 of [Nisan and Zerah](https://arxiv.org/abs/2606.01275). Starting with equal weights, the agent samples proportionally to weights and updates every action using its counterfactual payoff against the observed rival action

```text
eta_t = lambda * t^(-beta)
w_(t+1)(a) = w_t(a) * exp(eta_t * scaled_reward_t(a))
```

Here lambda is 0.5, beta is 0.5 and t starts at 1. The implementation uses log weights for stability. The theorem requires positive lambda, beta between 0 and 1, rewards in [0, 1] and a minimum reward gap. Q-learning receives realized reward only. Neither agent observes the other's private state or random generator.

Both algorithms use min-max scaling over the nine valid net payoffs for the current configuration. Equal bounds map to zero. Independent random streams derive from the game seed. The incremental and batch runners share the same simulation steps.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover market accounting, rewards, scaling, both learning rules, independent random streams, reproducibility, EEG frequencies, equilibrium solving, exposure, research aggregation, game persistence and the Streamlit navigation flow.
