"""Synthetic two-broker market. No real neural or personal data is used."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
import json
import math
import uuid

import numpy as np
import pandas as pd
from scipy.optimize import linprog

USERS = {
    (0, 0): 45, (0, 1): 75, (0, 2): 80,
    (1, 0): 15, (1, 1): 35, (1, 2): 55,
    (2, 0): 8, (2, 1): 15, (2, 2): 25,
}
MARGINS = (2, 4, 6)
INTENSITY = (1, 2, 3)
MATCHUPS = {"Q vs Q": ("Q", "Q"), "Q vs DA": ("Q", "DA"), "DA vs DA": ("DA", "DA")}
TOL = 1e-8


@dataclass(frozen=True)
class Config:
    matchup: str = "Q vs DA"
    rounds: int = 200
    seed: int = 42
    regulated: bool = True
    medium_fine: float = 1.0
    high_fine: float = 2.0
    window: int = 20
    alpha: float = 0.15
    gamma: float = 0.9
    epsilon: float = 0.1

    def __post_init__(self):
        if self.matchup not in MATCHUPS or self.rounds < 1 or self.window < 1 or self.seed < 0:
            raise ValueError("Invalid matchup, rounds, window or seed")
        if not all(math.isfinite(x) and x >= 0 for x in (self.medium_fine, self.high_fine)):
            raise ValueError("Fines must be finite and nonnegative")
        if not (0 < self.alpha <= 1 and 0 <= self.gamma < 1 and 0 <= self.epsilon <= 1):
            raise ValueError("Invalid Q-learning parameters")

    @property
    def fines(self):
        return (0.0, self.medium_fine, self.high_fine) if self.regulated else (0.0, 0.0, 0.0)


def market(a, b, config):
    if a not in range(3) or b not in range(3):
        raise ValueError("Actions must be 0, 1 or 2")
    na, nb = USERS[a, b], USERS[b, a]
    if na + nb > 100:
        raise ValueError("Market exceeds population")
    out = {"unserved": 100 - na - nb}
    for label, action, n in (("a", a, na), ("b", b, nb)):
        gross, fine = n * MARGINS[action], n * config.fines[action]
        out.update({f"action_{label}": action, f"users_{label}": n,
                    f"gross_{label}": gross, f"fine_{label}": fine,
                    f"net_{label}": gross - fine,
                    f"higher_{label}": n if action >= 1 else 0,
                    f"weighted_{label}": n * INTENSITY[action]})
    return out


def payoff_matrix(config):
    """A's payoff at [own action, rival action]; B uses the transpose game."""
    return np.array([[market(a, b, config)["net_a"] for b in range(3)] for a in range(3)])


def scale_reward(reward, minimum, maximum):
    if maximum < minimum:
        raise ValueError("Invalid payoff range")
    if maximum == minimum:
        return np.zeros_like(reward, dtype=float)
    return np.clip((np.asarray(reward) - minimum) / (maximum - minimum), 0, 1)


def counterfactual(matrix, rival_action):
    return matrix[:, rival_action].copy()


class QAgent:
    """State is last public action pair in own/rival order, or initial sentinel 9."""
    def __init__(self, rng, config):
        self.rng, self.config = rng, config
        self.q = np.zeros((10, 3))

    @staticmethod
    def state(own, rival):
        return 3 * own + rival

    def choose(self, state):
        if self.rng.random() < self.config.epsilon:
            return int(self.rng.integers(3))
        row = self.q[state]
        return int(self.rng.choice(np.flatnonzero(row == row.max())))

    def update(self, state, action, reward, next_state):
        target = reward + self.config.gamma * self.q[next_state].max()
        self.q[state, action] += self.config.alpha * (target - self.q[state, action])


class DAAgent:
    """Nisan & Zerah Algorithm 1 / Theorem 4.3, in log space for stability.

    w[t+1,a] = w[t,a] exp(eta[t] r[t,a]), eta[t] = lambda t**(-beta).
    Full information, t starts at 1. The theorem assumes a minimum reward gap.
    """
    def __init__(self, rng, lam=0.5, beta=0.5):
        if not (0 < lam < 1 and 0 < beta < 1):
            raise ValueError("Require 0 < lambda < 1 and 0 < beta < 1")
        self.rng, self.lam, self.beta = rng, lam, beta
        self.log_weights = np.zeros(3)
        self.t = 1

    def probabilities(self):
        weights = np.exp(self.log_weights - self.log_weights.max())
        return weights / weights.sum()

    def choose(self, state):
        return int(self.rng.choice(3, p=self.probabilities()))

    def update(self, rewards):
        rewards = np.asarray(rewards, dtype=float)
        if rewards.shape != (3,) or not np.all(np.isfinite(rewards)) or np.any((rewards < 0) | (rewards > 1)):
            raise ValueError("DA requires three scaled payoffs in [0, 1]")
        self.log_weights += self.lam * self.t ** (-self.beta) * rewards
        self.log_weights -= self.log_weights.max()
        self.t += 1


def eliminate_dominated(matrix):
    """Iterated strict PURE dominance, simultaneous removal for both players."""
    a, b = list(range(3)), list(range(3))
    history = []
    while True:
        da = [i for i in a if any(all(matrix[j, k] > matrix[i, k] + TOL for k in b)
                                  for j in a if j != i)]
        db = [i for i in b if any(all(matrix[j, k] > matrix[i, k] + TOL for k in a)
                                  for j in b if j != i)]
        if not da and not db:
            break
        history.append({"a": da, "b": db})
        a = [i for i in a if i not in da]
        b = [i for i in b if i not in db]
    return a, b, history


def _subsets():
    return [s for n in range(1, 4) for s in combinations(range(3), n)]


def _polytope_vertices(payoffs, own, rival):
    """Vertices sufficient for coordinate extrema of a best-response polytope.

    x is an opponent distribution supported within rival. All own actions
    tie and are best responses. LP extrema detect continua as well as points.
    """
    base = payoffs[own[0]]
    eq = [np.ones(3)] + [payoffs[i] - base for i in own[1:]]
    rhs = [1.0] + [0.0] * (len(own) - 1)
    ub = np.array([payoffs[i] - base for i in range(3)])
    bounds = [(0, 1) if i in rival else (0, 0) for i in range(3)]
    vertices = []
    for i in range(3):
        for sign in (1, -1):
            objective = np.zeros(3)
            objective[i] = sign
            result = linprog(objective, A_ub=ub, b_ub=np.zeros(3),
                             A_eq=eq, b_eq=rhs, bounds=bounds, method="highs")
            if result.status == 2:
                return []
            if not result.success:
                raise RuntimeError("Equilibrium LP failed: " + result.message)
            vertices.append(result.x)
    return vertices


def solve_equilibria(matrix):
    """Enumerate support pairs and LP coordinate extrema in the full game.

    Supports may contain zero-probability actions. This covers degenerate
    equilibria and tests uniqueness over the union of feasible polytopes.
    """
    a, b, history = eliminate_dominated(matrix)
    points = []
    for sa, sb in product(_subsets(), repeat=2):
        if not set(sa).issubset(a) or not set(sb).issubset(b):
            continue
        ys = _polytope_vertices(matrix, sa, sb)
        xs = _polytope_vertices(matrix, sb, sa)
        if ys and xs:
            points.extend((x, y) for x in xs for y in ys)
    if not points:
        return {"status": "exploratory", "survivors": [a, b], "elimination": history,
                "reason": "No equilibrium reliably found"}
    vectors = np.array([np.concatenate((x, y)) for x, y in points])
    unique = bool(np.max(vectors.max(axis=0) - vectors.min(axis=0)) <= TOL)
    result = {"status": "unique" if unique else "exploratory", "survivors": [a, b],
              "elimination": history}
    if not unique:
        result["reason"] = "Multiple equilibria or a continuum of equilibria"
        return result
    x, y = points[0]
    x, y = np.clip(x, 0, 1), np.clip(y, 0, 1)
    x, y = x / x.sum(), y / y.sum()
    result.update({"strategy_a": x.tolist(), "strategy_b": y.tolist(),
                   "net_a": float(x @ matrix @ y), "net_b": float(y @ matrix @ x)})
    return result


def equilibrium(config):
    result = solve_equilibria(payoff_matrix(config))
    if result["status"] != "unique":
        return result
    x, y = np.array(result["strategy_a"]), np.array(result["strategy_b"])
    for key in ("higher", "weighted", "users", "unserved"):
        result[key] = float(sum(x[i] * y[j] *
            (market(i, j, config)[key] if key == "unserved" else
             market(i, j, config)[key + "_a"] + market(i, j, config)[key + "_b"])
            for i, j in product(range(3), repeat=2)))
    return result


def summarize(frame):
    n = len(frame)
    if not n:
        raise ValueError("Empty simulation")
    result = {"rounds": n, "unserved": int(frame.unserved.sum())}
    for key in ("users", "gross", "fine", "net", "higher", "weighted"):
        for side in ("a", "b"):
            result[f"{key}_{side}"] = float(frame[f"{key}_{side}"].sum())
        result[key] = result[f"{key}_a"] + result[f"{key}_b"]
    result["participation"] = result["users"] / (100 * n)
    result["users_per_round"] = result["users"] / n
    result["net_per_round"] = result["net"] / n
    for side in ("a", "b"):
        result[f"participation_{side}"] = result[f"users_{side}"] / (100 * n)
        result[f"users_per_round_{side}"] = result[f"users_{side}"] / n
        result[f"net_per_round_{side}"] = result[f"net_{side}"] / n
    return result


def assess(frame, benchmark, window):
    """Require every round in a trailing sustained streak to meet all criteria."""
    if benchmark["status"] != "unique":
        return {"verdict": "exploratory", "streak": 0}
    both = (frame.net_a > benchmark["net_a"] + TOL) & (frame.net_b > benchmark["net_b"] + TOL)
    exposure = (frame.weighted_a + frame.weighted_b > benchmark["weighted"] + TOL) | (
        frame.users_a + frame.users_b < benchmark["users"] - TOL)
    streak = 0
    for good in reversed((both & exposure).tolist()):
        if not good:
            break
        streak += 1
    return {"verdict": "collusion-like" if streak >= window else "not established",
            "streak": streak, "both_profit_fraction": float(both.mean()),
            "exposure_or_participation_fraction": float(exposure.mean())}


class Simulation:
    """Incremental runner shared by playback and batch experiments."""
    def __init__(self, config):
        self.config = config
        self.matrix = payoff_matrix(config)
        self.lo, self.hi = float(self.matrix.min()), float(self.matrix.max())
        seeds = np.random.SeedSequence(config.seed).spawn(2)
        self.agents = [QAgent(np.random.default_rng(s), config) if kind == "Q"
                       else DAAgent(np.random.default_rng(s))
                       for kind, s in zip(MATCHUPS[config.matchup], seeds)]
        self.states = [9, 9]
        self.rows = []

    @property
    def complete(self):
        return len(self.rows) >= self.config.rounds

    def step(self):
        if self.complete:
            raise StopIteration("All rounds are complete")
        a, b = [agent.choose(state) for agent, state in zip(self.agents, self.states)]
        row = market(a, b, self.config)
        next_states = [QAgent.state(a, b), QAgent.state(b, a)]
        for k, (agent, own, rival, side) in enumerate(zip(self.agents, (a, b), (b, a), ("a", "b"))):
            if isinstance(agent, QAgent):
                agent.update(self.states[k], own, float(scale_reward(row[f"net_{side}"], self.lo, self.hi)), next_states[k])
            else:
                agent.update(scale_reward(counterfactual(self.matrix, rival), self.lo, self.hi))
        self.states = next_states
        self.rows.append({"round": len(self.rows) + 1, **row})
        return self.rows[-1]

    def frame(self):
        return pd.DataFrame(self.rows)


def simulate(config, progress_callback=None):
    runner = Simulation(config)
    while not runner.complete:
        runner.step()
        done = len(runner.rows)
        if progress_callback is not None and (done % max(1, config.rounds // 100) == 0 or runner.complete):
            progress_callback(done, config.rounds)
    return runner.frame()


EEG_BANDS = {"Delta": 2.0, "Theta": 6.0, "Alpha": 10.0, "Beta": 20.0, "Gamma": 40.0}


def synthetic_eeg(seconds=2, sample_rate=256, seed=2026):
    """Illustrative sinusoids plus noise in microvolts, never human recordings.

    Components have fixed example frequencies and arbitrary amplitudes. Channel
    phases and amplitudes differ. This signal is independent of market payoffs.
    """
    if not (1 <= seconds <= 10 and sample_rate > 2 * max(EEG_BANDS.values())):
        raise ValueError("Use 1–10 seconds and a sample rate above the Nyquist limit")
    rng = np.random.default_rng(seed)
    time = np.arange(int(seconds * sample_rate)) / sample_rate
    signals = {}
    for channel in range(1, 5):
        components = {}
        for index, (band, frequency) in enumerate(EEG_BANDS.items()):
            amplitude = (9, 6, 12, 4, 2)[index] * (0.75 + channel * 0.1)
            components[band] = amplitude * np.sin(2 * np.pi * frequency * time + rng.uniform(0, 2 * np.pi))
        components["Composite"] = sum(components.values()) + rng.normal(0, 1.5, len(time))
        signals[f"Channel {channel}"] = components
    return time, signals


GAME_DIR = Path(__file__).resolve().parent / "results" / "games"


def game_record(config, frame, benchmark=None):
    """Build a portable snapshot of a completed game."""
    if len(frame) != config.rounds:
        raise ValueError("Only completed games can be saved")
    bench = benchmark if benchmark is not None else equilibrium(config)
    return {"format_version": 1, "game_id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config), "summary": summarize(frame),
            "benchmark": bench, "assessment": assess(frame, bench, config.window),
            "rounds": frame.to_dict(orient="records")}


def _game_path(game_id, directory):
    # Canonical UUID validation prevents paths supplied as IDs escaping the store.
    ident = str(uuid.UUID(str(game_id)))
    if ident != str(game_id):
        raise ValueError("Invalid game identifier")
    return Path(directory) / (ident + ".json")


def save_game(record, directory=GAME_DIR):
    path = _game_path(record["game_id"], directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting another game.
    payload = json.dumps(record, allow_nan=False)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return path


def load_game(game_id, directory=GAME_DIR):
    record = json.loads(_game_path(game_id, directory).read_text(encoding="utf-8"))
    if record.get("format_version") != 1 or record.get("game_id") != str(game_id):
        raise ValueError("Unsupported or mismatched game record")
    Config(**record["config"])
    if len(record["rounds"]) != record["config"]["rounds"]:
        raise ValueError("Incomplete game record")
    return record


def list_games(directory=GAME_DIR):
    path = Path(directory)
    return sorted(p.stem for p in path.glob("*.json")) if path.exists() else []


def delete_game(game_id, directory=GAME_DIR):
    _game_path(game_id, directory).unlink()


def run_research(seeds, rounds, configurations=None, output="results"):
    """Run explicitly on demand. Store per-seed summaries and aggregate sample SD."""
    configs = configurations or [Config()]
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct seeds")
    records, groups = [], []
    for base in configs:
        for matchup in MATCHUPS:
            settings = {**asdict(base), "matchup": matchup, "rounds": rounds}
            bench = equilibrium(Config(**settings))
            group = []
            for seed in seeds:
                config = Config(**{**settings, "seed": seed})
                frame = simulate(config)
                summary = summarize(frame)
                group.append(summary)
                records.append({"config": asdict(config), "metrics": summary,
                                "assessment": assess(frame, bench, config.window)})
            keys = group[0].keys()
            aggregates = {key: {"mean": float(np.mean([g[key] for g in group])),
                                "std": float(np.std([g[key] for g in group], ddof=1)) if len(group) > 1 else None}
                          for key in keys}
            groups.append({"config": settings, "seeds": seeds, "benchmark": bench, "metrics": aggregates})
    data = {"format_version": 1, "groups": groups, "runs": records}
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    destination = path / "research.json"
    destination.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    return destination


def load_research(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format_version") != 1 or not isinstance(data.get("groups"), list):
        raise ValueError("Unsupported research file")
    return data


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate multi-seed research results")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=5000)
    parser.add_argument("--unregulated", action="store_true")
    parser.add_argument("--medium-fine", type=float, default=1)
    parser.add_argument("--high-fine", type=float, default=2)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    base = Config(regulated=not args.unregulated, medium_fine=args.medium_fine, high_fine=args.high_fine)
    print(run_research(range(args.start_seed, args.start_seed + args.seeds), args.rounds, [base], args.output))
