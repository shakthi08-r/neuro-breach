from itertools import product
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sim import (Config, DAAgent, QAgent, USERS, assess, counterfactual,
                 eliminate_dominated, equilibrium, market, payoff_matrix,
                 run_research, load_research, scale_reward, simulate, summarize, solve_equilibria,
                 Simulation, synthetic_eeg, EEG_BANDS, game_record, save_game, load_game,
                 list_games, delete_game)


@pytest.mark.parametrize("a,b", list(product(range(3), repeat=2)))
def test_market(a, b):
    row = market(a, b, Config())
    assert row["users_a"] == USERS[a, b]
    assert row["users_b"] == USERS[b, a]
    assert row["unserved"] >= 0
    assert row["users_a"] + row["users_b"] + row["unserved"] == 100


def test_rewards_and_exposure():
    row = market(2, 1, Config(medium_fine=1.5, high_fine=3))
    assert row["gross_a"] == 15 * 6
    assert row["fine_a"] == 15 * 3
    assert row["net_a"] == 45
    assert row["weighted_a"] == 45
    assert row["higher_b"] == 55
    assert row["weighted_b"] == 110
    assert market(2, 1, Config(regulated=False))["fine_a"] == 0


def test_scaling():
    m = payoff_matrix(Config(high_fine=10))
    s = scale_reward(m, m.min(), m.max())
    assert s.min() == 0 and s.max() == 1
    assert float(scale_reward(4, 4, 4)) == 0
    assert np.all((s >= 0) & (s <= 1))


def test_da_full_vector_and_update():
    agent = DAAgent(np.random.default_rng(1))
    m = payoff_matrix(Config())
    r = scale_reward(counterfactual(m, 2), m.min(), m.max())
    assert r.shape == (3,)
    agent.update(r)
    expected = np.exp(0.5 * r)
    assert np.allclose(agent.probabilities(), expected / expected.sum())
    agent.update(r)
    expected = np.exp(0.5 * r + 0.5 / np.sqrt(2) * r)
    assert np.allclose(agent.probabilities(), expected / expected.sum())
    with pytest.raises(ValueError):
        agent.update([0.5])


def test_q_update():
    c = Config(alpha=0.5, gamma=0.8)
    agent = QAgent(np.random.default_rng(2), c)
    agent.q[2, 1] = 0.4
    agent.update(1, 2, 0.5, 2)
    assert agent.q[1, 2] == pytest.approx(0.41)
    assert agent.q[1, 1] == 0


@pytest.mark.parametrize("matchup", ["Q vs Q", "Q vs DA", "DA vs DA"])
def test_reproducibility_and_actions(matchup):
    c = Config(matchup=matchup, rounds=100)
    a, b = simulate(c), simulate(c)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.action_a).issubset({0, 1, 2})
    assert set(a.action_b).issubset({0, 1, 2})
    assert not a.equals(simulate(replace(c, seed=43)))


def test_summary():
    f = pd.DataFrame([market(0, 1, Config()), market(2, 2, Config())])
    s = summarize(f)
    assert s["users"] + s["unserved"] == 200
    assert s["higher"] == 65
    assert s["weighted"] == 75 + 30 + 150
    assert s["net"] == s["gross"] - s["fine"]
    assert s["participation"] == s["users"] / 200


def test_dominance_and_benchmark():
    m = np.array([[3., 3., 3.], [2., 2., 2.], [1., 1., 1.]])
    a, b, history = eliminate_dominated(m)
    assert a == b == [0]
    assert history
    bench = equilibrium(Config())
    assert bench["status"] == "unique"
    assert sum(bench["strategy_a"]) == pytest.approx(1)


def test_nonunique_and_assessment():
    c = Config(medium_fine=4, high_fine=6)
    assert equilibrium(c)["status"] == "unique"
    assert solve_equilibria(np.zeros((3, 3)))["status"] == "exploratory"
    assert assess(simulate(Config(rounds=3)), {"status": "exploratory"}, 2)["verdict"] == "exploratory"


def test_mixed_equilibrium():
    rps = np.array([[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]])
    result = solve_equilibria(rps)
    assert result["status"] == "unique"
    assert np.allclose(result["strategy_a"], [1/3] * 3)
    assert np.allclose(result["strategy_b"], [1/3] * 3)


def test_sustained_assessment():
    frame = pd.DataFrame([{"net_a": 4, "net_b": 5, "weighted_a": 10, "weighted_b": 10,
                           "users_a": 20, "users_b": 20}] * 3)
    bench = {"status": "unique", "net_a": 3, "net_b": 3, "weighted": 15, "users": 40}
    assert assess(frame, bench, 3)["verdict"] == "collusion-like"
    assert assess(frame, bench, 4)["verdict"] == "not established"


def test_research(tmp_path):
    path = run_research([0, 1], 5, output=tmp_path)
    data = load_research(path)
    assert len(data["groups"]) == 3 and len(data["runs"]) == 6
    assert data["groups"][0]["metrics"]["net"]["std"] is not None
    nets = [r["metrics"]["net"] for r in data["runs"] if r["config"]["matchup"] == "Q vs Q"]
    assert data["groups"][0]["metrics"]["net"]["mean"] == pytest.approx(np.mean(nets))
    assert data["groups"][0]["metrics"]["net"]["std"] == pytest.approx(np.std(nets, ddof=1))


def test_progress_is_observational():
    config = Config(rounds=37, seed=17)
    updates = []
    observed = simulate(config, progress_callback=lambda done, total: updates.append((done, total)))
    pd.testing.assert_frame_equal(observed, simulate(config))
    assert updates[-1] == (37, 37)
    assert all(0 < done <= total for done, total in updates)


def test_independent_random_streams():
    x, y = Simulation(Config(matchup="Q vs Q")), Simulation(Config(matchup="Q vs Q"))
    x.agents[0].rng.random(100)
    assert np.array_equal(x.agents[1].rng.random(20), y.agents[1].rng.random(20))


def test_synthetic_eeg_components():
    t, channels = synthetic_eeg(seconds=2)
    t2, channels2 = synthetic_eeg(seconds=2)
    assert np.array_equal(t, t2)
    assert len(channels) == 4 and len(t) == 512
    for channel, components in channels.items():
        assert np.array_equal(components["Composite"], channels2[channel]["Composite"])
        for band, frequency in EEG_BANDS.items():
            signal = components[band]
            peak = np.argmax(abs(np.fft.rfft(signal)))
            assert np.fft.rfftfreq(len(t), 1 / 256)[peak] == pytest.approx(frequency)
    with pytest.raises(ValueError):
        synthetic_eeg(sample_rate=80)


def test_game_persistence(tmp_path):
    cfg = Config(rounds=25, seed=11)
    frame = simulate(cfg)
    record = game_record(cfg, frame)
    path = save_game(record, tmp_path)
    assert list_games(tmp_path) == [record["game_id"]]
    restored = load_game(record["game_id"], tmp_path)
    assert restored == record
    pd.testing.assert_frame_equal(pd.DataFrame(restored["rounds"]), frame)
    pd.testing.assert_frame_equal(simulate(Config(**restored["config"])), frame)
    with pytest.raises(FileExistsError):
        save_game(record, tmp_path)
    with pytest.raises(ValueError):
        load_game("../escape", tmp_path)
    with pytest.raises(ValueError):
        game_record(cfg, frame.iloc[:2])
    delete_game(record["game_id"], tmp_path)
    assert not path.exists() and not list_games(tmp_path)
