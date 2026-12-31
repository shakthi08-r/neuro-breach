from pathlib import Path
import shutil

import pandas as pd
from streamlit.testing.v1 import AppTest

from sim import Config, run_research

APP = Path(__file__).with_name("app.py")


def click(app, label):
    next(button for button in app.button if button.label == label).click()
    app.run()
    assert not app.exception


def project_app(tmp_path):
    shutil.copy(APP, tmp_path / "app.py")
    return AppTest.from_file(str(tmp_path / "app.py"), default_timeout=90).run()


def test_stages_play_save_reopen_and_delete(tmp_path):
    app = project_app(tmp_path)
    assert not app.exception
    click(app, "ENTER THE EXPERIMENT")
    for _ in range(4):
        click(app, "Continue")
    assert app.session_state["stage"] == "configure"
    app.number_input(key="cfg_rounds").set_value(20)
    app.number_input(key="cfg_seed").set_value(7)
    app.radio(key="cfg_matchup").set_value("DA vs DA")
    app.run()
    click(app, "Reset configuration")
    assert app.number_input(key="cfg_seed").value == Config().seed
    app.number_input(key="cfg_rounds").set_value(20)
    app.number_input(key="cfg_seed").set_value(7)
    app.run()
    click(app, "START GAME")
    if app.session_state["stage"] == "game":
        click(app, "Pause")
        before = len(app.session_state["engine"].rows)
        click(app, "Next round")
        assert len(app.session_state["engine"].rows) == before + 1
        click(app, "Resume")
        click(app, "Finish now")
    assert app.session_state["stage"] == "ending"
    record = app.session_state["review"]
    assert record["config"]["seed"] == 7
    assert len(record["rounds"]) == 20
    for measure in ("Higher-tier exposure", "Users served", "Users unserved", "Participation"):
        app.selectbox[0].set_value(measure)
        app.run()
        assert not app.exception
    click(app, "Save game")
    click(app, "Open game history")
    click(app, "Open game")
    assert app.session_state["review"]["game_id"] == record["game_id"]
    click(app, "Open game history")
    assert next(b for b in app.button if b.label == "Delete saved game").disabled
    next(c for c in app.checkbox if c.label.startswith("Confirm permanent")).check()
    app.run()
    click(app, "Delete saved game")
    assert not list((tmp_path / "results" / "games").glob("*.json"))


def test_saved_research_view(tmp_path):
    run_research([0, 1], 5, output=tmp_path / "results")
    app = project_app(tmp_path)
    click(app, "Game history")
    assert len(app.dataframe) >= 1
    assert app.session_state["stage"] == "history"


def test_incremental_game_matches_batch():
    from sim import Simulation, simulate
    cfg = Config(rounds=30, seed=7)
    runner = Simulation(cfg)
    while not runner.complete:
        runner.step()
    pd.testing.assert_frame_equal(runner.frame(), simulate(cfg))
