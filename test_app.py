from dataclasses import asdict
from pathlib import Path
import shutil

import pandas as pd
from streamlit.testing.v1 import AppTest

from sim import Config, run_research

APP = Path(__file__).with_name("app.py")


def click_button(app, label):
    next(button for button in app.button if button.label == label).click()
    app.run()
    assert not app.exception


def test_stages_run_and_revisit():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not app.exception
    click_button(app, "ENTER THE EXPERIMENT")
    app.number_input(key="cfg_rounds").set_value(20)
    app.number_input(key="cfg_seed").set_value(7)
    app.radio(key="cfg_matchup").set_value("DA vs DA")
    app.run()
    assert not app.exception
    click_button(app, "Continue to launch")
    click_button(app, "RUN EXPERIMENT")
    assert app.session_state["stage"] == "RESULTS"
    first = app.session_state["demo"]["frame"].copy()
    assert app.session_state["demo"]["config"].seed == 7
    click_button(app, "Rerun same seed")
    pd.testing.assert_frame_equal(first, app.session_state["demo"]["frame"])
    click_button(app, "Edit configuration")
    assert app.number_input(key="cfg_seed").value == 7
    click_button(app, "Reset configuration")
    assert app.number_input(key="cfg_seed").value == Config().seed
    click_button(app, "03  EXPERIMENT")
    click_button(app, "View previous results")
    assert app.session_state["demo"]["config"].seed == 7


def test_saved_research_view(tmp_path):
    # Use a temporary project and genuine short runs to exercise the saved view.
    shutil.copy(APP, tmp_path / "app.py")
    run_research([0, 1], 5, output=tmp_path / "results")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=90).run()
    click_button(app, "Explore saved research")
    assert app.session_state["results_view"] == "research"
    assert len(app.dataframe) >= 1
    click_button(app, "LIVE DEMO")
    assert app.session_state["results_view"] == "live"
