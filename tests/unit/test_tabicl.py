"""TabICL runner adapter, ``tabicl_minutes`` and ``tabicl_direct``.

The real runner needs torch and the pre-trained checkpoint, so every test
runs ``tests/fixtures/tabicl_stub.py``: it answers from the context alone
(label frequencies / moments), which is enough to check the plumbing.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.models.components.minutes  # noqa: F401 — registers components
import fplt.models.direct  # noqa: F401 — registers tabicl_direct
import fplt.models.direct.tabicl as direct_tabicl
import fplt.models.external.tabicl as runner
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.component_params import TabICLMinutesParams, TabICLParams
from fplt.models.components.minutes.isotonic import played_and_long
from fplt.models.components.minutes.tabicl import TabICLMinutes
from fplt.models.direct.tabicl import TabICLDirectPredictor
from fplt.models.spec import ModelSpec, TrainWindow, load_model_specs
from fplt.schemas.predictions import PredictionSchema
from fplt.types import GWKey
from tests.builders import build_league
from tests.unit.test_lgbm_minutes import _HISTORY, _STATUS, _keys
from tests.unit.test_minutes_v2 import _SEASON, _spec, _store

_STUB = Path(__file__).parents[1] / "fixtures" / "tabicl_stub.py"
_FEATURES = ["context@1", "rolling_form@2", "opponent_strength@1"]
_X = np.arange(12, dtype=np.float64).reshape(6, 2)


def _command(mode: str | None = None) -> list[str]:
    return [sys.executable, str(_STUB), *([mode] if mode else [])]


def _params(mode: str | None = None, **extra: object) -> TabICLParams:
    return TabICLParams.model_validate(
        {"checkpoint": "stub.ckpt", "command": _command(mode), **extra}
    )


# --- adapter ------------------------------------------------------------------


def test_context_rows_keeps_everything_under_the_limit() -> None:
    kickoff = np.array([3, 1, 2])
    assert context_list(kickoff, 5) == [0, 1, 2]


def test_context_rows_keeps_the_latest_rows_in_input_order() -> None:
    kickoff = np.array([5, 1, 4, 2, 4])
    # The newest three: 5, then the two 4s (a tie both kept), in input order.
    assert context_list(kickoff, 3) == [0, 2, 4]


def context_list(kickoff: np.ndarray, max_rows: int) -> list[int]:
    return runner.context_rows(kickoff, max_rows).tolist()


@settings(max_examples=50)
@given(
    kickoff=st.lists(st.integers(0, 20), min_size=1, max_size=40),
    max_rows=st.integers(1, 50),
)
def test_context_rows_are_the_most_recent(kickoff: list[int], max_rows: int) -> None:
    times = np.asarray(kickoff)
    keep = runner.context_rows(times, max_rows)
    assert keep.size == min(len(kickoff), max_rows)
    assert np.all(np.diff(keep) > 0)
    dropped = np.setdiff1d(np.arange(times.size), keep)
    if dropped.size:
        assert times[dropped].max() <= times[keep].min()


def test_runner_seed_is_fixed_per_model_and_deadline() -> None:
    spec = load_model_specs()["tabicl_direct_v1"]
    first = runner.runner_seed(spec, GWKey("2025-26", 3))
    assert first == runner.runner_seed(spec, GWKey("2025-26", 3))
    assert first != runner.runner_seed(spec, GWKey("2025-26", 4))
    assert 0 <= first < 2**31


def test_classify_returns_one_column_per_seen_class() -> None:
    labels = np.array([0, 2, 2, 0, 2, 2])
    probabilities, classes = runner.classify(_params(), _X, labels, _X[:4], seed=1)
    assert classes.tolist() == [0, 2]
    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities, [[1 / 3, 2 / 3]] * 4)


def test_regress_returns_mean_and_sd() -> None:
    label = np.array([1.0, 3.0, 1.0, 3.0, 1.0, 3.0])
    moments = runner.regress(_params(), _X, label, _X[:3], seed=1)
    assert np.allclose(moments, [[2.0, 1.0]] * 3)


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("fail", "runner failed: stub failure"),
        ("noout", "wrote no out.npy"),
        ("noclasses", "wrote no classes.npy"),
        ("short", "returned shape"),
    ],
)
def test_classify_raises_on_a_bad_runner(mode: str, message: str) -> None:
    with pytest.raises(runner.TabICLRunnerError, match=message):
        runner.classify(_params(mode), _X, np.array([0, 1] * 3), _X, seed=1)


def test_regress_raises_on_a_short_output() -> None:
    with pytest.raises(runner.TabICLRunnerError, match="regress returned shape"):
        runner.regress(_params("short"), _X, np.ones(6), _X, seed=1)


def test_a_runner_without_stderr_still_names_the_failure() -> None:
    params = _params().model_copy(
        update={"command": [sys.executable, "-c", "raise SystemExit(3)"]}
    )
    with pytest.raises(runner.TabICLRunnerError, match="no stderr"):
        runner.regress(params, _X, np.ones(6), _X, seed=1)


def test_a_slow_runner_times_out() -> None:
    params = _params(timeout_seconds=1).model_copy(
        update={"command": [sys.executable, "-c", "import time; time.sleep(10)"]}
    )
    with pytest.raises(runner.TabICLRunnerError, match="timed out after 1s"):
        runner.regress(params, _X, np.ones(6), _X, seed=1)


def test_params_refuse_unknown_keys_and_need_a_checkpoint() -> None:
    with pytest.raises(ValueError, match="checkpoint"):
        TabICLParams.model_validate({})
    with pytest.raises(ValueError, match="num_leaves"):
        TabICLMinutesParams.model_validate({"checkpoint": "a", "num_leaves": 4})


def test_default_command_uses_the_runner_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python = tmp_path / "external" / "tabicl" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    monkeypatch.setattr(runner, "_repo_root", lambda: tmp_path)
    params = TabICLParams.model_validate({"checkpoint": "a"})
    assert runner._command(params) == [  # pyright: ignore[reportPrivateUsage]
        str(python),
        str(tmp_path / "external" / "tabicl" / "run.py"),
    ]


def test_runner_environment_is_installed_on_first_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> None:
        calls.append(list(argv))
        python = Path(str(kwargs["cwd"])) / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("")

    monkeypatch.setattr(runner, "run_command", fake_run)
    got = runner._runner_python(tmp_path)  # pyright: ignore[reportPrivateUsage]
    assert got == str(tmp_path / ".venv" / "bin" / "python")
    assert calls == [["uv", "sync", "--frozen"]]


def test_runner_environment_install_failures_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(argv: list[str], **kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(runner, "run_command", failing)
    with pytest.raises(runner.TabICLRunnerError, match="could not install"):
        runner._runner_python(tmp_path)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(runner, "run_command", lambda argv, **kwargs: None)
    with pytest.raises(runner.TabICLRunnerError, match="no interpreter"):
        runner._runner_python(tmp_path)  # pyright: ignore[reportPrivateUsage]


# --- tabicl_minutes -----------------------------------------------------------


def _minutes_spec(mode: str | None = None, **params: object) -> ModelSpec:
    return ModelSpec(
        name="tabicl_minutes_test",
        kind="tabicl_minutes",
        params={"checkpoint": "stub.ckpt", "command": _command(mode), **params},
        features=_FEATURES,
        components={"base": _spec()},
    )


@pytest.fixture
def league(tmp_path: Path) -> DataStore:
    return _store(tmp_path, stats=_HISTORY, status=_STATUS)


def _view(store: DataStore, gw: int = 8) -> PITView:
    return PITData(store).view(GWKey(_SEASON, gw))


def test_minutes_take_the_classifier_probabilities(league: DataStore) -> None:
    model = TabICLMinutes(_minutes_spec(min_history=0))
    view = _view(league)
    model.fit(view)
    dist = model.predict(view, _keys([1, 2, 3, 4]))
    played, long = played_and_long(dist)
    # The stub answers every row with the context's bin frequencies: over
    # GW1-7, 3 of 5 players play 90, one a cameo, one never.
    assert np.allclose(dist.pmf.sum(axis=1), 1.0)
    assert np.allclose(played, 0.8)
    assert np.allclose(long, 0.6)


def test_minutes_with_one_bin_use_it_as_a_prior(league: DataStore) -> None:
    # A one-row context holds one bin; a failing runner shows it is not called.
    model = TabICLMinutes(_minutes_spec("fail", min_history=0, max_context_rows=1))
    view = _view(league)
    model.fit(view)
    assert model._context is not None  # pyright: ignore[reportPrivateUsage]
    only = int(model._context[1][0])  # pyright: ignore[reportPrivateUsage]
    played, long = played_and_long(model.predict(view, _keys([1, 4])))
    assert np.allclose(played, float(only > 0))
    assert np.allclose(long, float(only == 2))


def test_minutes_refit_on_an_empty_window_drops_the_context(
    league: DataStore,
) -> None:
    model = TabICLMinutes(_minutes_spec())
    model.fit(_view(league))
    assert model._has_heads()  # pyright: ignore[reportPrivateUsage]
    model.fit(_view(league, gw=1))
    assert not model._has_heads()  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(RuntimeError, match="no context"):
        model._head_scores(_view(league), _X)  # pyright: ignore[reportPrivateUsage]


def test_minutes_refuse_time_decay_and_unknown_params() -> None:
    spec = _minutes_spec().model_copy(
        update={"train_window": TrainWindow(seasons_back=4, time_decay=0.01)}
    )
    with pytest.raises(ValueError, match="time_decay"):
        TabICLMinutes(spec)
    with pytest.raises(ValueError, match="num_leaves"):
        TabICLMinutes(_minutes_spec(num_leaves=4))


def test_minutes_pickle_keeps_the_context(league: DataStore) -> None:
    model = TabICLMinutes(_minutes_spec(min_history=0))
    view = _view(league)
    model.fit(view)
    clone = pickle.loads(pickle.dumps(model))  # noqa: S301 — our own object
    keys = _keys([1, 2])
    assert np.array_equal(clone.predict(view, keys).pmf, model.predict(view, keys).pmf)


def test_layered_spec_only_swaps_the_minutes_heads() -> None:
    specs = load_model_specs()
    control = specs["dc_layered_lgbm_minutes_v4"]
    treatment = specs["dc_layered_tabicl_minutes_v1"]
    assert treatment.components.keys() == control.components.keys()
    for slot in ("score", "involvement", "other"):
        assert treatment.components[slot] == control.components[slot]
    minutes, lgbm = treatment.components["minutes"], control.components["minutes"]
    assert (minutes.kind, lgbm.kind) == ("tabicl_minutes", "lgbm_minutes")
    assert minutes.components == lgbm.components
    assert minutes.features == lgbm.features
    assert treatment.params == control.params


# --- tabicl_direct ------------------------------------------------------------

_AS_OF = GWKey("2024-25", 2)


@pytest.fixture(scope="module")
def direct_league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    return build_league(DataStore(tmp_path_factory.mktemp("tabicl-league")))


def _direct_spec(mode: str | None = None) -> ModelSpec:
    spec = load_model_specs()["tabicl_direct_v1"]
    params = {**spec.params, "command": _command(mode)}
    return spec.model_copy(update={"params": params})


def test_direct_fit_predict_save_and_load(
    direct_league: DataStore, tmp_path: Path
) -> None:
    spec = _direct_spec()
    view = PITData(direct_league).view(_AS_OF)
    model = TabICLDirectPredictor(spec)
    model.fit(view)
    frame = model.predict(view, [_AS_OF])
    PredictionSchema.validate(frame)
    assert frame.height > 0
    assert frame["xpts"].n_unique() == 1
    assert frame["xpts_sd"].null_count() == 0
    assert frame["p_60"].null_count() == frame.height
    model.save(tmp_path / "artifact")
    loaded = TabICLDirectPredictor.load(tmp_path / "artifact", spec)
    again = loaded.predict(view, [_AS_OF])
    assert again.sort("player_key").equals(frame.sort("player_key"))


def test_direct_unfitted_predicts_a_cold_start(
    direct_league: DataStore, tmp_path: Path
) -> None:
    spec = _direct_spec("fail")
    view = PITData(direct_league).view(GWKey("2024-25", 1))
    model = TabICLDirectPredictor(spec)
    model.fit(view)
    frame = model.predict(view, [GWKey("2024-25", 1)])
    assert frame["xpts"].to_list() == [0.0] * frame.height
    assert frame["xpts_sd"].null_count() == frame.height
    model.save(tmp_path / "cold")
    assert not (tmp_path / "cold" / "context.npz").exists()
    reloaded = TabICLDirectPredictor.load(tmp_path / "cold", spec)
    again = reloaded.predict(view, [GWKey("2024-25", 1)])
    assert again.sort("player_key").equals(frame.sort("player_key"))


def test_direct_empty_horizon_is_an_empty_frame(direct_league: DataStore) -> None:
    view = PITData(direct_league).view(_AS_OF)
    model = TabICLDirectPredictor(_direct_spec())
    frame = model.predict(view, [GWKey("2024-25", 37)])
    assert frame.is_empty()


def test_direct_raises_on_a_row_without_features(
    direct_league: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = PITData(direct_league).view(_AS_OF)
    model = TabICLDirectPredictor(_direct_spec())
    model.fit(view)
    real = direct_tabicl.build_feature_matrix
    monkeypatch.setattr(
        direct_tabicl,
        "build_feature_matrix",
        lambda *args: real(*args).slice(1),  # pyright: ignore[reportUnknownLambdaType]
    )
    with pytest.raises(ValueError, match="no feature row"):
        model.predict(view, [_AS_OF])


def test_direct_refuses_bad_specs(tmp_path: Path) -> None:
    spec = _direct_spec()
    with pytest.raises(ValueError, match="needs features"):
        TabICLDirectPredictor(spec.model_copy(update={"features": []}))
    decayed = spec.model_copy(
        update={"train_window": TrainWindow(seasons_back=4, time_decay=0.01)}
    )
    with pytest.raises(ValueError, match="time_decay"):
        TabICLDirectPredictor(decayed)
    with pytest.raises(FileNotFoundError):
        TabICLDirectPredictor.load(tmp_path / "missing", spec)


def test_direct_context_keeps_the_latest_rows(direct_league: DataStore) -> None:
    spec = _direct_spec()
    capped = spec.model_copy(update={"params": {**spec.params, "max_context_rows": 1}})
    model = TabICLDirectPredictor(capped)
    model.fit(PITData(direct_league).view(_AS_OF))
    assert model._context is not None  # pyright: ignore[reportPrivateUsage]
    assert model._context[0].shape[0] == 1  # pyright: ignore[reportPrivateUsage]
