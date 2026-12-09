"""Direct LightGBM shares walk-forward slices with the layered model."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import fplt.models.composite  # noqa: F401 — runs @register_model
import fplt.models.direct  # noqa: F401 — runs @register_model
from fplt.backtest.walk_forward import walk_forward
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.features.form import FEATURE_COLUMNS, training_frame
from fplt.features.registry import build_feature_matrix, get_feature
from fplt.models.direct import LGBMDirectPredictor
from fplt.models.direct.lgbm import _fit_binary_head, _predict_binary
from fplt.models.spec import get_model, load_model_specs
from fplt.types import GWKey
from tests.builders import build_league, uncollapsed_writes
from tests.reference_fit import copy_store

_AS_OF = GWKey("2024-25", 2)


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """One builder league. Tests that write rows copy it first."""
    return build_league(DataStore(tmp_path_factory.mktemp("lgbm-league")))


@pytest.fixture(scope="module")
def fitted_v1(league: DataStore) -> tuple[object, object, LGBMDirectPredictor]:
    """One ``lgbm_direct_v1`` fit. Save/load fits again on purpose."""
    spec = load_model_specs()["lgbm_direct_v1"]
    view = PITData(league).view(_AS_OF)
    model = LGBMDirectPredictor(spec)
    model.fit(view)
    return spec, view, model


_KEYS = [
    "as_of_season",
    "as_of_gw",
    "target_season",
    "target_gw",
    "player_key",
    "fixture_id",
]


def test_registry_matches_the_yaml_spec() -> None:
    specs = load_model_specs()
    assert get_model(specs["lgbm_direct_v1"].kind) is LGBMDirectPredictor
    assert specs["lgbm_direct_v1"].features == [
        "context@1",
        "rolling_form@1",
        "opponent_strength@1",
    ]


def test_feature_matrix_carries_base_columns(league: DataStore) -> None:
    store = league
    view = PITData(store).view(_AS_OF)
    matrix = build_feature_matrix(
        view,
        ["context@1", "rolling_form@1", "opponent_strength@1"],
        [_AS_OF],
    )
    for column in FEATURE_COLUMNS:
        assert column in matrix.columns
    points = matrix.filter(pl.col("player_key") == 100)["total_points_rolling_5"]
    assert points.item() == 8.0
    assert get_feature("context", 1).grain == "player_fixture"


def test_training_frame_shifts_the_label_row(league: DataStore) -> None:
    store = league
    view = PITData(store).view(_AS_OF)
    train = training_frame(view)
    assert train.height == 2
    assert set(train.columns) == set(FEATURE_COLUMNS) | {
        "total_points",
        "minutes",
        "kickoff_time",
    }
    assert train["minutes"].null_count() == 0


def test_fit_predict_save_and_load(league: DataStore, tmp_path: Path) -> None:
    # Save/load is the assertion, so this fit stays fresh.
    store = league
    spec = load_model_specs()["lgbm_direct_v1"]
    view = PITData(store).view(_AS_OF)
    model = LGBMDirectPredictor(spec)
    model.fit(view)
    assert model._booster is not None
    predicted = model.predict(view, [_AS_OF]).sort("player_key")
    assert predicted.height == 2
    assert predicted["xpts"].null_count() == 0
    dest = tmp_path / "artifact"
    model.save(dest)
    loaded = LGBMDirectPredictor.load(dest, spec)
    got = loaded.predict(view, [_AS_OF]).sort("player_key")
    assert got.equals(predicted)
    with pytest.raises(FileExistsError):
        model.save(dest)


def test_lgbm_probs_emits_bounded_event_heads(
    league: DataStore, tmp_path: Path
) -> None:
    store = league
    specs = load_model_specs()
    spec = specs["lgbm_probs_v1"]
    assert spec.params.get("emit_probs") is True
    assert spec.kind == "lgbm_direct"
    view = PITData(store).view(_AS_OF)
    model = LGBMDirectPredictor(spec)
    model.fit(view)
    predicted = model.predict(view, [_AS_OF])
    assert predicted.height == 2
    for column in ("p_haul", "p_60", "p_played"):
        assert predicted[column].null_count() == 0
        values = predicted[column].to_list()
        assert all(0.0 <= float(value) <= 1.0 for value in values)
    # Tiny synthetic league is single-class on haul / 60+ → constant priors.
    assert predicted["p_haul"].to_list() == [0.0, 0.0]
    assert predicted["p_60"].to_list() == [1.0, 1.0]
    assert predicted["p_played"].to_list() == [1.0, 1.0]
    dest = tmp_path / "probs-artifact"
    model.save(dest)
    loaded = LGBMDirectPredictor.load(dest, spec)
    got = loaded.predict(view, [_AS_OF]).sort("player_key")
    assert got.select("p_haul", "p_60", "p_played").equals(
        predicted.sort("player_key").select("p_haul", "p_60", "p_played")
    )


def test_lgbm_direct_v1_still_leaves_probs_null(
    fitted_v1: tuple[object, object, LGBMDirectPredictor],
) -> None:
    _spec, view, model = fitted_v1
    predicted = model.predict(view, [_AS_OF])
    assert predicted["p_haul"].null_count() == predicted.height
    assert predicted["p_60"].null_count() == predicted.height
    assert predicted["p_played"].null_count() == predicted.height


def test_binary_head_trains_when_both_classes_present() -> None:
    """Regression: single-class prior path must not be the only covered branch."""
    rng = np.random.default_rng(0)
    n_features = len(FEATURE_COLUMNS)
    labels = np.array([0.0] * 20 + [1.0] * 20)
    matrix = rng.normal(size=(40, n_features))
    # Make class linearly separable on the first feature so the booster splits.
    matrix[:, 0] = labels * 3.0 + rng.normal(scale=0.05, size=40)
    weights = np.ones(40, dtype=float)
    spec = load_model_specs()["lgbm_probs_v1"]
    # Tiny trees so the synthetic signal is usable under parent YAML knobs.
    soft = spec.model_copy(
        update={
            "params": {
                **dict(spec.params),
                "num_leaves": 8,
                "min_child_samples": 2,
                "num_boost_round": 20,
            }
        }
    )
    booster, prior = _fit_binary_head(matrix, labels, weights, soft)
    assert booster is not None
    assert 0.4 <= prior <= 0.6
    scored = _predict_binary(booster, prior, matrix, matrix.shape[0])
    assert scored.shape == (40,)
    assert float(scored.min()) >= 0.0
    assert float(scored.max()) <= 1.0
    assert scored[labels == 1].mean() > scored[labels == 0].mean()


def test_layered_and_direct_share_walk_forward_slices(league: DataStore) -> None:
    store = league
    pit = PITData(store)
    as_ofs = [GWKey("2024-25", 1), GWKey("2024-25", 2)]
    specs = load_model_specs()
    layered = walk_forward(
        get_model("dc_layered")(specs["dc_layered_v1"]),
        pit,
        as_ofs,
        steps=2,
    )
    direct = walk_forward(
        get_model("lgbm_direct")(specs["lgbm_direct_v1"]),
        pit,
        as_ofs,
        steps=2,
    )
    left = layered.select(_KEYS).sort(_KEYS)
    right = direct.select(_KEYS).sort(_KEYS)
    assert left.equals(right)
    assert not left.is_empty()


def test_rolling_form_v2_counts_each_appearance_once(
    league: DataStore, tmp_path: Path
) -> None:
    """Regression (#609): v1 rolls over snapshot copies of the latest match."""
    from fplt.features.form import latest_form
    from tests.builders import add_recaptured_history

    store = add_recaptured_history(
        copy_store(league, tmp_path / "league"), player_key=100, season="2023-24"
    )
    view = PITData(store).view(GWKey("2024-25", 2))
    v1 = get_feature("rolling_form", 1).fn(view, [GWKey("2024-25", 2)])
    v2 = get_feature("rolling_form", 2).fn(view, [GWKey("2024-25", 2)])
    row1 = v1.filter(pl.col("player_key") == 100).row(0, named=True)
    row2 = v2.filter(pl.col("player_key") == 100).row(0, named=True)
    # Visible: six 2023-24 appearances (1..6 pts) + the 2024-25 GW1 match (8).
    # v1's newest rows are the 2024-25 match, then five GW6 copies.
    assert row1["total_points_rolling_3"] == pytest.approx((8 + 6 + 6) / 3)
    assert row2["total_points_rolling_3"] == pytest.approx((8 + 6 + 5) / 3)
    assert row2["total_points_rolling_5"] == pytest.approx((8 + 6 + 5 + 4 + 3) / 5)
    stats = view.table("player_fixture_stats").collect()
    assert latest_form(stats, unique=True).equals(
        latest_form(stats.sample(fraction=1.0, shuffle=True, seed=3), unique=True)
    )


def test_training_frame_unique_has_one_row_per_appearance(
    league: DataStore, tmp_path: Path
) -> None:
    store = copy_store(league, tmp_path / "league")
    # The builder's late-published row (after the GW2 deadline) stays hidden.
    cutoff = PITData(store).view(_AS_OF).cutoff
    gw1 = store.read("player_fixture_stats").filter(pl.col("available_at") <= cutoff)
    with uncollapsed_writes():  # pre-D2 restaged copies
        for i in range(1, 4):
            store.write(
                "player_fixture_stats",
                gw1.with_columns(pl.col("available_at") + pl.duration(hours=i)),
            )
    view = PITData(store).view(_AS_OF)
    assert training_frame(view).height == 4 * training_frame(view, unique=True).height
    assert training_frame(view, unique=True).height == gw1.height


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        (["context@1", "rolling_form@1", "opponent_strength@1"], False),
        (["context@1", "rolling_form@2"], True),
        (["rolling_form@10"], True),
        (["rolling_form@x", "other@2"], False),
    ],
)
def test_training_rows_follow_rolling_form_version(
    features: list[str], expected: bool
) -> None:
    from fplt.models.direct.lgbm import _unique_appearances

    assert _unique_appearances(features) is expected


def test_v2_specs_only_swap_rolling_form() -> None:
    specs = load_model_specs()
    for v1, v2 in (
        ("lgbm_direct_v1", "lgbm_direct_v2"),
        ("lgbm_probs_v1", "lgbm_probs_v2"),
    ):
        assert specs[v2].params == specs[v1].params
        assert specs[v2].features == [
            f.replace("rolling_form@1", "rolling_form@2") for f in specs[v1].features
        ]
