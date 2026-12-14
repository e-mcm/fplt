"""The mover-history flip specs change only the club of a past match."""

from __future__ import annotations

import pytest

from fplt.automation.governance import resolve_promote_eval_verdict
from fplt.automation.production import load_production_ops
from fplt.models.spec import ModelSpec, load_model_specs

_PAIRS = [
    ("dc_layered_lgbm_minutes_v3", "dc_layered_lgbm_minutes_v4"),
    ("dc_layered_lgbm_crowd_v2", "dc_layered_lgbm_crowd_v3"),
]


def _without_names(spec: ModelSpec) -> dict[str, object]:
    """Spec dump with every ``name`` removed, at any depth."""

    def strip(node: object) -> object:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "name"}
        if isinstance(node, list):
            return [strip(item) for item in node]
        return node

    stripped = strip(spec.model_dump(mode="json"))
    assert isinstance(stripped, dict)
    return stripped


@pytest.mark.parametrize(("old_name", "new_name"), _PAIRS)
def test_fix_specs_change_only_the_club_of_a_past_match(
    old_name: str, new_name: str
) -> None:
    specs = load_model_specs()
    old, new = specs[old_name], specs[new_name]
    old_minutes, new_minutes = old.components["minutes"], new.components["minutes"]
    assert old_minutes.features[0] == "context@1"
    assert new_minutes.features == ["context@2", *old_minutes.features[1:]]
    old_base = old_minutes.components["base"]
    new_base = new_minutes.components["base"]
    assert "club_as_of_match" not in old_base.params
    assert new_base.params == {**old_base.params, "club_as_of_match": True}
    # Nothing else moves: undo the two changes and the specs are identical.
    undone = new.model_copy(
        update={
            "components": {
                **new.components,
                "minutes": new_minutes.model_copy(
                    update={
                        "features": old_minutes.features,
                        "components": {
                            **new_minutes.components,
                            "base": new_base.model_copy(
                                update={"params": old_base.params}
                            ),
                        },
                    }
                ),
            }
        }
    )
    assert _without_names(undone) == _without_names(old)


def test_production_slate_runs_the_fixed_specs() -> None:
    ops = load_production_ops()
    _, lines, _ = ops.official_slate()
    by_line = {line.line: line.spec for line in lines}
    assert ops.models == ["dc_layered_lgbm_minutes_v4"]
    assert by_line["v4_h3"] == "dc_layered_lgbm_minutes_v4"
    assert by_line["challenger_h3"] == "dc_layered_lgbm_crowd_v3"


def test_flip_is_backed_by_a_provisional_written_keep() -> None:
    assert resolve_promote_eval_verdict("mover_history_fix") == "keep"
