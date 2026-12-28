"""TabICL P(played) / P(≥60) minutes component (``tabicl_minutes``).

``lgbm_minutes`` with its two LightGBM heads replaced by one TabICL
classifier (``fplt.models.external.tabicl``). Everything else is
``lgbm_minutes``'s: the same ``training_frame`` rows and spec ``features``,
the wrapped ``components.base`` minutes shape and hard zeros, the
``min_history`` debutant fallback and the optional availability gate.

TabICL learns in context, so ``fit`` only keeps the latest
``max_context_rows`` training rows. Each gameweek's feature matrix is then
classified into three minutes bins, ``0`` / ``1–59`` / ``60+``, read against
that context. One classifier gives both probabilities, so P(≥60) can never
exceed P(played) (the LightGBM heads are independent and need a cap).
TabICL takes no sample weights, so a spec with ``train_window.time_decay``
is refused rather than silently unweighted.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.models.component_params import TabICLMinutesParams, parse_component_params
from fplt.models.components.minutes.lgbm import LGBMMinutes
from fplt.models.external.tabicl import classify, context_rows, runner_seed
from fplt.models.spec import ModelSpec, register_component

# Minutes bins TabICL classifies: 0, 1-59, 60+.
_BIN_EDGES = (1.0, 60.0)
_N_BINS = 3


class TabICLMinutes(LGBMMinutes):
    """Minutes PMF with TabICL P(played) / P(≥60) on a base component's shape.

    See the module docstring. Params are ``TabICLMinutesParams``.
    """

    can_read: ClassVar[frozenset[str]] = LGBMMinutes.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    def _parse_params(self, spec: ModelSpec) -> tuple[int, bool]:
        """Validate ``spec.params``; return ``(min_history, apply_gate)``.

        Raises:
            ValueError: Bad params, or ``train_window.time_decay`` is set.
        """
        self._params = parse_component_params(TabICLMinutesParams, spec.params)
        if spec.train_window.time_decay is not None:
            raise ValueError(
                "tabicl_minutes takes no sample weights; unset train_window.time_decay"
            )
        self._context: tuple[np.ndarray, np.ndarray] | None = None
        return self._params.min_history, self._params.apply_availability_gate

    def fit(self, view: PITView) -> None:
        """Fit the base component and keep the TabICL context (see module)."""
        self._context = None
        super().fit(view)

    def _fit_heads(self, view: PITView, train: pl.DataFrame) -> None:
        """Keep the latest training rows and their minutes bin as context."""
        del view
        keep = context_rows(
            train["kickoff_time"].to_numpy(), self._params.max_context_rows
        )
        matrix = train.select(self._columns).to_numpy().astype(np.float64)[keep]
        minutes = train["minutes"].to_numpy().astype(np.float64)[keep]
        bins = np.digitize(minutes, _BIN_EDGES).astype(np.int64)
        self._context = (matrix, bins)

    def _has_heads(self) -> bool:
        """Whether ``fit`` kept a context (at least two training rows)."""
        return self._context is not None

    def _head_scores(self, view: PITView, values: np.ndarray) -> dict[str, np.ndarray]:
        """Classify one gameweek's rows; P(played) = 1 − P(0), P(≥60) = P(60+)."""
        if self._context is None:
            raise RuntimeError("tabicl_minutes has no context; fit it first")
        matrix, bins = self._context
        full = np.zeros((values.shape[0], _N_BINS), dtype=np.float64)
        if np.unique(bins).size == 1:
            # One bin is a constant prior, as lgbm_minutes' single-class heads.
            full[:, int(bins[0])] = 1.0
            return {"p_played": 1.0 - full[:, 0], "p_60": full[:, 2]}
        probabilities, classes = classify(
            self._params,
            matrix,
            bins,
            values,
            runner_seed(self.spec, view.as_of),
        )
        full[:, classes.astype(np.int64)] = probabilities
        played = np.clip(1.0 - full[:, 0], 0.0, 1.0)
        return {"p_played": played, "p_60": np.clip(full[:, 2], 0.0, played)}


register_component("tabicl_minutes")(TabICLMinutes)
