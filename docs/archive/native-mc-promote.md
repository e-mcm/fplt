# Native Monte Carlo in production — decision record (FDB-292 / FDB-293)

> **Canonical verdicts:** [`results.md`](../results.md), generated from the experiment register (`configs/experiments/register.yaml`). This page is the historical write-up; where they differ, the register wins.

**Written:** 2026-12-04 (reconstructed; model review A0) · **Tasks:** FDB-292 (L6 board), FDB-293 (production flip)  
**Control:** `dc_layered_v4` (`mc_backend: python`) · **Treatment:** `dc_layered_v4_native` (`mc_backend: native`, `fplt-mc` wheel)  
**EvalSpec:** `dc_layered_v4_native_ab` · **Audit:** `configs/evals/results/dc_layered_v4_native/primary/{audit.json,l6_gates.json}`  
**Registry:** `dc_layered_v4_native` (FDB-292, `drop`) and `dc_layered_v4_native_production` (FDB-293, provisional `keep`)  
**Production:** `configs/ops/production.yaml` `models: [dc_layered_v4_native]` — **unchanged by this record**

---

## Call

**Provisional keep, retained pending human re-approval. No production change.**

The strict L6 equivalence gate **failed** on one of its six checks: the FWD signed ΔxPts interval excludes 0. The other five checks pass. The registry records that board (FDB-292) as `drop`. Production was nevertheless flipped to native as FDB-293 ("native keep / L6 prediction-PASS" in the ModelSpec and ops comments). No FDB-293 write-up survived the history squash at #529. This record states what the repo holds and marks the keep provisional. Under [`eval-protocol.md`](../eval-protocol.md) §2.4 it is not silently un-flipped. A human either re-approves it or reverts it in an explicit PR.

---

## What was measured (FDB-292)

| | |
|---|---|
| Window | 2025-26 GW10–17, walk-forward, `steps: 8` (H=8), `seasons_back: 4` |
| Pairing | promote-eval CRN (`eval_seed`), `n_sims: 10000`, seed 0 |
| Provenance | git `8af0a28e`, clean; `fplt-mc` 0.5.0 (kernel API 2, Philox4x64-10, `-O3 -ffp-contract=off`, no fast-math) |
| Model ids | control `1a1a9fd52db7250e`, treatment `62c56f72c4e7eca4` |
| Rows | 6,728 scored player-fixture rows, 8 GWs |
| Runner verdict | `inconclusive` (improvement levers never auto-keep) |

Gates from `native-mc-build-spec` §4, as declared in the EvalSpec. Δ = native − python, per-GW HAC interval:

| Gate | Statistic | 95% CI (HAC) | Bootstrap CI | Pass |
|---|---:|---|---|:-:|
| mean \|ΔxPts\| ≤ 0.02 | **0.0082** | — | — | ✅ |
| signed ΔxPts, all | +7.4e-5 | [−1.8e-4, +3.2e-4] | [−1.5e-4, +3.2e-4] | ✅ |
| signed ΔxPts, GK | −9.7e-5 | [−3.8e-4, +1.9e-4] | [−3.5e-4, +1.6e-4] | ✅ |
| signed ΔxPts, DEF | +5.3e-5 | [−4.7e-4, +5.7e-4] | [−4.3e-4, +5.7e-4] | ✅ |
| signed ΔxPts, MID | −4.5e-5 | [−3.5e-4, +2.6e-4] | [−3.1e-4, +2.9e-4] | ✅ |
| signed ΔxPts, **FWD** | **+7.8e-4** | **[+8.9e-5, +1.47e-3]** (p = 0.027) | [+7.8e-5, +1.65e-3] | ❌ |
| haul-Brier Δ, all | −5.7e-6 | [−1.3e-5, +1.5e-6] | [−1.4e-5, +1.8e-6] | ✅ |

(The FDB-292 registry note says "CI (+7.8e-4)"; +7.8e-4 is the FWD **mean**, and the interval is the one above.)

## Reading

- **The failure is statistically marginal.** Five signed-ΔxPts intervals are tested without a multiplicity correction. The FWD p-value of 0.027 would not survive Holm or Bonferroni over those five (0.027 × 5 = 0.135). The HAC standard error rests on 8 per-GW points. This is one marginal rejection, not a demonstrated bias.
- **The failure is economically negligible.** +7.8e-4 xPts per FWD player-fixture is about 4% of the 0.02 mean-|ΔxPts| tolerance the same spec accepts. It is roughly 0.09 xPts per season for a three-forward squad. The pooled signed Δ and the haul Brier both sit on 0.
- **It is still a strict-gate failure.** The spec says the signed CI must cover 0 for every position, and it does not for FWD. A written keep therefore overrides a declared gate. That is why the keep is provisional rather than clean.

## Rationale for keep (what the repo can and cannot show)

- **Equivalence of the kernel.** `mc/tests/test_{allocate,points,simulate}_parity.py` check the native K2–K5 kernels against the Python reference under injected uniforms (L1–L3/L5). `tests/unit/test_simulation_native.py` covers backend resolution and the fail-loud wrapper. `tests/contracts/test_predictors.py` runs the native spec through the predictor contract suite, including the leakage test. Python and native outputs differ only through the RNG streams (Philox inside the wheel vs numpy), which is what L6 tests statistically.
- **Speed.** The EvalSpec says the L6 window was chosen to match "L7 timing", and `design.md` §5.6 notes the native path avoids `(P, n)` sample materialisation (K5 summaries). **No L7 timing record is in the repo.** `audit.json` reports a combined wall clock of 444 s for both arms, not per arm. The speed benefit is therefore asserted, not documented here.
- **Fail-loud deployment.** Production requires the `fplt-mc` wheel (`pyproject.toml` `no-build-package`, `tests/unit/test_production_ops.py`). A missing wheel raises; there is no silent fallback to Python MC.

## To clear or reverse the provisional keep (human decision)

1. **Re-approve:** accept the FWD +7.8e-4 as within tolerance in a reviewed PR. Optionally amend the L6 gate to a multiplicity-corrected or practical-equivalence (TOST-style) bound on signed ΔxPts, then mark the registry entry non-provisional.
2. **Or confirm first:** re-run `dc_layered_v4_native_ab` on a disjoint window (e.g. 2025-26 GW18–38 or 2024-25) and commit the per-arm timing. Clear provisional if FWD signed Δ covers 0 or stays below a declared practical bound. Investigate the FWD path (goal / assist allocation) if the same sign replicates.
3. **Or revert:** set ops `models` back to `dc_layered_v4` in an explicit flip PR (governance applies).

Not done here: no change to `configs/ops/production.yaml` or to the released `dc_layered_v4_native.yaml`. Its header comment "L6 prediction-PASS" overstates the gate result, but production ModelSpecs are immutable in place.
