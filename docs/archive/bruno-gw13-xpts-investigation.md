# Bruno Fernandes GW13 xPts investigation (2026-12-04)

Ad-hoc investigation record: why the production line's xPts for B.Fernandes
(`player_key` 141746, Man Utd `team_key` 1) looked high for 2026-27 GW13
(Newcastle (H) v Man Utd, fixture 129). Not a promote call; findings feed
follow-up issues.

Data: `fplt data pull --official latest` (GW13 T-90m) plus all GW13 `manual-*`
checkpoints; `fplt data pull --build latest --hydrate-staged`
(build `cc1438b9…`, raw cutoff 2026-12-04T11:07Z). Primary predict run
`r_20261201T170849Z_3cac84` (`dc_layered_v4_native`, model_id
`62c56f72c4e7eca4`, code `1c8b9543`).

## Step 0 — what we hold

| Source | GW13 xPts | P(goal) | Notes |
|---|---:|---:|---|
| v4_native T-90m (primary, all v4_h* lines share it) | 4.42 | 0.31 | MID rank 11 |
| v4_native manual 28–30 Nov | ≈5.2 | 0.40 | same model, earlier builds; fell after GW12 data |
| ep_next_v1 (FPL `ep_next`) | 5.3 | — | the only other line |
| Market odds | — | — | none: the curated build has no `match_odds` table |
| Actual points | — | — | **not available** (see data gaps) |

So our number was below FPL's own EP, but high for its inputs. Man Utd scored 0
in GW11 and 0 in GW12 (conceded 4 each). DC gave them E[G] 1.32 away against
2.12, P(CS) 0.12. Bruno's last-10 xG is 0.23/90.

## Step 1 — split and trace

`fplt explain --model dc_layered_v4_native --season 2026-27 --gw 13 --player 141746`:
App 1.95 · G 1.55 · A 0.35 · CS 0.11 · resid 0.45. The goal term is the
outlier: P(goal) 0.31 from a team E[G] of 1.32.

Involvement refit at the GW13 deadline (`involvement_xg_v1`):

| Piece | Rate /90 |
|---|---:|
| FPL goals (shrunk, window 10) | 0.131 |
| FPL-native xG (shrunk, window 10) | 0.230 |
| blend (`xg_blend` 0.7) | 0.200 |
| `penalty_bonus` (`penalties_order == 1`) | **+0.300** |
| goal rate used | 0.500 → `goal_weight` 0.106 (top at Man Utd) |

The simulator shares team goals among the players on the pitch
(`_allocate_side`: weight × minutes / 90, plus `own_goal_weight`). With the
bonus, Bruno's on-pitch share is about 25% of Man Utd goals; without it, about 12%.

Counterfactual refits at the same PIT view (local refit reproduced the production
model_id and P(assist) exactly; 10k sims):

| Arm | xPts | P(goal) | P(haul) |
|---|---:|---:|---:|
| production (`penalty_bonus` 0.3) | 4.42 | 0.31 | 0.086 |
| `penalty_bonus` 0.1 | 3.84 | 0.22 | 0.052 |
| `penalty_bonus` 0 | 3.51 | 0.16 | 0.036 |
| `use_penalty_event` (p_penalty 0.12, python MC) | 4.18 | 0.27 | 0.069 |

**About 0.9 of Bruno's 4.42 xPts is the penalty bump.** The effect is league-wide:
18 players gain more than 0.3 xPts from it in GW13 (Palmer +1.88, Rudoni +1.29,
Barnes +1.17, Szoboszlai +0.92, Bruno +0.91).

### Why the bump looks wrong

1. **Double count.** FPL-native `expected_goals` is Opta xG and includes penalty
   xG (≈0.76 per kick). FPL `goals_scored` includes penalty goals. The taker's
   blended rate already carries his penalties, and the bump adds them again.
2. **Size.** A PL team scores roughly 0.10 penalty goals per match. A +0.30/90
   rate on top of a ~2.0/90 starting-XI rate sum gives the taker about 13% of all
   team goals from penalties alone. Real penalty goals are about 7% of team goals
   (≈0.10 of ≈1.4 per match), so the bump is roughly 2× too big even before the
   double count.
3. **Never validated in this regime.** W8/FDB-71 (`promo-evals-consolidated.md`)
   found 0 non-null `penalties_order` in vaastav history. Backtests only fired the
   bump for past penalty-missers. 2026-27 is the first season where it fires for
   every designated taker, and 0.3 was never tuned for that.
4. **More than one "taker" per team.** `rates.penalty_takers` treats a null
   `penalties_order` as unknown and falls back to "has a visible penalty miss".
   In live snapshots, null means "not on the list": 609 of 675 players at the
   GW13 deadline, while every team has exactly one `order == 1`. So 60 players
   got the bonus, not 20. Examples: Eze and Rice (Arsenal, Saka is order 1),
   Enzo (Man City, Haaland), Watkins (Villa, McGinn). Enzo gains +0.63 xPts from
   it, Strand Larsen +0.47, Evanilson +0.37, Eze +0.36. Fix: use the miss
   fallback only when the snapshot has no order data for the player's team
   (that is, vaastav). Tracked in e-mcm/fplt#612.

The bonus is a flat +0.30 per 90 on the goal *rate*, not +0.3 xG per match. It
only changes the taker's share of his team's simulated goals, so its effect in
xPts scales with team strength and his teammates' rates: +1.88 for Palmer,
+0.91 for Bruno, +0.23 for Haaland, whose own rate is already large.

## Other defects found on the way

- **`explain --player` depth was wrong for layered models (fix: e-mcm/fplt#610).**
  `fplt.optimise.explain._player_depth_rows` re-runs `parts.involvement.predict`
  and `parts.minutes.predict` on the **asked players only**. Team-share
  normalisation then divides the player's rate by itself: `goal_w` and
  `assist_w` always print 1.00, and xMins is likely inflated (86.6 printed vs
  65.6 in the stored minutes component). The stored-component path
  (`component_tables.depth_rows_from_component_tables`) was already correct.
  After the fix, the recompute path gives 0.106 / 65.7 for Bruno.
- **GW13 results missing from curated data.** Every 15-minute snapshot through
  2026-12-04 11:07Z still shows all ten GW13 fixtures with null scores and
  `finished=false`, 1–2 days after kickoff. There are no GW13
  `player_fixture_stats` rows. Actuals could not be scored, and this sandbox
  cannot reach the FPL API.
- **Market CS prior is inert in production.** `dc_layered_v4` sets
  `market_cs_strength: 0.5`. But the curated build (and the run's
  `staged_digests`) has no `match_odds`, and `dixon_coles` falls back to pure DC
  when odds are missing, without a warning.
- Stored `components/minutes.parquet` is pre-`hard_starters` (Bruno p_played
  0.76), while the final row is post (0.97). That's not a bug, but it isn't
  labelled, and it misleads anyone reading component tables.

## Ad-hoc work and how hard it was

| Step | How | Friction |
|---|---|---|
| Find "last finished GW" | hand dedupe of `staged/gameweeks` | Official runs start at GW13 but GW13 isn't `finished`. `--official --gw 12` just errors |
| Read any staged table | custom `latest(table, keys)` helper | Tables are 15-minute append snapshots (≈380k stats rows per GW). Every query needs latest-by-key dedupe. `fplt sql` has no staged views |
| Find the player | grep `players` by name | 3 "Fernandes" rows per season; ids differ by season |
| Same player across checkpoints and lines | glob `runs/*/predictions` + manifests | `fplt sql` (`player_fixture`, `official`) covers this; I found it late (discoverability) |
| Split xPts | `fplt explain --player` | Useful first-order split, but the depth table was wrong (bug above). No involvement rate breakdown |
| Trace to inputs | private functions `_fpl_rates`, `_xg_rates`, `penalty_takers` | No public "explain the weight" surface |
| Counterfactual arms | scratch script: copy `ModelSpec`, patch params, fit and predict | About 16 s per arm and reproducible, but there's no CLI for a param override. Native MC refuses `p_penalty`, so it needs the python backend |
| Actuals and market | — | Not available locally (above) |

Overall: the modelling trace was moderate once I knew the code. Most of the time
went on data plumbing (snapshot dedupe, GW and run discovery), and one wrong
explain output cost extra time.

## Recommended helpers (follow-up issues)

1. **Done in e-mcm/fplt#610.** Fix `explain --player` depth: predict involvement and
   minutes over the full fixture squad, then filter (regression test included).
2. Add an involvement trace to `explain --player`: fpl/xG/blend/penalty/set-piece
   rate pieces, `goal_weight`, and the expected on-pitch share (weight ÷ predicted
   XI weight sum). Label stored minutes as pre/post hard-XI.
3. `fplt explain --player` accepts a name (season-scoped fuzzy match, prints the
   key), and supports `--gw` with any checkpoint, not only plan-backed ones.
4. Counterfactual CLI: `fplt predict --model M --set
   components.involvement.params.penalty_bonus=0 --no-write`, printing a delta
   board versus the base spec for chosen players or teams.
5. **Done in e-mcm/fplt#611 (staged tables).** `fplt sql` registers `<table>` (latest
   row per entity key) and `<table>_history` for every staged table, with
   `--as-of SEASON:GW` / `--at ISO` cutoffs; the Python equivalent is
   `fplt.store.snapshot_views.latest_rows`. Still open: run component tables
   (`involvement`, `scoreline`, `other`) as views. Storage-side dedupe
   (change-only snapshots) is proposed in e-mcm/fplt#609.
6. Warn (once per fit) when `market_cs_strength > 0` and `match_odds` is absent;
   alert when a GW past all kickoffs still has null fixture scores.

Modelling follow-up (EvalSpec, no production flip; e-mcm/fplt#612): penalty handling. Candidates
are `penalty_bonus` dose (0 / 0.1 / 0.3) on 2026-27 live snapshots, and
`use_penalty_event` with non-penalty xG. Native MC needs `p_penalty` support
first.

## Repeating Step 0 with the new views

Needs e-mcm/fplt#611.

```bash
uv run fplt sql --as-of 2026-27:13 -c "
select s.gw, s.minutes, s.total_points, s.goals_scored, s.expected_goals,
       st.penalties_order
from player_fixture_stats s
join players p using (season, player_key)
left join player_status st using (season, player_key)
where s.season = '2026-27' and p.web_name = 'B.Fernandes'
order by s.gw desc"
```
