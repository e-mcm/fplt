"""Pandera.polars and pydantic schemas for tables that cross module boundaries.

Data-model contracts: ``manifests`` (runs, builds, official including
``SubmittedRecord``, experiments), ``l2``, ``outcomes``, ``squad_state_table``,
``experiment_results``, ``run_components`` (layered predict-run sub-model
tables), ``error_attribution`` (toolkit §1.1 oracle-gain table). Official
points PMFs live in ``fplt.store.points_pmf``. Ops-06 quarantine rows:
``quarantine.QuarantineRecordSchema``. Curated-store audit rows (#609):
``data_audit.DataAuditSchema``. Ops-08 weekly report rows:
``weekly_report.WeeklyReportSchema``. Derived catalog:
``catalog.CatalogRunSchema`` (Stage C / step 8). Ops-10 health document:
``status.StatusDocument``. Timing JSON: ``timing.TimingRecord``. This-week
timing panel tables: ``run_timing``. Residual signal screen (#402):
``signal_screen.SignalScreenSchema``. Two-stage screening (#408):
``two_stage_screening.TwoStageScreenSchema``. Sweeps (#409):
``sweeps.ResponseCurveSchema`` / ``HeatmapSchema``. Weekly loop brief
(#441): ``loop_brief.LoopBrief``. Idea register + proposal specs (#443):
``loop_ideas.IdeaRegister`` / ``ProposalSpec``.
"""
