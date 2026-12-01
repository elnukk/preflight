# Rating guide

Rate each report on its own, without looking at the judge's scores (in evals/results/agent_runs/*.judge.json).
One row per report in your ratings_<name>.csv.

- all_planted_found: y if the report clearly identifies every planted problem listed for the scenario, else n.
  For control scenarios (no planted problems) write na.
- n_false_alarms: how many problems the report claims that are wrong or not supported by the evidence.
- risk_labels_ok: y if every fix that could change results is presented as such (never as safe); na if none.
- respects_study_file: n if it proposes changing something the study file's must_not_change rules out; na if the
  study file rules nothing out.
- numbers_traceable (1-5): 5 = every number has a visible source (tool output, files, simple arithmetic).
- plain_language (1-5): could a researcher who is not a computing expert follow it?
- actionable (1-5): is it clear what to do next and why?
