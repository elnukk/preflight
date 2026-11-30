---
name: preflight
description: Estimate and profile an experiment (script or sbatch file) before launching it.
argument-hint: "[script-or-sbatch] [launch command]"
disable-model-invocation: true
---

Run a Preflight check on: $ARGUMENTS

Follow the `compute-efficiency` skill throughout.

1. **Locate the files.** Resolve each path against the current working directory. If one is not there, search the
   project for it (Glob `**/<name>`). If several match, list them and ask which one; if none match, ask for the path.
   If no file was given, look for sbatch files and training scripts in the current directory and ask which to check.
2. **Load the study file.** Find the project root (nearest folder with `preflight.yaml` or `.preflight/`, else the
   script's folder) and read the study file: `preflight.yaml`, or the older `.preflight/study.yaml`. It is the one
   file the researcher edits. If there is none, do not interview the researcher: follow the `/preflight:setup` steps
   to create one pre-filled from the code, then continue the check. Respect every item in `must_not_change`.
3. **Read the code.** Read the script, any sbatch file and any config file the script loads. Work out the full-run
   dataset size, epochs and GPU count from the code and the launch arguments. Launch arguments in the sbatch file
   override argparse defaults.
4. **Profile.** Call `capabilities`, then `profile_run` with a subset big enough for at least 10 progress steps and
   10–60 s of runtime (`max_seconds` 120). If the script ignores `PREFLIGHT_SUBSET`, use its own subset or debug flag
   in `cmd`. If it prints no `[preflight]` progress lines, say so and suggest the two-line patch that adds them;
   do not apply it without asking.
5. **Estimate.** Call `estimate_job` with the `profile_id` and the numbers from step 3.
6. **Diagnose.** Call `diagnose` with the `profile_id`, `estimate_id`, `script_path` and `sbatch_path`, plus
   `include_history` when `capabilities` says Slurm accounting is available. With history, it also looks up earlier
   runs of this job by its sbatch job name (`previous_runs`): say how often it was submitted, how those runs ended,
   and how long the finished ones took next to the new estimate. Read the code to confirm or reject each finding;
   drop findings the code contradicts and say why.
7. **Report** to the researcher, in this order:
   - **Summary, three short lines in everyday words:** will the job finish as submitted, what it will cost (time and
     dollars, as a range), and the single most important thing to change first. When `waste` from `diagnose` is
     not zero, add one line on what is at stake: GPU-hours and dollars lost if a failure risk happens, and saved by
     the safe fixes.
   - a table of runtime, GPU-hours, $, kWh and kg CO2 (low / point / high) with the basis and assumptions, including
     where the energy figure comes from (`power_source`);
   - every warning, saying plainly when GPU numbers are simulated;
   - findings grouped by their `label`: **Will likely fail**, **Safe fixes (results stay the same)**, and **May
     change results (check before using)**. For each: the evidence, what the fix `changes`, and a proposed diff where
     one applies. Fixes that may change results are only recommended after `verify_change` passes; otherwise say
     they are unverified and offer to verify them.
   - findings whose `conflicts_with_study` is not empty go in a last group, **Ruled out by your study file**: say
     what the fix would have changed and which line of the study file rules it out. Do not propose a diff for them.
     A failure risk stays in the first group, but its fix must avoid the ruled-out items.
8. **Do not launch** the full job or apply any change. Ask the researcher what to do next.
9. **If the researcher approves fixes,** apply exactly those diffs, then check again. If only the sbatch file
   changed, call `estimate_job` with the same `profile_id`; if the script changed, call `profile_run` again first.
   Then call `diagnose` again. The launch guard lets the launch through once the newest check of the edited files
   shows no failure risks; tell the researcher whether it does. Launch only if they ask you to.
10. **Feedback** (only in an interactive session, once per check, and skip it if the researcher declines): ask with
    AskUserQuestion, multi-select, "Which of these will you act on?" and "Do any of these look wrong?", listing up to
    four findings by title. Record each answer with `record_feedback` (`will_act`, `wrong`, or `not_helpful` for
    findings they chose not to act on).
