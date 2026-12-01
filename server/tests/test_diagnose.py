from preflight_mcp.diagnose import dataloader_calls, diagnose

LOADER_SRC = """
import torch
from torch.utils.data import DataLoader
loader = DataLoader(ds, batch_size=64, shuffle=True)
eval_loader = DataLoader(ds, batch_size=64, num_workers=4, pin_memory=True)
model.to(device)
"""


def prof(util=70.0, cpu=50.0, peak=20000, total=40960, measured=True, **kw):
    base = {"exit_code": 0, "timed_out": False, "steps_seen": 20, "time_to_first_step_s": 2.0, "wall_s": 30,
            "gpu": {"adapter": "nvml" if measured else "mock", "measured": measured, "mean_util_pct": util,
                    "median_util_pct": util, "peak_mem_mb": peak, "mem_total_mb": total, "n_gpus": 1},
            "cpu": {"mean_pct": cpu}}
    base.update(kw)
    return base


def ids(result):
    return [f["id"] for f in result["findings"]]


def find(result, fid):
    return next(f for f in result["findings"] if f["id"] == fid)


def test_dataloader_calls():
    calls = dataloader_calls(LOADER_SRC)
    assert [(c["num_workers"], c["pin_memory"]) for c in calls] == [(None, None), (4, True)]


def test_dataloader_bound_from_source():
    r = diagnose(prof(util=25), source=LOADER_SRC)
    f = find(r, "dataloader_bound")
    assert f["risk"] == "safe" and f["confidence"] == "high"
    assert any("line 4" in e for e in f["evidence"])


def test_io_bound_and_simulated_confidence():
    f = find(diagnose(prof(util=20, cpu=10, measured=False)), "io_bound")
    assert f["confidence"] == "low" and any("simulated" in e for e in f["evidence"])


def test_memory_findings():
    assert "memory_near_limit" in ids(diagnose(prof(peak=39000)))
    r = diagnose(prof(peak=8000))
    assert find(r, "memory_headroom")["risk"] == "may_change_results"
    assert "oversized_gpu" in ids(r)


def test_profile_failed_classifies_oom():
    p = prof(exit_code=1, stderr_tail=["Traceback ...", "torch.OutOfMemoryError: CUDA out of memory."])
    f = find(diagnose(p), "profile_failed")
    assert f["risk"] == "failure_risk" and "out of memory" in f["title"]


def test_slow_startup_mentions_uncached_features():
    src = "feats = model.encode(texts)\nclf.fit(feats, y)\n"
    r = diagnose(prof(time_to_first_step_s=120, wall_s=150), source=src)
    assert any("caching" in e for e in find(r, "slow_startup")["evidence"])
    assert "uncached_features" not in ids(r)


def test_source_and_estimate_findings():
    est = {"runtime_h": {"low": 3.0, "point": 3.5, "high": 4.0}, "sbatch": {"time_limit_h": 2.0},
           "inputs": {"gpus": 2}, "warnings": ["exceeds the study's dollar budget ($5)"]}
    r = diagnose(estimate=est, source="for x in data:\n    loss.backward()\n")
    assert {"no_checkpoint", "no_subset_flag", "time_limit_too_short", "over_budget"} <= set(ids(r))
    assert find(r, "time_limit_too_short")["est_savings"]["gpu_hours_at_risk"] == 4.0


def test_mixed_precision_and_ordering():
    r = diagnose(prof(util=90, peak=39000), source=LOADER_SRC)
    assert find(r, "no_mixed_precision")["risk"] == "may_change_results"
    risks = [f["risk"] for f in r["findings"]]
    assert risks == sorted(risks, key=["failure_risk", "safe", "may_change_results"].index)
    assert "no_mixed_precision" not in ids(diagnose(prof(util=90), source=LOADER_SRC + "torch.autocast('cuda')"))


def test_history_findings():
    from pathlib import Path
    from preflight_mcp import slurm

    summary = slurm.summarize(slurm.parse_sacct((Path(__file__).parent / "fixtures" / "sacct.txt").read_text()))
    got = set(ids(diagnose(history_summary=summary)))
    assert {"early_failures", "timeouts", "cpus_overrequested", "memory_overrequested",
            "time_overrequested", "low_gpu_util_history"} <= got


def test_markers_missing():
    assert "no_progress_markers" in ids(diagnose(prof(steps_seen=0)))


def test_num_workers_resolved_from_argparse():
    src = ('import torch\np.add_argument("--num-workers", type=int, default=0)\n'
           'loader = DataLoader(ds, batch_size=8, num_workers=args.num_workers)\n')
    assert dataloader_calls(src)[0]["num_workers"] == 0
    assert "dataloader_bound" in ids(diagnose(prof(util=20, cpu=30), source=src))


CPU_SRC = "import random, time\nfor i in range(10):\n    time.sleep(0.01)\n"


def test_cpu_script_ignores_gpu_telemetry():
    r = diagnose(prof(util=20, cpu=1, peak=8000, measured=False), source=CPU_SRC)
    got = ids(r)
    assert "io_bound" in got
    assert not {"memory_headroom", "oversized_gpu", "dataloader_bound", "gpu_underutilized"} & set(got)
    assert any("GPU telemetry was ignored" in e for e in find(r, "io_bound")["evidence"])


def test_gpu_requested_unused():
    est = {"gpu_hours": {"point": 0.75}, "sbatch": {"gpus": 1}, "runtime_h": {}, "inputs": {"gpus": 1}}
    f = find(diagnose(estimate=est, source=CPU_SRC), "gpu_requested_unused")
    assert f["risk"] == "safe" and f["est_savings"] == {"gpu_hours": 0.75}
    assert "gpu_requested_unused" not in ids(diagnose(estimate=est, source=LOADER_SRC))


def test_memory_overrequested_single_run():
    p = prof(cpu=50)
    p["cpu"]["peak_rss_mb"] = 13
    f = find(diagnose(p, source=CPU_SRC, sbatch={"mem": "16G"}), "memory_overrequested")
    assert f["confidence"] == "low" and "16384 MB" in f["evidence"][0]
    p["cpu"]["peak_rss_mb"] = 9000
    assert "memory_overrequested" not in ids(diagnose(p, source=CPU_SRC, sbatch={"mem": "16G"}))


def test_short_profile_does_not_claim_io_bound():
    from preflight_mcp.diagnose import diagnose
    prof = {"exit_code": 0, "steps_seen": 11, "time_to_first_step_s": 0.9, "wall_s": 0.97,
            "gpu": {}, "cpu": {"mean_pct": 13.4, "peak_rss_mb": 45, "n_samples": 1}}
    ids = {f["id"] for f in diagnose(prof, source="import json\n")["findings"]}
    assert "io_bound" not in ids


def test_startup_judged_against_full_run():
    from preflight_mcp.diagnose import diagnose
    prof = {"exit_code": 0, "steps_seen": 30, "time_to_first_step_s": 55, "wall_s": 80, "gpu": {}, "cpu": {}}
    long_job = {"runtime_h": {"low": 0.2, "point": 0.23, "high": 0.34}, "sbatch": {}, "inputs": {"gpus": 1}}
    short_job = {"runtime_h": {"low": 0.03, "point": 0.04, "high": 0.05}, "sbatch": {}, "inputs": {"gpus": 1}}
    ids = lambda est: {f["id"] for f in diagnose(prof, est, source="x = 1\n")["findings"]}
    assert "slow_startup" not in ids(long_job)   # 55 s of a ~14 min job
    assert "slow_startup" in ids(short_job)      # 55 s of a ~2.4 min job
    assert "slow_startup" in ids(None)           # no estimate: judge against the profile, as before


def test_tags_link_findings_to_study_file():
    from preflight_mcp.diagnose import diagnose
    prof = {"exit_code": 0, "steps_seen": 30, "time_to_first_step_s": 1, "wall_s": 30,
            "gpu": {"adapter": "nvml", "measured": True, "mean_util_pct": 85, "median_util_pct": 85,
                    "peak_mem_mb": 12000, "mem_total_mb": 40000, "n_gpus": 1},
            "cpu": {"mean_pct": 100, "peak_rss_mb": 900, "n_samples": 100}}
    src = "import torch\nx = x.to(device)\n"
    study = {"must_not_change": ["Numerical precision", "the dataset"]}
    found = {f["id"]: f for f in diagnose(prof, source=src, study=study)["findings"]}
    mp = found["no_mixed_precision"]
    assert mp["label"].startswith("May change results")
    assert mp["changes"] == "numerical precision"
    assert mp["conflicts_with_study"] == ["Numerical precision"]
    assert mp["verification"].startswith("ruled out")
    hr = found["memory_headroom"]
    assert hr["conflicts_with_study"] == [] and hr["verification"].startswith("required")
    out = diagnose(prof, source=src, study=study)
    assert out["counts"]["ruled_out_by_study"] == 1
    safe = diagnose({**prof, "gpu": {**prof["gpu"], "mean_util_pct": 20}}, source=src)["findings"]
    assert all(f["verification"] == "not needed" for f in safe if f["risk"] == "safe")


def test_small_memory_overrequest_is_not_flagged():
    from preflight_mcp.diagnose import from_requests
    prof = {"cpu": {"peak_rss_mb": 15}}
    assert not from_requests({"mem": "2G"}, prof, "x=1\n", None)          # 2 GB for a 15 MB job: not worth a finding
    ids = [f.id for f in from_requests({"mem": "64G"}, prof, "x=1\n", None)]
    assert ids == ["memory_overrequested"]


def test_trainer_counts_as_checkpointing_and_resume_lowers_confidence():
    from preflight_mcp.diagnose import from_source
    long_est = {"runtime_h": {"low": 3, "point": 4, "high": 5}}
    assert "no_checkpoint" not in [f.id for f in from_source("import lightning as L\ntrainer = L.Trainer()\n", long_est)]
    resumable = ("import os, json\nfor x in items:\n    out = f'res/{x}.json'\n    if os.path.exists(out):\n"
                 "        continue\n    open(out, 'w').write(json.dumps(run(x)))\n")
    f = next(f for f in from_source(resumable, long_est) if f.id == "no_checkpoint")
    assert f.confidence == "low" and any("skip work" in e for e in f.evidence)


def test_gpu_unused_reads_local_modules(tmp_path):
    from preflight_mcp.diagnose import diagnose, local_imports
    (tmp_path / "functions.py").write_text("import jax\n")
    script = "from functions import *\nimport os\nrun()\n"
    found, missing = local_imports(script, tmp_path)
    assert "import jax" in found and missing == []
    ids = {f["id"] for f in diagnose(source=script, sbatch={"gpus": 1}, extra_source=found)["findings"]}
    assert "gpu_requested_unused" not in ids
    out = diagnose(source="from helpers import *\n", sbatch={"gpus": 1}, unresolved_imports=["helpers"])["findings"]
    f = next(f for f in out if f["id"] == "gpu_requested_unused")
    assert f["confidence"] == "low" and any("helpers" in e for e in f["evidence"])
