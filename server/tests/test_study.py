import pytest
import yaml

from preflight_mcp import study


def test_update_creates_and_merges(tmp_path):
    study.update(tmp_path, name="toy", budget={"gpu_hours": 10})
    study.update(tmp_path, outputs=[{"path": "results/metrics.json", "metrics": {"loss": {"abs": 1e-6}}}],
                 rates={"usd_per_gpu_hour": 1.5})
    s = study.load(tmp_path)
    assert s["name"] == "toy" and s["budget"] == {"gpu_hours": 10, "usd": None}
    assert s["rates"]["usd_per_gpu_hour"] == 1.5 and s["rates"]["pue"] == 1.3
    assert s["outputs"][0]["metrics"]["loss"] == {"abs": 1e-6}
    assert yaml.safe_load(study.study_path(tmp_path).read_text())["name"] == "toy"


@pytest.mark.parametrize("fields,msg", [
    ({"outputs": [{"metrics": {}}]}, "needs a 'path'"),
    ({"outputs": [{"path": "m.json", "metrics": {"acc": "a lot"}}]}, "how much it may move"),
    ({"budget": {"hours": 3}}, "budget.hours"),
    ({"rates": {"usd_per_gpu_hour": "cheap"}}, "cluster.usd_per_gpu_hour"),
    ({"hook_mode": "loud"}, "launch_guard"),
])
def test_update_rejects_bad_fields(tmp_path, fields, msg):
    with pytest.raises(ValueError, match=msg):
        study.update(tmp_path, name="x", **fields)
    assert not study.study_path(tmp_path).exists()


def test_goal_and_must_not_change(tmp_path):
    study.update(tmp_path, name="t", goal="Classify sentiment", must_not_change="the model")
    s = study.load(tmp_path)
    assert s["goal"] == "Classify sentiment" and s["must_not_change"] == ["the model"]
    with pytest.raises(ValueError, match="must_not_change"):
        study.update(tmp_path, must_not_change=[3])


@pytest.mark.parametrize("text,tol", [
    (0.002, {"abs": 0.002}), ("0.002", {"abs": 0.002}), ("±0.5", {"abs": 0.5}), ("+-1e-3", {"abs": 0.001}),
    ("1%", {"rel": 0.01}), (" 2.5 % ", {"rel": 0.025}), ({"rel": 0.1}, {"rel": 0.1}),
    ("about 1", None), (True, None), ({}, None),
])
def test_parse_tolerance(text, tol):
    assert study.parse_tolerance(text) == tol


def test_plain_file_is_read(tmp_path):
    (tmp_path / "preflight.yaml").write_text(
        "name: pilot\nmust_not_change:\n  - batch size\noutputs:\n  - path: results/m.json\n    metrics:\n"
        "      val_accuracy: 0.002\n      loss: 1%\nbudget:\n  gpu_hours:\n  dollars: 20\ncluster:\n"
        "  dollars_per_gpu_hour: 1.1\n  gpu_watts: 300\nlaunch_guard: block\n")
    s = study.load(tmp_path)
    assert s["outputs"][0]["metrics"] == {"val_accuracy": {"abs": 0.002}, "loss": {"rel": 0.01}}
    assert s["budget"] == {"gpu_hours": None, "usd": 20}
    assert s["rates"]["usd_per_gpu_hour"] == 1.1 and s["rates"]["gpu_tdp_watts"] == 300 and s["rates"]["pue"] == 1.3
    assert s["hook_mode"] == "block" and s["must_not_change"] == ["batch size"]


def test_render_round_trip_and_comments(tmp_path):
    study.update(tmp_path, name="pilot", goal="Test: a pilot", must_not_change=["the model", "epochs"],
                 outputs=[{"path": "results/m.json", "metrics": {"acc": 0.002, "loss": "1%"}}],
                 budget={"usd": 20})
    path = tmp_path / "preflight.yaml"
    text = path.read_text()
    assert text.startswith("# Preflight study file. This is the only file you need to edit.")
    assert "      acc: 0.002\n" in text and "      loss: 1%\n" in text and "dollars: 20" in text
    s = study.load(tmp_path)
    assert s["goal"] == "Test: a pilot" and s["outputs"][0]["metrics"]["loss"] == {"rel": 0.01}
    assert yaml.safe_load(text)["launch_guard"] == "warn"


def test_legacy_location_still_used(tmp_path):
    (tmp_path / ".preflight").mkdir()
    (tmp_path / ".preflight" / "study.yaml").write_text("name: old\nhook_mode: block\n")
    assert study.load(tmp_path)["name"] == "old" and study.load(tmp_path)["hook_mode"] == "block"
    study.update(tmp_path, goal="g")
    assert not (tmp_path / "preflight.yaml").exists()  # keeps editing the file the project already has
