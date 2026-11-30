import json
import os
import subprocess
import sys
import time

from tests.conftest import REPO

HOOK = REPO / "hooks" / "pre_launch.py"


def run_hook(cmd, cwd):
    payload = {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": str(cwd)}
    out = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)["hookSpecificOutput"] if out.stdout.strip() else None


def test_ignores_non_launch(toy):
    assert run_hook("ls -la", toy) is None
    assert run_hook("PREFLIGHT_SKIP=1 sbatch train.sbatch", toy) is None


def test_asks_without_estimate(toy):
    out = run_hook("sbatch train.sbatch", toy)
    assert out["permissionDecision"] == "ask"
    assert "train.sbatch" in out["permissionDecisionReason"]
    assert run_hook("python train.py --epochs 5", toy)["permissionDecision"] == "ask"


def test_block_mode(toy):
    (toy / ".preflight").mkdir()
    (toy / ".preflight" / "study.yaml").write_text("name: t\nhook_mode: block\n")
    assert run_hook("sbatch train.sbatch", toy)["permissionDecision"] == "deny"


def write_estimate(toy, target, created_at):
    d = toy / ".preflight" / "estimates"
    d.mkdir(parents=True, exist_ok=True)
    (d / "e.json").write_text(json.dumps({"keys": [str(target)], "created_at": created_at}))


def test_allows_with_fresh_estimate(toy):
    write_estimate(toy, toy / "train.sbatch", time.time() + 1)
    assert run_hook("sbatch train.sbatch", toy) is None


def test_stale_estimate_after_edit(toy):
    write_estimate(toy, toy / "train.sbatch", time.time() - 100)
    os.utime(toy / "train.sbatch")
    assert run_hook("sbatch train.sbatch", toy)["permissionDecision"] == "ask"


READ_ONLY = [
    "cat train.sbatch",
    "less train.sbatch",
    "head -n 20 train.sbatch",
    "grep -n time train.sbatch",
    "sed -n 1,10p train.sbatch",
    "vim train.sbatch",
    "git add train.sbatch train.py",
    "git diff train.py",
    "ls *.sbatch",
    "cp train.sbatch train_backup.sbatch",
    "wc -l train.py",
    "python -m py_compile train.py",
    "echo 'remember to sbatch train.sbatch later'",
    "grep -rn sbatch README.md",
    "cat train.py | grep torchrun",
    "man sbatch",
    "which sbatch",
    "sbatch --help",
    "sbatch --version",
]

LAUNCHES = [
    "sbatch train.sbatch",
    "cd . && sbatch train.sbatch",
    "sbatch --time=01:00:00 train.sbatch",
    "srun python train.py",
    "srun --gres=gpu:1 python3 train.py --epochs 5",
    "nohup python train.py > log.txt 2>&1 &",
    "CUDA_VISIBLE_DEVICES=0 python train.py",
    "uv run python train.py",
    "time python3 -u train.py",
    "torchrun --nproc_per_node 4 train.py",
    "accelerate launch train.py",
    "deepspeed train.py",
    "python -m torch.distributed.run --nproc_per_node 2 train.py",
    "ls && sbatch train.sbatch",
    "bash train.sbatch",
]


import pytest  # noqa: E402


@pytest.mark.parametrize("cmd", READ_ONLY)
def test_read_only_commands_pass(toy, cmd):
    assert run_hook(cmd, toy) is None, cmd


@pytest.mark.parametrize("cmd", LAUNCHES)
def test_launch_commands_are_caught(toy, cmd):
    out = run_hook(cmd, toy)
    assert out and out["permissionDecision"] == "ask", cmd


@pytest.mark.parametrize("cmd,expected", [
    ("srun -n 4 python train.py", True),
    ("ssh login sbatch train.sbatch", True),
    ("ssh login 'cd proj && sbatch train.sbatch'", True),
    ("ssh login cat train.sbatch", False),
    ("srun --pty bash", False),
])
def test_wrapped_commands(toy, cmd, expected):
    assert (run_hook(cmd, toy) is not None) == expected, cmd


def test_launch_guard_in_visible_study_file(toy):
    (toy / "preflight.yaml").write_text("name: t\nlaunch_guard: block\n")
    assert run_hook("sbatch train.sbatch", toy)["permissionDecision"] == "deny"


@pytest.mark.parametrize("cmd,expected", [
    ('echo "done; sbatch train.sbatch"', False),
    ("git commit -m 'note: run sbatch train.sbatch && check'", False),
    ('python -c "import torch; print(torch.cuda.is_available())"', False),
    ('bash -c "python train.py --epochs 3"', True),
    ("bash -lc 'cd . && sbatch train.sbatch'", True),
    ("echo start; sbatch train.sbatch", True),
])
def test_quotes_and_shell_c(toy, cmd, expected):
    assert (run_hook(cmd, toy) is not None) == expected, cmd
