#!/usr/bin/env python3
"""PreToolUse hook: ask (warn mode) or deny (block mode) job launches that have no fresh Preflight estimate."""
import json
import re
import shlex
import sys
from pathlib import Path

# A command launches a job only when a launcher is the program being run, not merely mentioned
# (`cat train.sbatch`, `grep sbatch README` and `git add train.sbatch` are not launches).
OPERATORS = ("&&", "||", "$(", ";", "&", "|", "\n", "`", "(", ")")


def split_segments(cmd: str) -> list[str]:
    """Split a shell command at ;, &&, ||, |, &, newlines and subshells, but not inside quotes."""
    parts, buf, quote, i = [], [], None, 0
    while i < len(cmd):
        ch = cmd[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            elif ch == "\\" and quote == '"' and i + 1 < len(cmd):
                buf.append(cmd[i + 1])
                i += 1
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "\\" and i + 1 < len(cmd):
            buf += [ch, cmd[i + 1]]
            i += 1
        else:
            op = next((o for o in OPERATORS if cmd.startswith(o, i)), None)
            if op:
                parts.append("".join(buf))
                buf = []
                i += len(op)
                continue
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return [p for p in parts if p.strip()]


ENV_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
TRAIN_SCRIPT = re.compile(r"(train|finetune|fine_tune|fit|extract|embed|eval|pretrain|infer)\w*\.py$", re.I)
PYTHON = re.compile(r"^python(\d+(\.\d+)?)?$")
LAUNCH_MODULES = {"torch.distributed.run", "torch.distributed.launch", "accelerate.commands.launch", "deepspeed"}
HELP = {"--help", "-h", "--version", "-V", "--usage"}
WRAPPERS = {"nohup", "time", "nice", "exec", "env", "command", "sudo", "stdbuf", "caffeinate"}
RUNNERS = {("uv", "run"), ("poetry", "run"), ("pipenv", "run"), ("pixi", "run")}
PROGRAMS = {"sbatch", "torchrun", "deepspeed", "accelerate", "bash", "sh", "zsh", "uv", "conda", "mamba",
            "micromamba", "poetry", "pipenv", "pixi", "timeout", "singularity", "apptainer"}
SSH_VALUE_OPTS = {"-i", "-p", "-l", "-o", "-F", "-J", "-L", "-R", "-D", "-b", "-c", "-E", "-m", "-S", "-W", "-w"}


def _tokens(segment: str) -> list[str]:
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _strip_prefix(tok: list[str]) -> list[str]:
    """Drop env assignments, wrappers like nohup/time, `uv run`, `conda run -n env` and `timeout 600`."""
    while tok:
        if ENV_ASSIGN.match(tok[0]) or tok[0] in WRAPPERS:
            tok = tok[1:]
        elif tuple(tok[:2]) in RUNNERS:
            tok = tok[2:]
        elif tok[:2] in (["conda", "run"], ["mamba", "run"], ["micromamba", "run"]):
            tok = tok[2:]
            while tok and tok[0].startswith("-"):
                tok = tok[2:] if tok[0] in ("-n", "--name", "-p", "--prefix") else tok[1:]
        elif tok[0] == "timeout":
            tok = tok[1:]
            while tok and tok[0].startswith("-"):
                tok = tok[1:]
            tok = tok[1:]  # the duration
        else:
            break
    return tok


def _python_launch(args: list[str]) -> bool:
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-m":
            return i + 1 < len(args) and args[i + 1] in LAUNCH_MODULES
        if a in ("-c",):
            return False
        if a.startswith("-"):
            i += 2 if a in ("-X", "-W") else 1
            continue
        return bool(TRAIN_SCRIPT.search(Path(a).name))
    return False


def _is_program(word: str) -> bool:
    name = Path(word).name
    return bool(PYTHON.match(name)) or name in PROGRAMS or name in WRAPPERS


def is_launch(segment: str, depth: int = 0) -> bool:
    tok = _strip_prefix(_tokens(segment))
    if not tok or depth > 2:
        return False
    prog, args = Path(tok[0]).name, tok[1:]
    if prog in ("sbatch", "torchrun", "deepspeed"):
        return bool(args) and not (set(args) & HELP)
    if prog == "accelerate":
        return args[:1] == ["launch"] and not (set(args) & HELP)
    if prog == "srun":  # `srun -n 4 python train.py`: the wrapped command starts at the first program word
        start = next((i for i, a in enumerate(args) if _is_program(a)), None)
        return start is not None and is_launch(" ".join(shlex.quote(a) for a in args[start:]), depth + 1)
    if prog == "ssh":  # `ssh login 'cd proj && sbatch train.sbatch'`: check the remote command
        i = 0
        while i < len(args) and args[i].startswith("-"):
            i += 2 if args[i] in SSH_VALUE_OPTS else 1
        remote = " ".join(args[i + 1:])
        return any(is_launch(part, depth + 1) for part in split_segments(remote))
    if PYTHON.match(prog):
        return _python_launch(args)
    if prog in ("bash", "sh", "zsh"):
        flags = [a for a in args if a.startswith("-")]
        if any(f.startswith("-") and not f.startswith("--") and "c" in f for f in flags):  # bash -c / -lc "cmd"
            inner = next((a for a in args if not a.startswith("-")), "")
            return any(is_launch(part, depth + 1) for part in split_segments(inner))
        script = next((a for a in args if not a.startswith("-")), "")
        return script.endswith((".sbatch", ".slurm"))
    return prog.endswith((".sbatch", ".slurm"))


def launches_job(cmd: str) -> bool:
    return any(is_launch(seg) for seg in split_segments(cmd))


TARGET = re.compile(r"[\w./~-]+\.(?:py|sh|sbatch|slurm)\b")
MODE = re.compile(r"^(?:launch_guard|hook_mode):\s*(\w+)", re.M)


def find_root(start: Path) -> Path | None:
    for d in [start, *start.parents]:
        if (d / "preflight.yaml").is_file() or (d / ".preflight").is_dir():
            return d
    return None


def latest_fresh(target: Path, root: Path, kind: str) -> dict | None:
    """Newest record of `kind` (estimates, diagnoses) for this file made after the file was last changed."""
    d = root / ".preflight" / kind
    if not d.is_dir():
        return None
    mtime = target.stat().st_mtime
    best = None
    for f in d.glob("*.json"):
        try:
            rec = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if str(target) in rec.get("keys", []) and rec.get("created_at", 0) >= mtime:
            if best is None or rec["created_at"] > best["created_at"]:
                best = rec
    return best


def has_fresh_estimate(target: Path, root: Path) -> bool:
    return latest_fresh(target, root, "estimates") is not None


def open_failure_risks(targets: list[Path], root: Path) -> list[str] | None:
    """None when no target has a fresh estimate; else the failure risks the latest check still shows."""
    risks, any_estimate = [], False
    for t in targets:
        est = latest_fresh(t, root, "estimates")
        if not est:
            continue
        any_estimate = True
        risks += est.get("failure_risks") or []
        diag = latest_fresh(t, root, "diagnoses")
        if diag and diag["created_at"] >= est["created_at"]:
            risks += diag.get("failure_risks") or []
    return list(dict.fromkeys(risks)) if any_estimate else None


JOB_NAME = re.compile(r"^#SBATCH\s+(?:--job-name[= ]|-J\s*)(\S+)", re.M)


def previous_runs(targets: list[Path]) -> str:
    """'This job (name) was submitted N times in the last 30 days; M failed.' when Slurm accounting is reachable."""
    import shutil
    import subprocess
    sb = next((t for t in targets if t.suffix in (".sbatch", ".slurm", ".sh")), None)
    if not sb or not shutil.which("sacct"):
        return ""
    names = JOB_NAME.findall(sb.read_text(errors="replace"))
    if not names:
        return ""
    name = names[-1]
    try:
        out = subprocess.run(["sacct", "--name", name, "-S", "now-30days", "--parsable2", "--noheader", "-o",
                              "JobID,JobName,State"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    states = [row[2].split()[0] for line in out.splitlines() if len(row := line.split("|")) >= 3
              and "." not in row[0] and row[1] == name]
    if not states:
        return ""
    failed = sum(s.startswith(("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")) for s in states)
    return f" This job ({name}) was submitted {len(states)} times in the last 30 days; {failed} failed."


def hook_mode(root: Path | None) -> str:
    if root:
        for study in (root / "preflight.yaml", root / ".preflight" / "study.yaml"):
            if study.is_file() and (m := MODE.search(study.read_text())):
                return m.group(1)
    return "warn"


def decide(data: dict) -> dict | None:
    if data.get("tool_name") != "Bash":
        return None
    cmd = data.get("tool_input", {}).get("command", "")
    if "PREFLIGHT_SKIP=1" in cmd or "PREFLIGHT_SUBSET" in cmd or not launches_job(cmd):
        return None

    cwd = Path(data.get("cwd") or ".")
    targets = [p.resolve() for t in TARGET.findall(cmd) if (p := (cwd / Path(t).expanduser())).is_file()]
    root = next((r for t in targets if (r := find_root(t.parent))), None) or find_root(cwd.resolve())
    risks = open_failure_risks(targets, root) if root else None
    if risks == []:
        return None  # checked after the last edit, and the check found nothing that would make the job fail

    mode = hook_mode(root)
    names = ", ".join(t.name for t in targets) or "this job"
    if risks:
        reason = (f"Preflight: the latest check of {names} still shows failure risks: {'; '.join(risks)}. Fix them "
                  "and re-run the estimate, or prefix the command with PREFLIGHT_SKIP=1 to launch anyway.")
    else:
        reason = (f"Preflight: no up-to-date estimate for {names}. Run /preflight:preflight (profile_run + "
                  "estimate_job) before launching, or prefix the command with PREFLIGHT_SKIP=1 to launch anyway.")
    reason += previous_runs(targets)
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny" if mode == "block" else "ask",
            "permissionDecisionReason": reason,
        }
    }


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        return
    out = decide(data)
    if out:
        print(json.dumps(out))


if __name__ == "__main__":
    main()
