"""在独立 Git 副本中复现、修复并验证缺陷，保存补丁和各阶段结果。"""

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from prompt_loader import load_prompt
from project_settings import ProjectConfig, load_project_config

from terminal_ui import event

from mini_runner import StageResult, verification_env, verification_python
from dataclasses import asdict, replace
from contracts import ExecutionRequest, ExecutionResult, RepairOutcome, RepairRequest, ValidationResult, read_report, write_report

RECORDS = Path(__file__).resolve().parent / "records"


@dataclass
class RepairResult:
    status: str
    report_path: Path
    patch: Path | None = None


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "--no-pager", "-C", str(repo), *args], text=True, encoding="utf-8"
    ).strip()


def submitted_script(content: str) -> str:
    scripts = re.findall(r"(?ms)^```python[ \t]*\n(.*?)^```[ \t]*$", content)
    if scripts and scripts[-1].strip():
        return scripts[-1]
    return ""


def stage(repo: Path, output: Path, task: dict, instructions: str, *, deliver_check: bool = False, project: ProjectConfig | None = None) -> str:
    template = load_prompt("repair-stage", instructions=instructions, deliver_check=deliver_check)
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models import get_model

    class CheckAuthorEnvironment(LocalEnvironment):
        def execute(self, action: dict) -> dict:
            command = action.get("command", "").strip()
            if command in {"git ls-files", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}:
                return super().execute(action)
            if re.fullmatch(r'git show HEAD:[a-zA-Z0-9_./-]+(?: [|] findstr /[Nn] "[a-zA-Z0-9_ .-]+")?', command):
                return super().execute(action)
            return {"returncode": 1, "output": "", "exception_info": "Use git show HEAD:<path> or git ls-files. Deliver the full Python block and submit."}

    class CheckAuthorAgent(DefaultAgent):
        def execute_actions(self, message: dict) -> list[dict]:
            actions = message.get("extra", {}).get("actions", [])
            if any(a.get("command", "").strip() == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" for a in actions):
                code = submitted_script(message.get("content") or "")
                if not code:
                    outputs = [{"returncode": 1, "output": "", "exception_info":
                                "Submission rejected: include the entire script in a fenced python block in the same message as the completion call."}
                               for _ in actions]
                    return self.add_messages(*self.model.format_observation_messages(
                        message, outputs, self.get_template_vars()
                    ))
            return super().execute_actions(message)

    config = get_config_from_spec("mini.yaml")
    agent_type = CheckAuthorAgent if deliver_check else DefaultAgent
    agent = agent_type(
        get_model(config=config.get("model", {})),
        (CheckAuthorEnvironment if deliver_check else LocalEnvironment)(cwd=str(repo), env=verification_env(project) | {"GIT_PAGER": "cat"}),
        **(config.get("agent", {}) | {
            "instance_template": template,
            "step_limit": 90 if deliver_check else 60, "cost_limit": 2,
            "wall_time_limit_seconds": 480, "output_path": output,
        }),
    )
    phase = {"reproduce": "复现", "reproduce-retry": "重试复现"}.get(output.name.split(".")[0], "修复")
    event(phase, "正在准备检查脚本" if deliver_check else "正在克隆副本中修改代码")
    agent.run(json.dumps(task, ensure_ascii=False, default=str))
    result = StageResult.from_trace(output, agent.serialize())
    status = result.exit_status
    write_report(output.with_suffix(".execution.json"), {"schema_version": "1.0",
                 "request": asdict(ExecutionRequest(task.get("task_id", "legacy"), output.stem,
                    "author_check" if deliver_check else "repair", repo, task.get("base_commit"),
                    "git_readonly" if deliver_check else "legacy_local_environment", 480)),
                 "result": asdict(ExecutionResult(output.stem, status, log_path=str(output)))})
    if not deliver_check and status in {"LimitsExceeded", "TimeExceeded"}:
        print(f"Mini {output.stem}: {status}; running outer verification.", flush=True)
        return ""
    if status != "Submitted":
        raise ValueError(f"Mini 阶段 {output.stem} 未完成（{status}），查看 {output}")
    if deliver_check:
        code = submitted_script(result.final_text or "")
        if not code:
            raise ValueError(f"Mini 阶段 {output.stem} 未提交检查脚本，查看 {output}")
        compile(code, str(task["check_script"]), "exec")
        return code
    return ""


def check(repo: Path, script: Path, project: ProjectConfig | None = None, *, timeout: float = 120) -> dict:
    started = time.monotonic()
    try:
        result = subprocess.run(
            [str(verification_python(project)), "-B", str(script)], cwd=repo,
            env=os.environ | verification_env(project) | {"PYTHONPATH": str(repo), "PYTHONIOENCODING": "utf-8"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        return asdict(ExecutionResult(script.stem, "finished", result.returncode, result.stdout,
                                     duration_seconds=time.monotonic() - started))
    except (subprocess.TimeoutExpired, OSError, ValueError) as error:
        output = getattr(error, "output", "") or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return asdict(ExecutionResult(script.stem, "timeout" if isinstance(error, subprocess.TimeoutExpired) else "failed",
                                     output=output + "\n" + str(error), error_type=type(error).__name__,
                                     duration_seconds=time.monotonic() - started))


def repair_issue(issue: dict, number: int, evidence: str, source: Path | None = None, *, project: ProjectConfig | None = None,
                 request: RepairRequest | None = None) -> RepairResult:
    project = project or load_project_config()
    python = verification_python(project)
    source = (source or project.source_root).resolve()
    if git(source, "status", "--porcelain"):
        raise ValueError("目标仓库存在未提交修改，请先处理后再修复。")
    base = git(source, "rev-parse", "HEAD")
    if request and request.context.base_commit and request.context.base_commit != base:
        raise ValueError("Source commit changed since diagnosis; diagnose the new version before repair")
    run = request.context.artifact_root / "repair" if request else RECORDS / f"repair-{number}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    run.mkdir(parents=True)
    repo, script = run / "repo", run / "check.py"
    report_path = run / "result.json"
    report = {"issue": issue, "source": str(source), "base": base, "verification_python": str(python), "status": "preparing"}
    if request:
        request = replace(request, context=replace(request.context, base_commit=base, workspace=repo))
        report |= {"schema_version": "1.0", "request": asdict(request)}
    def save() -> None:
        write_report(report_path, report)
    save()
    try:
        event("准备", "创建独立的仓库副本")
        subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", "--", str(source), str(repo)], check=True)
        git(repo, "switch", "-c", f"issue-{number}-repair")
        # 保留本地副本，避免误用原仓库远程地址发布。
        git(repo, "remote", "remove", "origin")
        task = {"issue": issue, "diagnosis": evidence, "check_script": str(script), "source_root": str(repo), "verification_python": str(python)}
        if request:
            task |= {"task_id": request.context.task_id, "base_commit": base,
                     "repair_request": asdict(request)}
        code = stage(repo, run / "reproduce.traj.json", task,
              load_prompt("reproduce"),
              deliver_check=True, project=project)
        if git(repo, "status", "--porcelain") or git(repo, "rev-parse", "HEAD") != base:
            raise ValueError("复现阶段改变了仓库，停止修复。")
        script.write_text(code, encoding="utf-8")
        frozen = script.read_bytes()
        report["check_sha256"] = hashlib.sha256(frozen).hexdigest()
        report["before"] = check(repo, script, project)
        if report["before"].get("error_type"):
            raise RuntimeError(report["before"]["output"])
        if report["before"]["returncode"] != 0 and (
            report["before"]["returncode"] != 1 or "REPRODUCED_REPO_BUG" not in report["before"]["output"]
        ):
            code = stage(repo, run / "reproduce-retry.traj.json", task | {"check_result": report["before"], "previous_script": code},
                  load_prompt("reproduce-retry"),
                  deliver_check=True, project=project)
            if git(repo, "status", "--porcelain") or git(repo, "rev-parse", "HEAD") != base:
                raise ValueError("检查修正阶段改变了仓库。")
            script.write_text(code, encoding="utf-8")
            frozen = script.read_bytes()
            report["check_sha256"] = hashlib.sha256(frozen).hexdigest()
            report["before"] = check(repo, script, project)
            if report["before"].get("error_type"):
                raise RuntimeError(report["before"]["output"])
        if report["before"]["returncode"] != 1 or "REPRODUCED_REPO_BUG" not in report["before"]["output"]:
            report["status"] = "unconfirmed"
            save()
            return RepairResult(report["status"], report_path)
        event("修复前检查", f"诊断线索：{evidence}\n退出码：{report['before']['returncode']}\n脚本实际输出：\n{report['before']['output'].rstrip()}", style="yellow")
        report["status"] = "reproduced"
        save()
        for attempt in range(1, 3):
            stage(repo, run / f"fix-{attempt}.traj.json",
                  task | {"previous_check": report.get("after", report["before"])},
                  load_prompt("repair"), project=project)
            if script.read_bytes() != frozen or git(repo, "rev-parse", "HEAD") != base:
                raise ValueError("检查脚本或基线提交被改变，停止验收。")
            event("验证", "运行同一份检查脚本")
            report["after"] = check(repo, script, project)
            if report["after"].get("error_type"):
                raise RuntimeError(report["after"]["output"])
            report["attempts"] = attempt
            save()
            if report["after"]["returncode"] == 0:
                break
        if report["after"]["returncode"] != 0:
            report["status"] = "verification_failed"
            save()
            return RepairResult(report["status"], report_path)
        git(repo, "add", "-N", ".")
        subprocess.run(["git", "--no-pager", "-C", str(repo), "diff", "--check"], check=True)
        patch = subprocess.check_output(["git", "--no-pager", "-C", str(repo), "diff", "--binary", "HEAD"])
        report["changed_files"] = git(repo, "diff", "--name-only", "HEAD").splitlines()
        report["status"] = "verified" if patch else "no_patch"
        patch_path = None
        if patch:
            patch_path = run / "fix.patch"
            patch_path.write_bytes(patch)
            report["patch"] = str(patch_path)
            report["patch_sha256"] = hashlib.sha256(patch).hexdigest()
        report["workspace"] = str(repo)
        save()
        return RepairResult(report["status"], report_path, patch_path)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise


def repair_request(request: RepairRequest, *, project: ProjectConfig | None = None) -> RepairOutcome:
    if request.classification.category != "bug" or request.diagnosis.parse_status != "valid" or request.diagnosis.diagnosis_status not in {
        "confirmed_repo_bug", "reproduction_candidate"
    }:
        raise ValueError("repair requires a valid bug diagnosis or reproduction candidate")
    path = request.context.artifact_root / "repair" / "result.json"
    try:
        repair_issue(request.context.issue, request.context.issue_number, request.diagnosis.evidence,
                     request.context.source_root, project=project, request=request)
    except Exception as error:
        report = read_report(path) if path.is_file() else {}
        write_report(path, report | {"schema_version": "1.0", "request": report.get("request", asdict(request)), "status": "failed",
                                    "error": str(error), "error_type": type(error).__name__})
    outcome = repair_outcome(path)
    write_report(path, read_report(path) | {"outcome": asdict(outcome)})
    return outcome


def repair_outcome(path: Path) -> RepairOutcome:
    """Read current or legacy evidence without changing the original artifacts."""
    report = read_report(path)
    before, after = report.get("before"), report.get("after")
    reproduced = bool(before and before.get("returncode") == 1 and "REPRODUCED_REPO_BUG" in before.get("output", ""))
    passed = bool(reproduced and after and after.get("returncode") == 0)
    patch = report.get("patch")
    script = path.parent / "check.py"
    frozen = bool(script.is_file() and report.get("check_sha256") and
                  hashlib.sha256(script.read_bytes()).hexdigest() == report["check_sha256"])
    patch_exists = bool(patch and Path(patch).is_file() and Path(patch).stat().st_size)
    patch_hash = hashlib.sha256(Path(patch).read_bytes()).hexdigest() if patch_exists else None
    ready = report["status"] == "verified" and passed and frozen and patch_exists
    if report.get("patch_sha256") and patch_hash != report["patch_sha256"]:
        ready = False
    snapshot = report.get("base")
    if patch_hash:
        snapshot = f"{snapshot}+patch:{patch_hash}"
    validation = ValidationResult("candidate_patch", snapshot, before, after, report.get("check_sha256"),
                                  reproduced=reproduced, regression_passed=passed,
                                  failed_checks=tuple(name for name, ok in [("regression", passed), ("frozen_script", frozen),
                                                     ("patch_delivery", ready)] if not ok))
    outcome = RepairOutcome(report["status"], str(path), patch, validation,
                            "ready_for_review" if ready else "not_deliverable",
                            tuple(report.get("changed_files", [])), report.get("error"),
                            "human_review" if ready else "inspect_logs_and_missing_conditions")
    return outcome
