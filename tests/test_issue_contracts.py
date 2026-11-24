import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "issue_agent"))

from contracts import ClassificationResult, DiagnosisResult, TaskContext, WorkflowResult, read_report
from workflow import handle_issue
from repair import check, repair_outcome, repair_request
from project_settings import ProjectConfig
from contracts import RepairRequest


def test_classification_and_diagnosis_validation():
    classification = ClassificationResult.from_dict({"type": "bug", "reason": "traceback", "missing_information": ["config"]})
    assert classification.category == "bug" and classification.missing_information == ["config"]
    for data in [{"type": "other", "reason": "x"}, {"type": "bug", "reason": " "}, {"type": "bug", "reason": "x", "confidence": True}]:
        try:
            ClassificationResult.from_dict(data)
        except ValueError:
            pass
        else:
            raise AssertionError(data)
    valid = DiagnosisResult.from_text('analysis\nDIAGNOSIS_RESULT: {"status":"reproduction_candidate","evidence":"file.py", "reproduction_steps":["infer"]}')
    assert valid.parse_status == "valid" and valid.reproduction_steps == ["infer"]
    invalid = DiagnosisResult.from_text('DIAGNOSIS_RESULT: {"status":"confirmed_repo_bug","evidence":[] }')
    assert invalid.parse_status == "invalid" and invalid.diagnosis_status == "unconfirmed"


def test_needs_info_and_classify_only_artifacts(tmp_path):
    issue = {"title": "inference fails", "body": "IndexError", "url": "https://github.com/likyoo/open-cd/issues/106"}
    context = TaskContext.create(issue, 106, "likyoo/open-cd", tmp_path, tmp_path)
    classification = {"type": "needs_info", "reason": "missing reproduction", "missing_information": ["完整推理命令", "所用配置路径"]}
    result = handle_issue(context, classification)
    report = read_report(context.artifact_root / "workflow.result.json")
    assert result.reply and "完整推理命令" in result.reply.body
    assert report["context"]["task_id"] == "github:likyoo/open-cd:106"
    assert report["reply"]["published"] is False
    assert Path(report["reply"]["draft_path"]).read_text(encoding="utf-8") == result.reply.body
    other = TaskContext.create(issue, 106, "likyoo/open-cd", tmp_path, tmp_path)
    only = handle_issue(other, {"type": "bug", "reason": "reported failure"}, classify_only=True)
    assert only.outcome == "classified" and only.reply is None
    assert context.task_id == other.task_id and context.run_id != other.run_id


def test_failure_and_legacy_report_roundtrip(tmp_path):
    context = TaskContext.create({"title": "x"}, 1, "a/b", tmp_path, tmp_path)
    result = WorkflowResult(context)
    result.save()
    assert read_report(context.artifact_root / "workflow.result.json")["schema_version"] == "1.0"
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"status": "verified", "before": {"returncode": 1}, "after": {"returncode": 0}}), encoding="utf-8")
    assert read_report(legacy)["schema_version"] == "legacy"
    legacy.write_text('{"schema_version":"99"}', encoding="utf-8")
    try:
        read_report(legacy)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown schema accepted")


def test_real_execution_pass_reproduction_and_timeout(tmp_path):
    project = ProjectConfig("a/b", tmp_path, Path(sys.executable))
    script = tmp_path / "check.py"
    script.write_text("print('REPRODUCED_REPO_BUG')\nraise SystemExit(1)", encoding="utf-8")
    before = check(tmp_path, script, project)
    assert before["returncode"] == 1 and "REPRODUCED_REPO_BUG" in before["output"]
    script.write_text("print('normal path passed')", encoding="utf-8")
    assert check(tmp_path, script, project)["returncode"] == 0
    script.write_text("import time\ntime.sleep(5)", encoding="utf-8")
    timeout = check(tmp_path, script, project, timeout=0.1)
    assert timeout["outcome"] == "timeout" and timeout["returncode"] is None and timeout["error_type"] == "TimeoutExpired"


def test_delivery_requires_frozen_script_and_patch(tmp_path):
    import hashlib

    script, patch, report = tmp_path / "check.py", tmp_path / "fix.patch", tmp_path / "result.json"
    script.write_text("print('checks')", encoding="utf-8")
    patch.write_text("candidate diff", encoding="utf-8")
    report.write_text(json.dumps({"status": "verified", "base": "abc", "patch": str(patch),
                                 "check_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                                 "before": {"returncode": 1, "output": "REPRODUCED_REPO_BUG"},
                                 "after": {"returncode": 0}}), encoding="utf-8")
    assert repair_outcome(report).delivery_status == "ready_for_review"
    script.write_text("changed", encoding="utf-8")
    assert repair_outcome(report).delivery_status == "not_deliverable"
    patch.unlink()
    assert repair_outcome(report).patch_path == str(patch) and "patch_delivery" in repair_outcome(report).validation.failed_checks


def test_failures_are_saved_without_success_reply(tmp_path):
    context = TaskContext.create({"title": "specific issue"}, 1, "a/b", tmp_path, tmp_path)
    try:
        handle_issue(context, {"type": "needs_info", "reason": "missing inputs"})
    except ValueError:
        report = read_report(context.artifact_root / "workflow.result.json")
        assert report["outcome"] == "failed" and report["reply"]["requires_review"]
        assert report["error"]["type"] == "ValueError"
    else:
        raise AssertionError("generic NEEDS_INFO accepted")
    classified = ClassificationResult.from_dict({"type": "bug", "reason": "reported"})
    invalid = DiagnosisResult.from_text("no marker")
    try:
        repair_request(RepairRequest(context, classified, invalid))
    except ValueError:
        assert not (context.artifact_root / "repair").exists()
    else:
        raise AssertionError("invalid diagnosis reached repair")


def test_legacy_trace_and_question_reply(tmp_path):
    from mini_runner import StageResult
    from contracts import ReplyRequest, save_reply

    path = tmp_path / "trace.json"
    trace = {"info": {"exit_status": "Submitted", "submission": ""},
             "messages": [{"role": "assistant", "content": "details<final_reply>answer</final_reply>"}, {"role": "exit", "content": ""}]}
    stage = StageResult.from_trace(path, trace)
    assert stage.final_text.endswith("</final_reply>") and stage.exit_status == "Submitted"
    stage.save_reply("answer")
    context = TaskContext.create({"title": "question"}, 1, "a/b", tmp_path, tmp_path)
    reply = save_reply(ReplyRequest(context, ClassificationResult.from_dict({"type": "question", "reason": "usage"})), "answer", str(path))
    assert read_report(path)["final_reply"] == reply.body and reply.basis_refs == (str(path),)


def test_repair_preflight_failure_is_structured(tmp_path):
    context = TaskContext.create({"title": "bug"}, 1, "a/b", tmp_path / "missing-repo", tmp_path)
    classified = ClassificationResult.from_dict({"type": "bug", "reason": "failure reported"})
    diagnosis = DiagnosisResult.from_text('DIAGNOSIS_RESULT: {"status":"reproduction_candidate","evidence":"repro plan"}')
    project = ProjectConfig("a/b", context.source_root, tmp_path / "missing-python.exe")
    result = repair_request(RepairRequest(context, classified, diagnosis), project=project)
    report = read_report(Path(result.report_path))
    assert result.status == "failed" and result.delivery_status == "not_deliverable"
    assert report["error_type"] == "ValueError" and report["request"]["classification"]["reason"] == "failure reported"
    assert report["outcome"]["validation"]["regression_passed"] is False


def test_feature_draft_contains_issue_context(tmp_path):
    context = TaskContext.create({"title": "Add method X"}, 2, "a/b", tmp_path, tmp_path)
    result = handle_issue(context, {"type": "feature_request", "reason": "requires feasibility review"})
    assert result.outcome == "awaiting_review" and "Add method X" in result.reply.body
    assert "requires feasibility review" in result.reply.body and not result.reply.published
