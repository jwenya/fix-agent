"""诊断 bug 类 Issue，解析结论，并将已确认的仓库缺陷交给独立副本修复流程。"""

import sys
from pathlib import Path

from prompt_loader import load_prompt
from project_settings import ProjectConfig, load_project_config

from terminal_ui import analysis, event, show_reply

from mini_runner import run_readonly_task
from repair import RepairResult, repair_issue, repair_request
from contracts import ClassificationResult, DiagnosisResult, RepairRequest, ReplyRequest, TaskContext, WorkflowResult, save_reply


DIAGNOSIS_LABELS = {
    "confirmed_repo_bug": "已确认仓库缺陷",
    "reproduction_candidate": "可尝试复现",
    "environment_or_usage": "环境或用法问题",
    "unconfirmed": "待确认",
}


def diagnose_issue(issue: dict, number: int, *, project: ProjectConfig | None = None,
                   context: TaskContext | None = None, classification: ClassificationResult | None = None,
                   workflow_result: WorkflowResult | None = None, **options: bool) -> DiagnosisResult:
    project = project or load_project_config()
    stage = run_readonly_task(
        issue,
        number,
        "diagnosis",
        load_prompt("diagnose"),
        project=project,
        context=context,
        classification=classification,
        **options,
    )

    final = stage.final_text
    diagnosis = DiagnosisResult.from_text(final, str(stage.trajectory_path))
    if diagnosis.parse_status == "invalid":
        stage = run_readonly_task(issue, number, "diagnosis-retry",
                                  load_prompt("diagnose") + "\n上一轮结果格式无效，请严格输出规定 JSON 末行。",
                                  project=project, context=context, classification=classification, **options)
        final = stage.final_text
        diagnosis = DiagnosisResult.from_text(final, str(stage.trajectory_path))
    if workflow_result:
        workflow_result.diagnosis = diagnosis
        workflow_result.save()
    status, evidence = diagnosis.diagnosis_status, diagnosis.evidence
    event("定位", DIAGNOSIS_LABELS[status])
    internal = final.rsplit("DIAGNOSIS_RESULT:", 1)[0]
    details, tag, public = internal.rpartition("<final_reply>")
    reply, closing, _ = public.partition("</final_reply>")
    analysis(details if tag and closing else internal or evidence)
    event("诊断轨迹", stage.trajectory_path)
    reply = reply.strip() if closing and reply.strip() else "感谢反馈。目前还无法确认故障原因，请补充配置和完整报错。"
    if diagnosis.parse_status == "invalid":
        reply = "感谢反馈。本轮诊断结果格式校验未通过，尚不能确认故障原因，请维护者检查运行记录。"
    if status in {"confirmed_repo_bug", "reproduction_candidate"}:
        try:
            if context and classification:
                outcome = repair_request(RepairRequest(context, classification, diagnosis), project=project)
                if workflow_result:
                    workflow_result.repair = outcome
                    workflow_result.save()
                status = "failed" if outcome.status == "verified" and outcome.delivery_status != "ready_for_review" else outcome.status
                result = RepairResult(status, Path(outcome.report_path), Path(outcome.patch_path) if outcome.patch_path else None)
            else:
                result = repair_issue(issue, number, evidence, project=project)
        except Exception:
            reply = "感谢反馈。本轮验证未能完成，问题仍需进一步检查。"
            stage.save_reply(reply)
            show_reply(reply)
            raise
        reply = {
            "verified": "感谢反馈。我们已复现该问题，候选修复已通过本地回归检查。",
            "verification_failed": "感谢反馈。我们已复现该问题，候选修复还未通过回归检查。",
            "no_patch": "感谢反馈。我们已复现该问题，修后检查通过，但本轮没有生成可交付的补丁，仍需进一步核查。",
            "unconfirmed": "感谢反馈。本轮未能确认故障，请补充实际使用的配置和完整报错。",
            "failed": "感谢反馈。本轮执行或补丁交付失败，尚不能提供已验收修复，请维护者查看失败记录。",
        }[result.status]
        event("结果", "回归脚本通过，待人工审核" if result.status == "verified" else result.status,
              style="green" if result.status == "verified" else "yellow")
        event("验证记录", result.report_path)
        patch = result.patch
        if patch:
            event("补丁", patch, style="green")
            event("补丁内容", patch.read_text(encoding="utf-8", errors="replace").rstrip(), style="green")
        if sys.stdin.isatty():
            while choice := input(("[d] 查看补丁  " if patch else "") + "[l] 查看验证日志  [Enter] 退出 > ").strip():
                if choice == "d" and patch:
                    event("补丁内容", patch.read_text(encoding="utf-8", errors="replace").rstrip(), style="green")
                elif choice == "l":
                    print(result.report_path.read_text(encoding="utf-8"))
    else:
        print("修复入口：暂不进入修复，请按诊断建议处理。")

    stage.save_reply(reply)
    show_reply(reply)
    if workflow_result and context and classification:
        workflow_result.reply = save_reply(ReplyRequest(context, classification, diagnosis, workflow_result.repair),
                                           reply, str(stage.trajectory_path),
                                           *([workflow_result.repair.report_path] if workflow_result.repair else []))
        workflow_result.outcome = "failed" if diagnosis.parse_status == "invalid" or (
            workflow_result.repair and workflow_result.repair.status in {"failed", "verification_failed"}
        ) else "awaiting_review"
        workflow_result.save()
    return diagnosis


def read_diagnosis(final: str) -> tuple[str, str]:
    """Parse the structured result on the last line of the submitted message."""
    result = DiagnosisResult.from_text(final)
    return result.diagnosis_status, result.evidence
