"""Workflow owns aggregation; existing modules retain analysis and repair behavior."""

from dataclasses import replace

from contracts import ClassificationResult, ReplyRequest, TaskContext, WorkflowResult, save_reply


def handle_issue(context: TaskContext, classification: dict | ClassificationResult, *, classify_only: bool = False,
                 discussion: dict | None = None, **options) -> WorkflowResult:
    result = WorkflowResult(context, discussion=discussion)
    result.save()
    try:
        classified = classification if isinstance(classification, ClassificationResult) else ClassificationResult.from_dict(classification)
        result.classification = classified
        result.context = replace(context, stage="classified")
        result.save()
        if classify_only:
            result.outcome = "classified"
        elif classified.category == "question":
            from question import answer_issue

            result.context = replace(context, stage="analysis")
            result.save()
            result.reply = answer_issue(context.issue, context.issue_number, context=result.context, classification=classified, **options)
            result.outcome = "awaiting_review"
        elif classified.category == "bug":
            from bug import diagnose_issue

            result.context = replace(context, stage="diagnosis")
            result.save()
            diagnose_issue(context.issue, context.issue_number, context=result.context, classification=classified,
                           workflow_result=result, **options)
        else:
            if classified.category == "needs_info":
                if not classified.missing_information:
                    raise ValueError("NEEDS_INFO must identify issue-specific missing_information")
                body = "感谢反馈。为核查“" + str(context.issue.get("title", "该问题")) + "”，请补充：\n" + "\n".join(
                    f"- {item}" for item in classified.missing_information)
            else:
                body = classified.suggested_reply or f"感谢建议。关于“{context.issue.get('title', '')}”，当前评估：{classified.reason}。该需求尚未实施，待维护者审核。"
            result.reply = save_reply(ReplyRequest(context, classified), body, "classification")
            result.outcome = "awaiting_review"
        result.context = replace(result.context, stage="classified" if classify_only else "review")
        result.save()
        return result
    except Exception as error:
        result.outcome = "failed"
        result.error = {"type": type(error).__name__, "message": str(error)}
        if result.classification and result.reply is None:
            result.reply = save_reply(ReplyRequest(context, result.classification, result.diagnosis, result.repair),
                                      "感谢反馈。本轮处理未能完成，问题仍需维护者进一步检查。", "workflow.error")
        result.save()
        raise
