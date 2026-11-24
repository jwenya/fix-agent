"""处理 question 类 Issue：读取本地代码，保存内部分析和简短的中文回复。"""

from prompt_loader import load_prompt
from project_settings import ProjectConfig, load_project_config

from mini_runner import run_readonly_task
from terminal_ui import analysis, show_reply
from contracts import ClassificationResult, ReplyRequest, ReplyResult, TaskContext, save_reply


def answer_issue(issue: dict, number: int, *, project: ProjectConfig | None = None,
                 context: TaskContext | None = None, classification: ClassificationResult | None = None,
                 **options: bool) -> ReplyResult | None:
    project = project or load_project_config()
    stage = run_readonly_task(
        issue,
        number,
        "question",
        load_prompt("question"),
        project=project,
        context=context,
        classification=classification,
        **options,
    )

    final = stage.final_text
    internal, _, public = final.rpartition("<final_reply>")
    analysis(internal if public else final)
    body = public.partition("</final_reply>")
    if "<final_reply>" not in final or not body[1] or not body[0].strip():
        raise ValueError(f"Mini 未提交可回复正文，查看 {stage.trajectory_path}")
    reply = body[0].strip()
    stage.save_reply(reply)
    show_reply(reply)
    if context and classification:
        return save_reply(ReplyRequest(context, classification), reply, str(stage.trajectory_path))
    return None
