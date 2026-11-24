"""Run the FDC paper screening pilot in the Issue Agent terminal style."""
from pathlib import Path
from tempfile import mkdtemp

from issue_agent.terminal_ui import analysis, event
from research_agent.relevance import LABEL, REFERENCE, run


def main() -> None:
    batch = Path(__file__).resolve().parent / "research_records" / "04c719c97e9c4959805a13120bf91317"
    paper_id = "2608.21754"
    event("OPEN-CD  /  FDC", f"正在判读论文 https://arxiv.org/abs/{paper_id}", style="bright_cyan")
    output = Path(mkdtemp(prefix="fdc-test-", dir=batch))
    row, = run(batch / "candidates.json", output, [paper_id], workers=1, export_html=False)
    result = row["assessment"]
    event("论文方法", f"{row['title']}\n\n{result['contribution']}")
    analysis(f"**对 Open-CD 的研究价值**\n\n{result['research_value']}\n\n"
             f"**如何验证**\n\n{result['check']}\n\n**待核查**\n\n{result['question']}")
    event("论文原文", "\n\n".join(result["evidence"]))
    event("本地仓库参照", REFERENCE.get(result["reference"], "暂无匹配参照"))
    event(f"判读结果 · {LABEL[result['decision']]}", result["reason"], style="green")


if __name__ == "__main__":
    main()
