"""Presentation for the Issue Agent terminal."""
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

console = Console(highlight=False)


def header(number: int, title: str, url: str) -> None:
    console.print(Panel(Text(f"{title}\n{url}"), title=f"OPEN-CD  /  #{number}",
                        title_align="left", border_style="bright_cyan", padding=(1, 2)))


def event(stage: str, message: object, *, style: str = "cyan") -> None:
    console.print(Panel(Text(str(message)), title=stage, title_align="left",
                        border_style=style, padding=(0, 1)))


def analysis(body: str) -> None:
    if body.strip():
        console.print(Panel(Markdown(body.strip()), title="内部分析 · 供维护方查阅",
                            title_align="left", border_style="cyan", padding=(0, 1)))


def show_reply(body: str) -> None:
    console.print(Panel(Text(body), title="可供回复", subtitle="未发布",
                        title_align="left", border_style="green", padding=(0, 1)))
