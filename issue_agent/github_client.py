"""获取 GitHub Issue 的标题、正文和链接，不会把 Pull Request 当作 Issue。"""

import json
from urllib.request import Request, urlopen

def fetch_issue(repo, number):
    url = f"https://api.github.com/repos/{repo}/issues/{number}"

    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "my-issue-agent",
        },
    )

    with urlopen(request, timeout=30) as response:# with urlopen 向github发出读取请求
        issue = json.load(response)

    if "pull_request" in issue:
        raise ValueError("这个编号对应的是 Pull Request，不是 Issue")

    comments = []
    if issue.get("comments", 0):
        page = 1
        while True:
            request = Request(
                f"{url}/comments?per_page=100&page={page}",
                headers={"Accept": "application/vnd.github+json", "User-Agent": "my-issue-agent"},
            )
            with urlopen(request, timeout=30) as response:
                batch = json.load(response)
            comments.extend({
                "author": comment["user"]["login"],
                "author_association": comment["author_association"],
                "body": comment.get("body") or "",
                "url": comment["html_url"],
                "created_at": comment["created_at"],
            } for comment in batch)
            if len(batch) < 100:
                break
            page += 1

    return {
        "state": issue["state"],
        "author": issue["user"]["login"],
        "comments": comments,
        "title": issue["title"],
        "body": issue.get("body") or "",
        "url": issue["html_url"],
    }
