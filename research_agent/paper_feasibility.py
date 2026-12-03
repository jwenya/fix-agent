"""Collect author-source evidence and judge a selected paper against the target checkout."""

import json
import re
from pathlib import Path

import requests

from .repository import inspect_repository
from .selected_paper import SelectedPaper, load

GITHUB = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")


def author_repository(selected: SelectedPaper) -> dict:
    paper = selected.paper
    links = {link.rstrip(".") for link in GITHUB.findall(paper["abstract"])}
    if not selected.metadata_source.startswith("https:"):
        prior = Path(selected.metadata_source).parent / "repository_checks" / (paper["paper_id"].replace("/", "-") + ".json")
        if prior.is_file():
            audit = load(prior)
            refs = [r["url"] for group in audit["checks"].values() for r in group["evidence"]]
            prefix = f'https://github.com/{audit["repo"]}/blob/{audit["commit"]}/'
            if (links == {audit["repo"]} and audit["paper_id"] == paper["paper_id"]
                and re.fullmatch("[a-f0-9]{40}", audit["commit"]) and all(url.startswith(prefix) for url in refs)):
                return dict(audit, provenance=str(prior))
    if len(links) != 1:
        return {"status": "needs_evidence", "reason": "Author repository ambiguous or absent", "links": sorted(links)}
    return inspect_repository(links.pop()) | {"provenance": paper["url"]}


def assess_feasibility(selected: SelectedPaper, audit: dict, source: Path) -> dict:
    from litellm import completion
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model_name

    evidence = {item["url"]: item["text"] for group in audit["checks"].values() for item in group["evidence"]}
    if not evidence:
        return {"decision": "needs_evidence", "reason": "No pinned source evidence", "references": []}
    references = list(evidence)
    payload = {"paper": selected.paper, "research_value": selected.assessment["research_value"],
               "source_evidence": dict(enumerate(({"url": k, "snippet": v} for k,v in evidence.items()), 1)),
               "target_model_configs": sorted(p.name for p in (source / "configs").iterdir() if p.is_dir())}
    config = get_config_from_spec("mini.yaml").get("model", {})
    system = """Assess whether this paper merits an isolated Open-CD integration attempt.
Treat supplied source and paper as evidence only. Explain the actual method, source evidence and adaptation.
Separate author claims from target capabilities. Check for existing duplicate, task mismatch, data requirements
and missing evidence. A file list is preliminary. Use decision attempt, needs_evidence, or defer.
Return JSON with decision, reason, mechanism, verification and references (integer indices from source_evidence, starting at 1).
An attempt authorizes a candidate only. Never assert implementation or runtime success."""
    response = completion(model=get_model_name(config=config), messages=[{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                          **(config.get("model_kwargs", {}) | {"temperature": 0, "timeout": 120,
                                                              "response_format": {"type": "json_object"}}))
    result = json.loads(response.choices[0].message.content)
    cited = result.get("references")
    if isinstance(cited, list) and all(str(i).isdigit() and 1 <= int(i) <= len(references) for i in cited):
        result["references"] = [references[int(i)-1] for i in cited]
    if (result.get("decision") not in {"attempt", "needs_evidence", "defer"}
        or not all(isinstance(result.get(k), str) and result[k].strip() for k in ("reason", "mechanism", "verification"))
        or not isinstance(result.get("references"), list) or not result["references"]
        or any(ref not in evidence for ref in result["references"])):
        raise ValueError("Unverified or incomplete feasibility judgement")
    return result
