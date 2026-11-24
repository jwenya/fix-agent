# Research discovery: first deliverable

This is the first independently runnable research feature. It retrieves arXiv metadata, normalizes IDs, deduplicates versions, applies a transparent relevance rule, and saves candidates for later LLM screening. It does not integrate models, train, download papers/weights, change dependencies, or create approved research tasks.

## Run

From the Agent repository root, using the existing Python environment:

```powershell
python -B -m research_agent search
python -B -m research_agent search --since 2024-01-01 --until 2024-12-31 --limit 5 --page-size 5
python -B tests/run_research_checks.py
```

Requires the repository's existing `requests` and `typer`; no new package is required. If another Python interpreter cannot import them, select the already configured Agent interpreter instead of modifying shared dependencies.

Dates are inclusive calendar dates in Asia/Shanghai, converted to GMT minutes for the official API's `submittedDate` filter. Default development window: the last 365 dates including today (for 2026-11-23: 2025-11-24 through 2026-11-23). Discovery is manual only; automation stays deferred until this corpus has been processed and the workflow validated. This discovers new submissions in the window; it does not promise to find a newly revised version of an older paper whose original submission falls outside that window. Encountered revisions use a single canonical paper ID and never downgrade the stored version.

Pagination is bounded by `--limit` (default 1000), with 100 entries per page by default, to cover the development-year corpus rather than only its newest 50 papers. `truncated=true` means more results exist; increase the limit or narrow the window before treating a run as exhaustive. API pagination is not a snapshot of a changing upstream index.

## Files and interfaces

```text
research_agent/
  __main__.py       Typer command entry
  arxiv.py          Atom parser, ID normalization, GMT query, HTTPS client
  discovery.py      bounded search, screening and artifacts
  store.py          SQLite index and search history
tests/
  test_research_discovery.py
  run_research_checks.py
research_records/                 runtime data, excluded from Git
  papers.sqlite3                 canonical paper index and run reports
  cache/                         validated Atom responses (24-hour reuse)
  <run_id>/
    page-00000.atom.xml           original response (or cached copy)
    result.json                  window, source, URLs, counts, errors, screening
    candidates.json              candidates needing LLM screening
```

`discover(output, database, query, since, until, limit=..., page_size=..., timeout=..., retries=...) -> dict` is the next stage's entry point. Its report schema is `1.0`. Candidate items contain `paper`, `disposition`, `observed_version`, and `screening`. A positive rule decision is `needs_llm_screening`, not a feasibility assessment or permission to implement.

Stable `paper_id` removes arXiv `vN`; `version` retains revision identity. Repeated retrieval is `known`, higher revision is `updated`, and lower revision is `older_version`. Runs remain distinct; paper rows do not duplicate. The database is a minimal discovery index with two tables, not the future full TaskManager schema. There are no task/approval state transitions yet.

The request client keeps HTTPS verification enabled and honors the existing requests CA/proxy configuration. Requests are serialized with at least 3.1 seconds between uncached attempts, with bounded retries for transient errors and 24-hour caching. Use one output directory for the discovery service so the lock and timing marker are shared; this is not a distributed rate limiter. A second run using the same output directory is rejected. After a crash, check that no discovery process is alive before removing a stale `.discovery.lock`.

Network, API error feed, malformed metadata and inconsistent pagination failures exit nonzero, save a failed report and are not converted to empty successful searches. Zero matches is a valid successful run. Raw responses and the exact query allow inspection without trusting the candidate classification.

## Validation evidence

- Nine pytest-compatible checks executed directly with existing Python because pytest is absent; no mocks or new dependencies.
- Tests cover modern/legacy IDs, versions, Atom/API errors, dates, real SQLite persistence, complete cached-feed workflow, paging/truncation, failed report persistence, empty feeds and concurrency rejection.
- Live historical query: 2024-01-01 through 2024-12-31, total 101, retrieved 5, rule candidates 5, explicitly truncated.
- Live current query: 2026-11-17 through 2026-11-23, total 2, retrieved 2, rule candidates 2, not truncated.
- Repeated historical query returned `known: 5` and reused the saved Atom cache.

The rule checks for change detection plus remote-sensing context in title/abstract. It can retain surveys, general vision-language papers, and papers that mention the task only in passing. That is intentional recall-oriented candidate discovery; LLM relevance filtering and checking existing Open-CD implementations come next.

## Next increment

LLM relevance assessment with evidence and existing-method checks; only then create deduplicated research tasks. Follow with paper/code feasibility reports, human approval, isolated implementation, and real Open-CD experiments. Weekly unattended scheduling is not configured. Enable it only after the user accepts the workflow validated on the one-year corpus.

Official references: https://info.arxiv.org/help/api/user-manual.html and https://info.arxiv.org/help/api/tou.html.
