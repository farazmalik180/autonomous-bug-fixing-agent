"""n8n Workflow Automation Webhook integration (`src/tools/n8n_tools.py`).

Sends structured JSON run reports (discovered bugs, unified diff, S3 PDF link,
and Hugging Face Dataset link) to any n8n Webhook node (`N8N_WEBHOOK_URL`) so
users can route alerts to Slack, Discord, Telegram, Notion, Jira, or Email.
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any

import httpx

from agent.llm import load_dotenv_into_environ

logger = logging.getLogger(__name__)


def default_n8n_webhook_url() -> str:
    """Return `N8N_WEBHOOK_URL` from environment or `.env` (empty string if unset)."""
    load_dotenv_into_environ()
    return os.environ.get("N8N_WEBHOOK_URL", "").strip()


def build_n8n_payload(
    run_id: str,
    values: dict[str, Any],
    *,
    s3_pdf_url: str | None = None,
    hf_dataset_url: str | None = None,
) -> dict[str, Any]:
    """Build a clean JSON payload for an n8n Webhook trigger."""
    issue = values.get("issue")
    repo_ctx = values.get("repo")
    repro = values.get("repro_test")
    attempts = values.get("attempts") or []

    findings: list[dict[str, str]] = []
    if repo_ctx and getattr(repo_ctx, "findings", None):
        for f in repo_ctx.findings:
            findings.append(
                {
                    "severity": str(f.severity),
                    "file_path": str(f.file_path),
                    "title": str(f.title),
                    "description": str(f.description),
                    "suggested_fix": str(f.suggested_fix),
                }
            )

    latest_rationale = ""
    latest_diff = ""
    if attempts:
        last = attempts[-1]
        latest_rationale = str(last.rationale or "")
        latest_diff = "\n".join(p.unified_diff for p in last.patches)

    return {
        "event": "bugfix_agent.run_completed",
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "repo": str(getattr(issue, "repo_path", "unknown")),
        "issue_title": str(getattr(issue, "title", "Repository Scan")),
        "status": str(values.get("status", "unknown")),
        "iterations": int(values.get("iteration", 0)),
        "findings_count": len(findings),
        "findings": findings,
        "repro_test_path": str(getattr(repro, "path", "")),
        "fix_rationale": latest_rationale,
        "patch_unified_diff": latest_diff,
        "s3_pdf_url": s3_pdf_url or "",
        "hf_dataset_url": hf_dataset_url or "https://huggingface.co/datasets/MF180/bugfix-agent-benchmarks",
        "dashboard_url": "https://d3gctx9v0f6g4u.cloudfront.net",
    }


def trigger_n8n_webhook(
    run_id: str,
    values: dict[str, Any],
    *,
    webhook_url: str | None = None,
    s3_pdf_url: str | None = None,
    hf_dataset_url: str | None = None,
    http_client: Any | None = None,
) -> tuple[bool, str]:
    """POST the run summary payload to an n8n Webhook URL. Returns `(ok, message)`."""
    url = (webhook_url or default_n8n_webhook_url()).strip()
    if not url:
        return False, "No n8n Webhook URL configured."

    payload = build_n8n_payload(
        run_id,
        values,
        s3_pdf_url=s3_pdf_url,
        hf_dataset_url=hf_dataset_url,
    )

    close_client = False
    if http_client is None:
        http_client = httpx.Client(timeout=15.0)
        close_client = True

    try:
        resp = http_client.post(
            url,
            headers={"Content-Type": "application/json"},
            json=payload,
        )
        if 200 <= resp.status_code < 300:
            return True, f"Delivered to n8n (HTTP {resp.status_code})"
        return False, f"n8n returned HTTP {resp.status_code}: {resp.text[:160]}"
    except Exception as exc:  # noqa: BLE001
        logger.warning("n8n webhook trigger failed: %s", exc)
        return False, str(exc)
    finally:
        if close_client:
            http_client.close()
