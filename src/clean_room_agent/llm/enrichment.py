"""Per-file LLM enrichment pipeline."""

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.queries import upsert_file_metadata
from clean_room_agent.db.raw_queries import insert_enrichment_output, insert_retrieval_llm_call
from clean_room_agent.llm.client import LoggedLLMClient
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.token_estimation import check_prompt_budget

logger = logging.getLogger(__name__)

def _flush_to_retrieval_llm_calls(
    client: "LoggedLLMClient",
    raw_conn,
    file_path: str,
    model: str,
) -> None:
    """Flush LoggedLLMClient records to retrieval_llm_calls for unified audit trail (T2-5).

    enrichment_outputs remains canonical for enrichment data. This ensures
    enrichment LLM calls also appear in retrieval_llm_calls so a human querying
    the standard audit path finds them.
    """
    calls = client.flush()
    for call in calls:
        insert_retrieval_llm_call(
            raw_conn,
            task_id=f"enrichment:{file_path}",
            call_type="enrichment",
            model=model,
            prompt=call["prompt"],
            response=call["response"],
            prompt_tokens=call["prompt_tokens"],
            completion_tokens=call["completion_tokens"],
            latency_ms=call["elapsed_ms"],
            stage_name="enrichment",
            system_prompt=call["system"],
            thinking=call.get("thinking"),
            sub_stage=call.get("sub_stage"),
            model_version=client.config.model_version,
            adapter=client.config.adapter,
        )


ENRICHMENT_SYSTEM = (
    "You are a code analysis assistant. Analyze the given source file and produce a JSON object "
    "with exactly these keys: purpose, module, domain, concepts, public_api_surface, complexity_notes. "
    "- purpose: one-sentence description of what this file does\n"
    "- module: the logical module/subsystem this file belongs to\n"
    "- domain: the domain area (e.g. 'authentication', 'database', 'ui', 'testing')\n"
    "- concepts: JSON array of key concepts/patterns used\n"
    "- public_api_surface: JSON array of public function/class names\n"
    "- complexity_notes: brief notes on complexity or tricky parts\n"
    "Respond with ONLY the JSON object, no markdown fencing."
)


@dataclass
class EnrichmentResult:
    files_enriched: int
    files_skipped: int
    files_promoted: int


def enrich_repository(
    repo_path: Path, models_config: dict, promote: bool = False
) -> EnrichmentResult:
    """Run LLM enrichment on all indexed files.

    Args:
        repo_path: Root of the target repository.
        models_config: The [models] config dict (caller validates via require_models_config).
        promote: If True, copy enrichment data to curated DB.
    """
    router = ModelRouter(models_config)
    model_config = router.resolve("reasoning")
    client = None
    curated_conn = None
    raw_conn = None

    try:
        client = LoggedLLMClient(model_config)
        curated_conn = get_connection("curated", repo_path=repo_path, read_only=not promote)
        raw_conn = get_connection("raw", repo_path=repo_path)
        # Scope to the repo at this path (multi-repo safe)
        repo_row = curated_conn.execute(
            "SELECT id FROM repos WHERE path = ?", (str(repo_path),)
        ).fetchone()
        if not repo_row:
            raise RuntimeError(
                f"No indexed repo found at {repo_path}. Run 'cra index' first."
            )
        repo_id = repo_row["id"]
        files = curated_conn.execute(
            "SELECT * FROM files WHERE repo_id = ?", (repo_id,)
        ).fetchall()
        enriched = 0
        skipped = 0
        promoted = 0

        for file_row in files:
            file_id = file_row["id"]
            file_path = file_row["path"]

            # Skip already enriched files — keyed by file_path (stable across
            # curated DB rebuilds) rather than file_id (which changes on re-index).
            existing = raw_conn.execute(
                "SELECT id FROM enrichment_outputs WHERE file_path = ?", (file_path,)
            ).fetchone()
            if existing:
                logger.debug("Enrichment skip: %s already enriched (id=%d)", file_path, existing["id"])
                skipped += 1
                continue

            # Build enrichment prompt
            prompt = _build_prompt(file_path, file_id, curated_conn, repo_path)

            # R3: pre-validate prompt size before sending
            estimated, available, fits = check_prompt_budget(
                prompt, ENRICHMENT_SYSTEM, model_config.context_window, model_config.max_tokens,
            )
            if not fits:
                logger.warning(
                    "R3: enrichment prompt for %s too large (%d tokens, available %d) — skipping",
                    file_path, estimated, available,
                )
                insert_enrichment_output(
                    raw_conn,
                    file_id=file_id,
                    model=model_config.model,
                    raw_prompt="",
                    raw_response=f"R3_SKIP: {estimated} tokens > {available} available",
                    system_prompt=ENRICHMENT_SYSTEM,
                    file_path=file_path,
                )
                raw_conn.commit()
                skipped += 1
                continue

            try:
                t0 = time.monotonic()
                response = client.complete(prompt, system=ENRICHMENT_SYSTEM)
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                parsed = _parse_enrichment_response(response.text)
            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                logger.error("Enrichment failed for %s: %s", file_path, e)
                # H1: record failure to raw DB for audit trail
                # T2-5: also write to retrieval_llm_calls for unified audit trail
                _flush_to_retrieval_llm_calls(client, raw_conn, file_path, model_config.model)
                insert_enrichment_output(
                    raw_conn,
                    file_id=file_id,
                    model=model_config.model,
                    raw_prompt=prompt,
                    raw_response=f"[ERROR] {type(e).__name__}: {e}",
                    system_prompt=ENRICHMENT_SYSTEM,
                    file_path=file_path,
                )
                raw_conn.commit()
                raise

            # T78: validate required fields before storing
            _REQUIRED_ENRICHMENT_FIELDS = ("purpose", "module", "domain", "concepts", "public_api_surface")
            for field in _REQUIRED_ENRICHMENT_FIELDS:
                if field not in parsed:
                    raise ValueError(
                        f"Enrichment JSON for {file_path} missing required field '{field}'. "
                        f"Got keys: {sorted(parsed.keys())}"
                    )

            # Write to raw DB first (audit trail — not rebuildable from cra index).
            # T17: curated DB writes second — rebuildable from cra index + cra enrich.
            # A crash between commits may leave curated stale, but raw preserves the record.
            insert_enrichment_output(
                raw_conn,
                file_id=file_id,
                model=model_config.model,
                raw_prompt=prompt,
                raw_response=response.text,
                purpose=parsed["purpose"],
                module=parsed["module"],
                domain=parsed["domain"],
                concepts=json.dumps(parsed["concepts"]),
                public_api_surface=json.dumps(parsed["public_api_surface"]),
                complexity_notes=parsed.get("complexity_notes"),
                promoted=promote,
                system_prompt=ENRICHMENT_SYSTEM,
                file_path=file_path,
                thinking=response.thinking,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                latency_ms=elapsed_ms,
            )
            raw_conn.commit()
            # T2-5: write to retrieval_llm_calls for unified audit trail before discarding
            _flush_to_retrieval_llm_calls(client, raw_conn, file_path, model_config.model)
            raw_conn.commit()
            enriched += 1

            # Optionally promote to curated
            if promote:
                upsert_file_metadata(
                    curated_conn,
                    file_id=file_id,
                    purpose=parsed["purpose"],
                    module=parsed["module"],
                    domain=parsed["domain"],
                    concepts=json.dumps(parsed["concepts"]),
                    public_api_surface=json.dumps(parsed["public_api_surface"]),
                    complexity_notes=parsed.get("complexity_notes"),
                )
                curated_conn.commit()
                promoted += 1

            logger.info("Enriched %s", file_path)

        return EnrichmentResult(
            files_enriched=enriched,
            files_skipped=skipped,
            files_promoted=promoted,
        )
    finally:
        if client is not None:
            # T2-5: flush any remaining to retrieval_llm_calls before close
            if raw_conn is not None:
                _flush_to_retrieval_llm_calls(client, raw_conn, "unknown", model_config.model)
                raw_conn.commit()
            else:
                remaining = client.flush()
                if remaining:
                    logger.warning("Enrichment: %d unflushed LLM call records (no raw_conn)", len(remaining))
            client.close()
        if curated_conn is not None:
            curated_conn.close()
        if raw_conn is not None:
            raw_conn.close()


def _build_prompt(
    file_path: str,
    file_id: int,
    curated_conn,
    repo_path: Path,
) -> str:
    """Build the enrichment prompt for a file."""
    parts = [f"File: {file_path}\n"]

    # Add symbol summary
    symbols = curated_conn.execute(
        "SELECT name, kind, signature FROM symbols WHERE file_id = ?", (file_id,)
    ).fetchall()
    if symbols:
        parts.append("Symbols:")
        for s in symbols:
            sig = f" — {s['signature']}" if s["signature"] else ""
            parts.append(f"  {s['kind']} {s['name']}{sig}")
        parts.append("")

    # Add docstring summary
    docstrings = curated_conn.execute(
        "SELECT content FROM docstrings WHERE file_id = ? ORDER BY id", (file_id,)
    ).fetchall()
    if docstrings:
        parts.append("Docstrings:")
        for d in docstrings:
            parts.append(f"  {d['content']}")
        parts.append("")

    # Add full source (R3 gate at call site skips oversized files)
    abs_path = repo_path / file_path
    if abs_path.exists():
        source = abs_path.read_text(encoding="utf-8", errors="replace")
        parts.append("Source:")
        parts.append(source)

    return "\n".join(parts)


def _parse_enrichment_response(text: str) -> dict:
    """Parse JSON from the LLM response."""
    raw_text = text
    text = text.strip()
    if text.startswith("```"):
        raise ValueError(
            "Enrichment response used markdown code fences. "
            f"Expected raw JSON only. Raw response: {raw_text}"
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse enrichment JSON: {e}\nRaw response: {raw_text}"
        ) from e
