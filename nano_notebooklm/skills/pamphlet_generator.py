"""Create an exam-focused Markdown pamphlet from an ordered course corpus."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

from nano_notebooklm import config
from nano_notebooklm.skills.base import Skill
from nano_notebooklm.types import SkillResult

logger = logging.getLogger(__name__)

PAMPHLET_SYSTEM = (
    "You are a careful academic medical educator and visual study-guide editor. "
    "Use only the supplied source material. Preserve uncertainty and source meaning; "
    "do not invent clinical recommendations. Match the source language."
)

MAP_PROMPT = """Extract an accurate, compact study outline from this ordered source batch.
Keep the sequence of topics, definitions, mechanisms, thresholds, and exam cues.
Preserve source/page references. Do not add facts not present in the source.

Ordered source text:
{source_text}
"""

REDUCE_PROMPT = """Combine these ordered study outlines into one compact chapter outline.
Preserve each distinct topic, its source order, high-yield details, and page citations.
Remove repetition, but do not omit a topic merely to make the outline shorter.

Outlines:
{outlines}
"""

FINAL_PROMPT = """Create the main body of a polished, exam-focused course study pamphlet.

Requirements:
- Use a concise title and a short high-yield overview.
- Organize the content in the source's learning sequence, with short, skimmable sections.
- Include at least one useful Markdown comparison table.
- Include one compact Mermaid flowchart diagram (flowchart LR or TD).
- Highlight exam traps, thresholds, and distinctions only when supported by sources.
- Cite claims inline as [Source: filename, page N].
- Do not repeat the supplied question bank questions; they will be added verbatim.
- Write in the language of the supplied material.

Course: {course_id}
Requested focus: {topic}

Ordered chapter summaries (covering the full ingested corpus):
{summaries}

Knowledge graph concepts and relationships:
{graph_context}

Position-linked figure inventory:
{figure_context}

Return only the pamphlet body in Markdown. Do not include the question-bank appendix.
"""


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^\w-]+", "_", value, flags=re.UNICODE).strip("_")
    return slug[:60] or "course"


def _chunk_position(chunk: Any) -> tuple[str, int, int, str]:
    part_match = re.search(r"\bpart\s+(\d+)", str(chunk.location), re.I)
    return (
        str(chunk.source_file).casefold(),
        int(chunk.page or 0),
        int(part_match.group(1)) if part_match else 0,
        str(chunk.chunk_id),
    )


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _figure_records(course_id: str) -> list[dict[str, Any]]:
    root = config.ARTIFACTS_DIR / "courses" / course_id / "figures"
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        return records
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = _load_json(manifest_path)
        for asset in manifest.get("assets", []):
            if not isinstance(asset, dict):
                continue
            for occurrence in asset.get("occurrences", []):
                if not isinstance(occurrence, dict):
                    continue
                records.append({
                    "document_id": asset.get("document_id", manifest_path.parent.name),
                    "asset_id": asset.get("asset_id", ""),
                    "source_file": asset.get("source_file", ""),
                    "page": occurrence.get("page") or 0,
                    "bbox": occurrence.get("bbox"),
                    "caption": occurrence.get("caption") or "Figure",
                    "context": occurrence.get("surrounding_text") or "",
                })
    records.sort(key=lambda item: (
        str(item["source_file"]).casefold(), int(item["page"]),
        float((item["bbox"] or [0, 0, 0, 0])[1]),
        float((item["bbox"] or [0, 0, 0, 0])[0]),
    ))
    return records


def _write_position_sequences(course_id: str, chunks: list[Any], figures: list[dict[str, Any]]) -> None:
    """Materialize a stable per-document text/figure sequence sidecar.

    This also backfills courses ingested before the sequence sidecar was
    introduced; each text event links to its existing vector-index chunk.
    """
    root = config.ARTIFACTS_DIR / "courses" / course_id / "sequences"
    root.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[Any]] = {}
    for chunk in chunks:
        grouped.setdefault(str(chunk.doc_id), []).append(chunk)
    figure_groups: dict[str, list[dict[str, Any]]] = {}
    for figure in figures:
        figure_groups.setdefault(str(figure["document_id"]), []).append(figure)

    for document_id, document_chunks in grouped.items():
        text_events = [
            {
                "kind": "text", "page": chunk.page,
                "order": index, "chunk_id": chunk.chunk_id,
                "location": chunk.location,
            }
            for index, chunk in enumerate(sorted(document_chunks, key=_chunk_position))
        ]
        by_page: dict[int, list[str]] = {}
        for chunk in document_chunks:
            if chunk.page is not None:
                by_page.setdefault(int(chunk.page), []).append(chunk.chunk_id)
        figure_events = [
            {
                "kind": "figure", "page": figure["page"],
                "bbox": figure["bbox"], "asset_id": figure["asset_id"],
                "caption": figure["caption"],
                "search_chunk_ids": by_page.get(int(figure["page"]), []),
            }
            for figure in figure_groups.get(document_id, [])
        ]
        events = text_events + figure_events
        events.sort(key=lambda event: (
            int(event.get("page") or 0),
            0 if event["kind"] == "text" else 1,
            int(event.get("order") or 0) if event["kind"] == "text"
            else float((event.get("bbox") or [0, 0, 0, 0])[1]),
        ))
        source_file = str(document_chunks[0].source_file) if document_chunks else ""
        (root / f"{document_id}.json").write_text(
            json.dumps({
                "schema_version": 1, "course_id": course_id,
                "document_id": document_id, "source_file": source_file,
                "events": events,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _graph_context(graph: dict[str, Any]) -> tuple[str, str]:
    nodes = graph.get("concepts", graph.get("nodes", []))
    edges = graph.get("relations", graph.get("edges", []))
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(edges, list):
        edges = []
    names = {str(n.get("concept_id", n.get("id", ""))): str(n.get("name", ""))
             for n in nodes if isinstance(n, dict)}
    rows = ["| Concept | Type | Description |", "|---|---|---|"]
    for node in nodes[:40]:
        if isinstance(node, dict):
            name = str(node.get("name", "")).replace("|", "\\|")
            kind = str(node.get("concept_type", node.get("type", "concept"))).replace("|", "\\|")
            desc = str(node.get("definition", "")).replace("|", "\\|").replace("\n", " ")
            rows.append(f"| {name} | {kind} | {desc[:180]} |")
    diagram = ["```mermaid", "flowchart TD"]
    for node in nodes[:24]:
        if isinstance(node, dict):
            cid = str(node.get("concept_id", node.get("id", "")))
            label = str(node.get("name", "Concept")).replace('"', "'")[:45]
            if cid:
                diagram.append(f'  {re.sub(r"[^A-Za-z0-9_]", "_", cid)}["{label}"]')
    for edge in edges[:36]:
        if isinstance(edge, dict):
            source = re.sub(r"[^A-Za-z0-9_]", "_", str(edge.get("source", "")))
            target = re.sub(r"[^A-Za-z0-9_]", "_", str(edge.get("target", "")))
            label = str(edge.get("relation_type", "related")).replace("|", "/")[:30]
            if source and target:
                diagram.append(f"  {source} -->|{label}| {target}")
    diagram.append("```")
    relation_text = "\n".join(
        f"{names.get(str(edge.get('source')), edge.get('source'))} "
        f"--{edge.get('relation_type', 'related')}--> "
        f"{names.get(str(edge.get('target')), edge.get('target'))}"
        for edge in edges[:36] if isinstance(edge, dict)
    )
    return "\n".join(rows), (relation_text or "No graph relationships available.") + "\n\n" + "\n".join(diagram)


def _question_matches(question: dict[str, Any], topic_names: list[str], focus: str | None) -> int:
    haystack = " ".join((
        str(question.get("prompt", question.get("question", ""))),
        str(question.get("topic_name", "")),
    )).casefold()
    terms = {term for term in re.findall(r"[\w\u0600-\u06ff]{3,}", " ".join(topic_names + ([focus] if focus else [] )).casefold())}
    return sum(1 for term in terms if term in haystack)


def _output_language(chunks: list[Any], requested: str | None) -> str | None:
    """Honor UI language for English/Chinese, but preserve Persian/Arabic sources."""
    sample = " ".join(str(chunk.text)[:4000] for chunk in chunks[:24])
    persian_arabic = sum(1 for char in sample if "\u0600" <= char <= "\u06ff")
    latin = sum(1 for char in sample if char.isascii() and char.isalpha())
    if persian_arabic > max(80, latin * 0.35):
        return None
    return requested


class PamphletGeneratorSkill(Skill):
    name = "pamphlet_generator"
    description = "Generate an ordered, multimodal, exam-focused course pamphlet"

    def __init__(self, kb, router, exam_prep=None):
        super().__init__(kb, router)
        self.exam_prep = exam_prep

    async def execute(self, params: dict) -> SkillResult:
        course_id = str(params.get("course_id") or "").strip()
        topic = str(params.get("topic") or "").strip() or None
        user_lang = params.get("user_lang")
        if not course_id:
            return SkillResult(success=False, error="course_id_required")
        if (
            course_id in {".", ".."}
            or "/" in course_id
            or "\\" in course_id
            or "\x00" in course_id
            or any(ord(char) < 32 for char in course_id)
        ):
            return SkillResult(success=False, error="invalid_course_id")

        chunks = sorted(self.kb.get_chunks(course_id), key=_chunk_position)
        if not chunks:
            return SkillResult(success=False, error="no_course_content")
        output_language = _output_language(chunks, user_lang)

        # Ensure pamphlets can draw questions from the existing exam bank. If
        # no bank exists yet, seed a small starter set through the same exam
        # prep skill and configured router used by the rest of the app.
        bank_path = config.ARTIFACTS_DIR / "courses" / course_id / "exam_bank.json"
        bank = _load_json(bank_path)
        bank_questions = sum(len(t.get("questions", [])) for t in bank.get("topics", []) if isinstance(t, dict))
        if bank_questions == 0 and self.exam_prep is not None:
            plan = await self.exam_prep.execute({"action": "plan", "course_id": course_id, "user_lang": output_language})
            if plan.success:
                plan_bank = plan.data.get("bank", {})
                topic_rows = [t for t in plan_bank.get("topics", []) if isinstance(t, dict)]
                if topic:
                    topic_rows.sort(key=lambda t: _question_matches({"question": t.get("name", "")}, [topic], topic), reverse=True)
                topic_ids = [str(t.get("id")) for t in topic_rows[:6] if t.get("id")]
                if topic_ids:
                    await self.exam_prep.execute({
                        "action": "seed", "course_id": course_id,
                        "topic_ids": topic_ids, "seeds_per_type": 1,
                        "user_lang": output_language,
                    })
                bank = _load_json(bank_path)

        figure_records = _figure_records(course_id)
        _write_position_sequences(course_id, chunks, figure_records)
        graph = _load_json(config.ARTIFACTS_DIR / "courses" / course_id / "knowledge_graph.json")
        graph_table, graph_context = _graph_context(graph)
        topic_rows = [t for t in bank.get("topics", []) if isinstance(t, dict)]
        topic_names = [str(t.get("name", "")) for t in topic_rows]
        questions = []
        for item in topic_rows:
            for question in item.get("questions", []):
                if isinstance(question, dict) and not question.get("archived"):
                    q = dict(question)
                    q["topic_name"] = item.get("name", "")
                    q["_match"] = _question_matches(q, topic_names, topic)
                    questions.append(q)
        questions.sort(key=lambda q: (q["_match"], float(q.get("weight", 0) or 0)), reverse=True)
        questions = questions[:10]

        # Map every source chunk in document/page order into compact notes so
        # even large PDFs are covered, rather than silently truncating at top-k.
        batches: list[list[Any]] = []
        current: list[Any] = []
        current_chars = 0
        for chunk in chunks:
            rendered = f"[Source: {chunk.source_file}, page {chunk.page or 'unknown'}, {chunk.location}]\n{chunk.text}"
            if current and current_chars + len(rendered) > 16000:
                batches.append(current)
                current, current_chars = [], 0
            current.append(chunk)
            current_chars += len(rendered)
        if current:
            batches.append(current)

        map_semaphore = asyncio.Semaphore(4)

        async def map_batch(index: int, batch: list[Any]) -> str:
            source_text = "\n\n".join(
                f"[Source: {c.source_file}, page {c.page or 'unknown'}, {c.location}]\n{c.text}"
                for c in batch
            )
            prompt = MAP_PROMPT.format(source_text=source_text)
            if output_language:
                from nano_notebooklm.ai.prompt_templates import USER_LANG_REMINDER
                prompt += USER_LANG_REMINDER(output_language)
            async with map_semaphore:
                response = await self.router.complete(
                    prompt, task_type="note_generation", system=PAMPHLET_SYSTEM,
                    temperature=0.2, max_tokens=1000,
                )
            return f"### Source batch {index}\n{response.content}"

        summaries = await asyncio.gather(*(
            map_batch(index, batch) for index, batch in enumerate(batches, 1)
        ))

        # Bound the final synthesis prompt for courses with many PDFs while
        # retaining every mapped batch. Reduction groups are kept in source
        # order and each summary still carries the original citations.
        while len(summaries) > 6:
            reduced: list[str] = []
            for start in range(0, len(summaries), 6):
                group = summaries[start:start + 6]
                response = await self.router.complete(
                    REDUCE_PROMPT.format(outlines="\n\n".join(group)),
                    task_type="note_generation", system=PAMPHLET_SYSTEM,
                    temperature=0.15, max_tokens=1600,
                )
                reduced.append(response.content)
            summaries = reduced

        figure_context = "\n".join(
            f"{item['source_file']} page {item['page']} bbox={item['bbox']}: {item['caption']}"
            + (f" — {item['context'][:240]}" if item["context"] else "")
            for item in figure_records[:100]
        ) or "No extracted figures were registered."
        prompt = FINAL_PROMPT.format(
            course_id=course_id, topic=topic or "Full course",
            summaries="\n\n".join(summaries), graph_context=graph_context,
            figure_context=figure_context,
        )
        if output_language:
            from nano_notebooklm.ai.prompt_templates import USER_LANG_REMINDER
            prompt += USER_LANG_REMINDER(output_language)
        final = await self.router.complete(
            prompt, task_type="note_generation", system=PAMPHLET_SYSTEM,
            temperature=0.25, max_tokens=10000,
        )

        title = f"# {topic + ' — ' if topic else ''}{course_id}: Exam Pamphlet"
        figure_section = ["## Figure guide"]
        for item in figure_records[:30]:
            if not item["asset_id"]:
                continue
            caption = str(item["caption"]).replace("\n", " ")[:200]
            image_url = (
                f"/api/courses/{course_id}/figures/{item['document_id']}/{item['asset_id']}"
            )
            figure_section.append(
                f"![{caption}]({image_url})\n\n*{item['source_file']}, page {item['page']} — {caption}*"
            )
        bank_section = ["## Related exam-bank questions"]
        for index, question in enumerate(questions, 1):
            bank_section.append(f"### {index}. {question.get('prompt', question.get('question', ''))}")
            for option in question.get("options", []) if isinstance(question.get("options"), list) else []:
                bank_section.append(f"- {option}")
            bank_section.append(f"*Topic: {question.get('topic_name', 'General')}*")
        if not questions:
            bank_section.append("No seeded exam-bank questions are available yet.")
        answer_key = ["## Answer key"]
        for index, question in enumerate(questions, 1):
            answer = question.get("answer", "Answer not recorded.")
            explanation = question.get("explanation")
            answer_key.append(f"{index}. {answer}" + (f" — {explanation}" if explanation else ""))

        markdown = "\n\n".join([
            title, final.content.strip(), "## Knowledge graph concept table", graph_table,
            "## Knowledge graph relationships", graph_context.split("\n\n", 1)[1],
            "\n".join(figure_section), "\n".join(bank_section), "\n".join(answer_key),
        ]) + "\n"
        output_dir = (config.ARTIFACTS_DIR / "courses" / course_id / "pamphlet").resolve()
        allowed_root = (config.ARTIFACTS_DIR / "courses").resolve()
        if not output_dir.is_relative_to(allowed_root):
            return SkillResult(success=False, error="invalid_course_id")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{_safe_slug(topic or 'full_course')}.md"
        output_path.write_text(markdown, encoding="utf-8")
        return SkillResult(success=True, output_path=str(output_path), data={
            "content": markdown, "format": "markdown", "sources_used": len(chunks),
            "source_batches": len(batches), "figures_included": min(30, len(figure_records)),
            "questions_included": len(questions), "model": final.model,
        })
