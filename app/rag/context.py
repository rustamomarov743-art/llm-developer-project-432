import re

from app.core.config import settings


def build_context(chunks: list[dict], *, max_chars: int | None = None) -> str:
    limit = settings.context_char_limit if max_chars is None else max_chars
    parts: list[str] = []
    total = 0
    seen: set[str] = set()
    for chunk in chunks:
        if chunk["chunk_id"] in seen:
            continue
        seen.add(chunk["chunk_id"])
        metadata = chunk["metadata"]
        header = f"[{chunk['chunk_id']} | {chunk.get('filename', metadata.get('doc_id', ''))}"
        if metadata.get("page"):
            header += f" | стр. {metadata['page']}"
        if metadata.get("section"):
            header += f" | {metadata['section']}"
        header += "]"
        body = header + "\n" + chunk["text"]
        if total + len(body) > limit and parts:
            break
        parts.append(body)
        total += len(body)
    return "\n\n".join(parts)


def context_chunk_ids(context: str) -> set[str]:
    return set(re.findall(r"^\[([a-z0-9]+) \|", context, flags=re.MULTILINE))
