import re
from copy import copy

_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "­": "",
    " ": " ",
}


def clean_text(text: str) -> str:
    for character, replacement in _LIGATURES.items():
        text = text.replace(character, replacement)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_footers(blocks: list) -> list:
    pages = {block.page for block in blocks}
    if len(pages) < 2:
        return blocks

    template_pages: dict[str, set[int]] = {}
    for block in blocks:
        if block.kind != "text":
            continue
        for line in block.content.split("\n"):
            if line.strip():
                template = re.sub(r"\d+", "#", line.strip())
                template_pages.setdefault(template, set()).add(block.page)

    footers = {
        template
        for template, template_pages in template_pages.items()
        if len(template_pages) == len(pages)
    }
    result = []
    for block in blocks:
        if block.kind != "text":
            result.append(block)
            continue
        kept = [
            line
            for line in block.content.split("\n")
            if re.sub(r"\d+", "#", line.strip()) not in footers
        ]
        content = "\n".join(kept).strip()
        if content:
            normalized = copy(block)
            normalized.content = content
            result.append(normalized)
    return result


def normalize(blocks: list) -> list:
    blocks = strip_footers(blocks)
    for block in blocks:
        block.content = clean_text(block.content)
    return [block for block in blocks if block.content]
