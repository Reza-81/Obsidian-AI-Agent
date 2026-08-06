"""Agent tools for working with notes in the Obsidian vault.

Each function in this module is exposed to the ReAct agent as a
LlamaIndex ``FunctionTool`` via :func:`build_toolkit`.
"""

import re
import shutil
from datetime import datetime
from functools import partial
from pathlib import Path

import frontmatter
from llama_index.core.tools import FunctionTool

from settings import load_config

CFG = load_config()
VAULT = CFG.vault


def _norm(path: str) -> Path:
    """Normalize a vault-relative path and prevent path traversal."""
    p = (VAULT / path).resolve()
    if not str(p).startswith(str(VAULT)):
        raise ValueError("Path escapes vault root")
    return p


def _read_md(path: Path) -> frontmatter.Post:
    with path.open("r", encoding="utf-8") as f:
        return frontmatter.load(f)


def _write_md(path: Path, post: frontmatter.Post) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        frontmatter.dump(post, f)


def search_notes(query: str, index, k: int = 8, tags: list[str] | None = None) -> dict:
    """Query the vector index and repackage the answer plus its sources."""
    if index is None:
        raise ValueError("Index handle is required")
    qe = index.as_query_engine(similarity_top_k=k)
    q = f"{query} tags:{','.join(tags)}" if tags else query
    resp = qe.query(q)
    sources = []
    for s in getattr(resp, "source_nodes", []) or []:
        meta = s.node.metadata or {}
        sources.append({
            "score": getattr(s, "score", None),
            "file": meta.get("file_path") or meta.get("id") or meta.get("filename"),
            "title": meta.get("title"),
            "excerpt": s.node.get_content()[:400],
        })
    return {"answer": str(resp), "sources": sources}


def create_note(path: str, title: str | None = None, front: dict | None = None, body: str = "") -> dict:
    """Create a new markdown note at ``path`` (relative to the vault)."""
    p = _norm(path)
    if p.exists():
        raise FileExistsError(f"{path} already exists")
    post = frontmatter.Post(body)
    if front:
        for k, v in front.items():
            post[k] = v
    if title:
        post["title"] = title
    _write_md(p, post)
    return {"created": str(p)}


def edit_note(path: str, patch: dict) -> dict:
    """
    Edit a note. ``patch`` supports three modes:

    - ``append``: append text to the note body.
    - ``replace``: replace the entire body.
    - ``heading``: append text under a matching heading (creating it if absent).
    """
    p = _norm(path)
    if not p.exists():
        raise FileNotFoundError(path)
    post = _read_md(p)
    body = post.content or ""
    mode = patch.get("mode", "append")

    if mode == "append":
        body = (body + "\n\n" + patch.get("text", "")).rstrip() + "\n"
    elif mode == "replace":
        body = patch.get("text", "")
    elif mode == "heading":
        heading = patch.get("heading")
        text = patch.get("text", "")
        if not heading:
            raise ValueError("heading is required for mode='heading'")
        # Match from the heading line up to the next heading or EOF
        pattern = rf"(^#+\s+{re.escape(heading)}\s*$[\s\S]*?)(?=^#|\Z)"
        m = re.search(pattern, body, flags=re.MULTILINE)
        if m:
            end = m.end()
            body = body[:end] + "\n" + text + body[end:]
        else:
            body = body.rstrip() + f"\n\n## {heading}\n{text}\n"
    else:
        raise ValueError("Unknown mode")

    post.content = body
    _write_md(p, post)
    return {"edited": str(p)}


def rename_note(old_path: str, new_path: str) -> dict:
    """Rename a note and rewrite ``[[wikilinks]]`` pointing to it."""
    src = _norm(old_path)
    dst = _norm(new_path)
    if not src.exists():
        raise FileNotFoundError(old_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(src, dst)

    # Update Obsidian wikilinks [[OldName]] -> [[NewName]]
    old_stem = Path(old_path).stem
    new_stem = Path(new_path).stem
    pattern = rf"\[\[{re.escape(old_stem)}(\|[^\]]+)?\]\]"
    replacement = f"[[{new_stem}]]"
    for md in VAULT.rglob("*.md"):
        txt = md.read_text(encoding="utf-8")
        new_txt = re.sub(pattern, replacement, txt)
        if new_txt != txt:
            md.write_text(new_txt, encoding="utf-8")
    return {"renamed": {"from": str(src), "to": str(dst)}}


def delete_note(path: str, confirm: bool = False) -> dict:
    """Soft-delete a note by moving it into the quarantine directory."""
    if CFG.crud.get("confirm_destructive", True) and not confirm:
        return {"needs_confirmation": True, "hint": "Pass confirm=True to proceed."}
    p = _norm(path)
    if not p.exists():
        return {"deleted": False, "reason": "not found"}
    trash = VAULT / CFG.crud.get("quarantine_dir", "_trash")
    trash.mkdir(exist_ok=True)
    dst = trash / p.name
    shutil.move(p, dst)
    return {"deleted": True, "moved_to": str(dst)}


def daily_note(d: str | None = None, template: str | None = None) -> dict:
    """Open (or create) today's daily note, optionally from a template."""
    if not d:
        d = datetime.now().astimezone().date().isoformat()
    rel = f"Daily/{d}.md"
    p = _norm(rel)
    if p.exists():
        return {"opened": str(p)}
    content = f"# {d}\n\n"
    if template:
        tpath = _norm(f"Templates/{template}.md")
        if tpath.exists():
            content = tpath.read_text(encoding="utf-8")
    post = frontmatter.Post(content)
    _write_md(p, post)
    return {"created": str(p)}


# LlamaIndex tool wrappers
create_note_tool = FunctionTool.from_defaults(
    fn=create_note, name="create_note", description="Create a new markdown note."
)

edit_note_tool = FunctionTool.from_defaults(
    fn=edit_note, name="edit_note", description="Edit a note (append/replace/heading)."
)

rename_note_tool = FunctionTool.from_defaults(
    fn=rename_note, name="rename_note", description="Rename a note and update wikilinks."
)

delete_note_tool = FunctionTool.from_defaults(
    fn=delete_note, name="delete_note", description="Soft-delete (move to quarantine)."
)

daily_note_tool = FunctionTool.from_defaults(
    fn=daily_note, name="daily_note", description="Create/open a daily note."
)


def build_toolkit(index) -> list:
    """Return FunctionTool instances bound to the provided index."""
    bound_search = FunctionTool.from_defaults(
        fn=partial(search_notes, index=index),
        name="search_notes",
        description="Search notes via the vector index and return answers plus sources.",
    )
    return [
        bound_search,
        create_note_tool,
        edit_note_tool,
        rename_note_tool,
        delete_note_tool,
        daily_note_tool,
    ]
