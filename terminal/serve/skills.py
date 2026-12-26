"""serve/skills.py - skills for the web chat: a folder the person fills with `<name>/SKILL.md` files (a short front
matter and plain Markdown instructions), listed by GET /skills and put into a chat's prompt by add_to_request
(called from serve/server.py).  Standard library only, no PyYAML.  The reader is a Python port of the desktop app's
parseSkillFile (app/host/server/skill-files.mjs) for the one field the server needs, the description - not a copy.

A name from a request is only looked up in the dict find() built - it is never joined to a path.  No answer of this
module carries a disk path.  Nothing here writes: a skill is read, never added, changed or deleted."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path

MAX_BYTES = 64_000                                     # one SKILL.md, and all chosen bodies together

_FRONT = re.compile(r"^---\n([\s\S]*?)\n---\n?")
_DESCRIPTION = re.compile(r"^description:", re.I)


def skills_dir():
    """The skills folder: STRATA_SKILLS_DIR (an absolute path), else beside the launch presets in the Strata settings
    folder (~/.config/strata/skills, %APPDATA%\\Strata\\skills) - the pattern of draft_costs_dir()
    (server_parts/engines.py).  None when there is no home folder.  The folder is never created."""
    explicit = os.environ.get("STRATA_SKILLS_DIR")
    if explicit:
        try:
            path = Path(explicit).expanduser()
        except RuntimeError:                               # no home folder to expand ~ against
            return None
        if not path.is_absolute():
            raise ValueError(f"STRATA_SKILLS_DIR: an absolute path to a folder (got {explicit!r})")
        return path
    try:
        from strata_control import profiles
        return profiles.profile_dir().parent / "skills"
    except RuntimeError:                                   # Path.home() without a home folder
        return None


def _description(lines: list) -> str:
    """The front matter's description, the desktop app's way (#7484): the value runs on under its key while the lines
    are indented or empty - a plain or quoted value wrapped over lines, or a `>` / `|` block.  A quoted value goes
    through json.loads (a fully single-quoted one first becomes double-quoted); a value that is not a JSON string
    stays as it was written."""
    at = next((i for i, line in enumerate(lines) if _DESCRIPTION.match(line)), None)
    if at is None:
        return ""
    head = lines[at][len("description") + 1:].strip()
    more = []
    j = at + 1
    while j < len(lines) and (lines[j] == "" or lines[j][:1].isspace()):
        more.append(lines[j].strip())
        j += 1
    while more and more[-1] == "":
        more.pop()
    if re.fullmatch(r"[|>][-+]?", head):
        return "\n".join(more) if head[0] == "|" else " ".join(part for part in more if part)
    line = " ".join(part for part in [head, *more] if part)
    if line[:1] in ('"', "'"):
        candidate = re.sub(r"^'(.*)'$", r'"\1"', line) if line.startswith("'") else line
        try:
            value = json.loads(candidate)
            if isinstance(value, str):
                return value
        except ValueError:
            pass                                           # a plain scalar, whatever it starts with
    return line


def parse(text: str) -> tuple:
    """(description, body) of one SKILL.md's text.  No front matter, or no closing `---`: the description is empty and
    the whole text is the body - never an error.  One BOM comes off, CRLF becomes LF, and lines are split on "\\n"
    only, not with splitlines() (which would also break on \\x0b, \\x0c and \\u2028 and change the parse)."""
    raw = text[1:] if text.startswith("\ufeff") else text
    raw = raw.replace("\r\n", "\n")
    m = _FRONT.match(raw)
    if not m:
        return "", raw.strip()
    return _description(m.group(1).split("\n")), raw[m.end():].strip()


def _too_long() -> str:
    return "too long: the limit is 64,000 bytes"


def find(folder) -> dict:
    """{name: {...}} for the skill folders directly in `folder`, sorted by name.  The name is the folder name in
    Unicode NFC form (the front matter's own name field is ignored).  Skipped: names that start with a dot, names
    where str.isprintable() is false, folders without a regular SKILL.md - a linked folder or a linked SKILL.md counts,
    links are followed - and skills with an empty body.  The file is read as bytes, at most MAX_BYTES + 1, and the
    limit is checked on the bytes read and again on the decoded body (one bad byte becomes three bytes of U+FFFD); a
    longer file stays in the list with a `problem` text and without a body.  An unreadable skill is skipped; a missing
    or unreadable folder gives an empty dict.  Only SKILL.md is ever opened; nothing else in a skill folder is read,
    run or served."""
    if folder is None:
        return {}
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return {}
    out = {}
    for entry in entries:
        if entry.startswith(".") or not entry.isprintable():
            continue
        name = unicodedata.normalize("NFC", entry)
        if name in out:                                    # two spellings of one name: the first folder read wins
            continue
        path = os.path.join(folder, entry, "SKILL.md")
        if not os.path.isfile(path):                       # follows links; a plain file or a broken link is no skill
            continue
        try:
            with open(path, "rb") as handle:
                data = handle.read(MAX_BYTES + 1)
        except OSError:
            continue
        if len(data) > MAX_BYTES:
            out[name] = {"description": "", "problem": _too_long()}
            continue
        description, body = parse(data.decode("utf-8", "replace"))
        if not body:
            continue
        size = len(body.encode("utf-8"))
        if size > MAX_BYTES:
            out[name] = {"description": description, "problem": _too_long()}
            continue
        out[name] = {"description": description, "size": size, "body": body}
    return {name: out[name] for name in sorted(out)}


def listing(folder) -> dict:
    """{"limit": MAX_BYTES, "skills": [...]} for the page, also when there are no skills: sorted by name, each with
    its description (cut to 500 characters) and the UTF-8 size of its body; a skill with a problem has `problem`
    instead of `size`.  No disk path anywhere."""
    rows = []
    for name, item in find(folder).items():
        row = {"name": name, "description": (item["description"] or "")[:500]}
        if "problem" in item:
            row["problem"] = item["problem"]
        else:
            row["size"] = item["size"]
        rows.append(row)
    return {"limit": MAX_BYTES, "skills": rows}
