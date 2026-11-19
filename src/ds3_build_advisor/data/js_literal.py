"""Read data tables embedded in a minified JavaScript file, without running it.

The MugenMonkey planner ships its item tables like this:

    DarkSouls3.Equipment.Ds3Ring=[["id","name","rank","weight","effects"],
                                  [2,"Aldrich's Ruby",0,.8,[{alters:"",...}]], ...]

That is *almost* JSON. Only three differences show up in these tables:

  * minified booleans:       ``!0`` means true, ``!1`` means false
  * no leading zero:         ``.8`` instead of ``0.8``
  * unquoted object keys:    ``{alters:""}`` instead of ``{"alters":""}``

We never execute the JavaScript (it is third-party code). Instead we cut the array
text out of the file, rewrite those three patterns into valid JSON, and parse it
with the standard ``json`` module. Text inside string literals is copied untouched,
so a name like "Havel's Ring" or a description containing ".5" is never altered.

Anything else that is not JSON raises an error instead of being guessed: if the
site changes its format, we want to know immediately.
"""

from __future__ import annotations

import json
import re
from typing import Any

_NUMBER = re.compile(r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?")
_LEADING_DOT_NUMBER = re.compile(r"\.\d+(?:[eE][+-]?\d+)?")
_IDENTIFIER = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_JSON_KEYWORDS = {"true", "false", "null"}


def _string_end(text: str, start: int) -> int:
    """Index just after the double-quoted string that starts at ``start``."""
    i = start + 1
    while i < len(text):
        if text[i] == "\\":  # skip the escaped character, e.g. \" or \n
            i += 2
        elif text[i] == '"':
            return i + 1
        else:
            i += 1
    raise ValueError(f"unterminated string starting at {start}")


def extract_literal(source: str, name: str) -> str:
    """Return the source text of the array or object literal assigned to ``name``.

    Example: ``extract_literal(js, "DarkSouls3.Equipment.Ds3Ring")``.
    The end of the literal is found by counting brackets and braces, ignoring
    those that appear inside strings.
    """
    marker = f"{name}="
    position = source.find(marker)
    if position == -1:
        raise KeyError(f"{name!r} not found")
    start = position + len(marker)
    if source[start] not in "[{":
        raise ValueError(f"{name!r} is not assigned an array or object literal")

    depth = 0
    i = start
    while i < len(source):
        char = source[i]
        if char == '"':
            i = _string_end(source, i)
            continue
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
        i += 1
    raise ValueError(f"unbalanced brackets in {name!r}")


def js_literal_to_json(text: str) -> str:
    """Rewrite a JavaScript data literal into a JSON string."""
    out: list[str] = []
    i = 0
    while i < len(text):
        char = text[i]

        if char == '"':  # string literal: copy verbatim
            end = _string_end(text, i)
            out.append(text[i:end])
            i = end

        elif char == "!" and text[i + 1 : i + 2] in ("0", "1"):  # !0 / !1
            out.append("true" if text[i + 1] == "0" else "false")
            i += 2

        elif char.isdigit():  # a regular number: copy it whole (so "1e5" stays a number)
            match = _NUMBER.match(text, i)
            out.append(match.group())
            i = match.end()

        elif char == "." and (match := _LEADING_DOT_NUMBER.match(text, i)):  # .8 -> 0.8
            out.append("0" + match.group())
            i = match.end()

        elif char.isalpha() or char in "_$":  # an identifier
            match = _IDENTIFIER.match(text, i)
            word = match.group()
            next_char = text[match.end() :].lstrip()[:1]
            if word in _JSON_KEYWORDS:
                out.append(word)
            elif next_char == ":":  # unquoted object key
                out.append(json.dumps(word))
            else:
                raise ValueError(f"unexpected JavaScript identifier {word!r} at {i}")
            i = match.end()

        else:  # brackets, commas, colons, minus signs, whitespace
            out.append(char)
            i += 1

    return "".join(out)


def parse_literal(source: str, name: str) -> Any:
    """Extract the literal assigned to ``name`` and return it as Python objects."""
    return json.loads(js_literal_to_json(extract_literal(source, name)))


def parse_table(
    source: str, name: str, optional_trailing: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Parse a table whose first row is a header of column names.

    ``[["id","name"],[1,"Dagger"]]`` becomes ``[{"id": 1, "name": "Dagger"}]``.

    ``optional_trailing`` maps column names to default values for columns the
    site omits at the end of a row when they are empty (e.g. ``{"effects": []}``).
    Any other missing or extra value raises an error.
    """
    optional_trailing = optional_trailing or {}
    header, *rows = parse_literal(source, name)
    records = []
    for row in rows:
        missing = header[len(row) :]
        if len(row) > len(header) or any(column not in optional_trailing for column in missing):
            raise ValueError(f"{name}: row {row[:2]} has {len(row)} values, expected {len(header)}")
        record = dict(zip(header, row, strict=False))
        for column in missing:
            record[column] = optional_trailing[column]
        records.append(record)
    return records
