"""Every tracked text file read whole, and held to a list of what this repository must not say.

    PUBLIC_TERMS=<file> python scripts/no_internals.py

The list is the maintainers' and is not here. Exit 0 clean, 3 with what was found, 2 with no list
to check against: a check that could not run never passes. A benchmark's prompt is copied
verbatim from its authors, so its words are theirs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = re.compile(r"^src/alexein_bench/benches/\w+_prompts\.py$")

LIST = "PUBLIC_TERMS"
TEXT = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".cfg", ".ini", ".svg", ""}


def tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.splitlines()


class NoListError(Exception):
    """There is no list to check against, or it is not one."""


def terms(file: str) -> list[tuple[re.Pattern[str], bool]]:
    """Each term as a pattern, and whether a benchmark's prompt may say it."""
    try:
        rows = json.loads(Path(file).read_text()) if file else []
        found = [
            (re.compile(r["term"], 0 if r["exact_case"] else re.IGNORECASE), bool(r["prompts_may"]))
            for r in rows
        ]
    except (OSError, ValueError, KeyError, TypeError, re.error) as wrong:
        raise NoListError(f"{file}: {type(wrong).__name__}") from wrong
    if not found:
        raise NoListError(f"{LIST} names no list of terms")
    return found


def found_in(path: str, text: str, held: list[tuple[re.Pattern[str], bool]]) -> list[str]:
    prompt = bool(PROMPTS.match(path))
    problems = []
    for n, line in enumerate(text.splitlines(), start=1):
        for pattern, prompts_may in held:
            if prompt and prompts_may:
                continue
            if match := pattern.search(line):
                problems.append(f'{path}:{n}: "{match.group(0)}"')
    return problems


def main() -> int:
    try:
        held = terms(os.environ.get(LIST, ""))
    except NoListError as wrong:
        print(f"not checked: {wrong}. Set {LIST} to the maintainers' list.")
        return 2
    problems: list[str] = []
    for path in tracked():
        file = ROOT / path
        if file.suffix not in TEXT or not file.is_file():
            continue
        problems += found_in(path, file.read_text(errors="replace"), held)
    for problem in problems:
        print(problem)
    if problems:
        print(f"\n{len(problems)} found.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
