"""The public text check, over a made-up list: the real one is not in this repository."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "no_internals.py"
MADE_UP = [
    {"term": r"\bwombats?\b", "exact_case": False, "prompts_may": True},
    {"term": r"\bZEBRA_[A-Z]+\b", "exact_case": True, "prompts_may": False},
]


@pytest.fixture
def check() -> ModuleType:
    spec = importlib.util.spec_from_file_location("no_internals", SCRIPT)
    assert spec and spec.loader
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


@pytest.fixture
def listed(tmp_path: Path) -> str:
    file = tmp_path / "terms.json"
    file.write_text(json.dumps(MADE_UP))
    return str(file)


def test_a_term_is_found_with_its_line_and_the_list_is_never_printed(
    check: ModuleType, listed: str
) -> None:
    found = check.found_in(
        "README.md", "fine\nTwo Wombats here\nZEBRA_KEY\nzebra_key", check.terms(listed)
    )
    assert found == ['README.md:2: "Wombats"', 'README.md:3: "ZEBRA_KEY"']


def test_a_benchmarks_own_prompt_keeps_its_authors_words(check: ModuleType, listed: str) -> None:
    prompt = "src/alexein_bench/benches/beam_prompts.py"
    found = check.found_in(prompt, "a wombat\nZEBRA_KEY", check.terms(listed))
    assert found == [f'{prompt}:2: "ZEBRA_KEY"']


@pytest.mark.parametrize("held", [None, "[]", "not a list", '[{"term": "("}]'])
def test_with_no_list_to_check_against_the_check_fails(
    check: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    held: str | None,
) -> None:
    monkeypatch.delenv("PUBLIC_TERMS", raising=False)
    if held is not None:
        (tmp_path / "terms.json").write_text(held)
        monkeypatch.setenv("PUBLIC_TERMS", str(tmp_path / "terms.json"))
    assert check.main() == 2
    assert "not checked" in capsys.readouterr().out


def test_this_repository_is_read_whole(
    check: ModuleType, listed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PUBLIC_TERMS", listed)
    assert "scripts/no_internals.py" in check.tracked()
    assert check.main() == 3, "this file says wombat"
