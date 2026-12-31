# 1. Each benchmark is run by its own protocol, copied exactly

Status: accepted. Written down on 2026-12-31 from comments in the code.

## Context

A published score means something only when the prompts, the order of questions, the dates and the scoring are the benchmark's own. Small differences move a score: a rewrapped prompt, one judge reply read three times, or a failed row left out. The original repositories have quirks of their own that their published numbers include.

## Decision

Prompts and scoring are copied from each benchmark's own repository, quirks included, and are exempt from the line length rule. Where a benchmark counts a failure as wrong it is counted as wrong here, and where it leaves one out it is left out. Every question is asked as of its own date in the benchmark, never as of today. Tidying the copied text was turned down, because the result could no longer be compared.

## Where it applies

### `pyproject.toml`

- `"src/alexein_bench/benches/*_prompts.py" = ["E501", "RUF001"]`: Benchmark prompts are copied verbatim from each benchmark's own repository: rewrapping one changes the string a published number was produced with.

### `src/alexein_bench/benches/beam.py`

- `ABILITIES = (`: Their question order: ten abilities, two questions each.

### `src/alexein_bench/benches/locomo.py`

- `seed=run * 100 + attempt,`: Three asks, not one reply read three times; a retry is a fresh ask too.

### `src/alexein_bench/benches/locomo_plus.py`

- `FULL_COLON = chr(0xFF1A)`: The full-width colon their _cue_dialogue_to_evidence writes between a speaker and a line.
- `_NUMBERS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")`: Their parse_time_gap's words, in their order.
- `predicted = reply.strip() or "(empty)"`: Their call_llm hands an empty completion on as "(empty)", and so the judge sees it.

### `src/alexein_bench/benches/longmemeval.py`

- `_FORMAT = "%Y/%m/%d (%a) %H:%M"`: EverMemOS's date format. A date that does not parse falls back to a fixed day plus the session's position, which keeps the order right.
- `judged = [r for r in rows if "error" in r or "score" in r]`: A row that failed scores WRONG; one the judge never read leaves the denominator.

### `src/alexein_bench/benches/mab.py`

- `metric: str`: The headline metric, as the benchmark's README maps it.
- `CHARS_PER_TOKEN = 4`: The usual English estimate for the benchmark's tokenizer, for window budgets only.
- `_ASK = "Now Answer the Question:"`: Its `_extract_retrieval_query`: what its retrieval searches for is the part after this.
- `_SPECIAL = frozenset({"yes", "no", "noanswer"})`: --- Scoring, ported line for line from `utils/eval_other_utils.py` ---------------------------

### `src/alexein_bench/benches/mab_prompts.py`

- `MAX_TOKENS = {`: `generation_max_length` from each family's data config: the reader's max_tokens.
- `TEMPERATURE = 0.7`: The agent configs of the paper's main table sample at 0.7.

### `src/alexein_bench/benches/rhelm.py`

- `_PASS = 0.5`: RHELM's: an accuracy that is not 0 or 1 counts as 1 from a half up.
- `cutoff=r["question_date"],`: Strictly before the question's day: "2024-07-24T09:00" sorts after "2024-07-24".
- `for n, (day, _) in enumerate(conversations, start=1):`: Theirs dates an attachment by its email's number; the n-th conversation backs that up.
- `except Exception:`: theirs: any failure to read the reply is a 0

### `src/alexein_bench/core.py`

- `as_of: str | None = None`: The day the question is asked, `YYYY-MM-DD`, sent to search as `before`: memory reads the question's time words ("last week", "N days before") from it rather than from today.

### `tests/test_longmemeval.py`

- `"haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/06/02 (Fri) 10:00"],`: The second session is dated after the question, as 76 of the dataset's are.

### `tests/test_rhelm.py`

- `assert "contradicts the expected answer. \n" in prompts.JUDGE_PROMPT`: Verbatim, at 5e170da: `evaluation/rag_benchmark.py` ends this line with a space.
