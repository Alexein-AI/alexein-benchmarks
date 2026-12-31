# 3. A long run can stop at any point and be resumed

Status: accepted. Written down on 2026-12-31 from comments in the code.

## Context

A full benchmark takes hours and calls paid services. Connections fail, services slow down, keys run out of credit, and people press Ctrl-C. A question marked wrong because the network failed would make the score false, and starting again from nothing would cost the whole run again.

## Decision

Every answer is written as it is made, and a resumed run asks only the questions that have no answer. An outage of the memory or of a model is waited out for about five minutes before a question fails. A refused key stops the whole run and writes nothing for the question that met it, since every later question would fail in the same way. A unit's memory is erased only when all its questions are answered. A resumed unit is built again only up to the last question still to ask, and nothing dated after a question is added before that question is asked.

## Where it applies

### `src/alexein_bench/keys.py`

- `_ALEXEIN_KEY = re.compile(r"(?:ax|tm)_(?=[A-Za-z0-9_-]{0,42}[A-Z0-9])[A-Za-z0-9_-]{43}")`: An Alexein API key, as every one is made: ax_ (tm_ for an older one), then 43 letters, digits, - or _, at least one a capital or a digit.

### `src/alexein_bench/memory.py`

- `_BATCH = 500`: One add carries up to 500 items and a megabyte; status asks after as many items.
- `_OUTAGE_TRIES = 8`: An outage - a 429, a 5xx, no connection - is waited out, doubling from 2s, for about five minutes in all; a long run should not lose questions to a blip.

### `src/alexein_bench/models.py`

- `_RETRIES = 10`: Backing off 1s, 2s, 4s ... capped at a minute: about five minutes in all, as long as an outage of Alexein is waited out (`memory.patient`), so a blip does not cost a long run its questions.
- `_KEY_STATUS = {401, 402, 403}`: Refusals of the key, not of one request.
- `reasoning = re.match(r"(openai/)?(gpt-5|o\d)", model)`: Reasoning models take their limit as `max_completion_tokens` and refuse the other.

### `src/alexein_bench/runner.py`

- `with contextlib.suppress(json.JSONDecodeError):`: A line cut short by a crash mid-write is the one question to ask again.
- `self._stop.set()`: The key is dead for every unit: stop the run, keep every app user, and write nothing for the question that met it, so --resume asks it as it was.
- `self._stop.set()`: Ctrl-C: the questions being asked finish and are written; nothing new starts.
- `account.delete()`: Built again from nothing, but not a day at a time: every step whose questions are all answered is added at once, as a first run adds what comes before its first question. Nothing after the first question still to ask is added before it is.
- `before = [i for items, _ in plan[:first] for i in items]`: Everything before the first step to ask is added at once: none of its questions is left to ask in between.
- `last = max(`: Nothing after the last question still to ask is added: a resume that re-asks a few questions stops there, not at the end of the unit's timeline.
- `if not self.s.keep and not failed:`: Only a unit whose every question was answered is erased: a stopped one, or one with a question that failed, keeps its memory, so --resume asks again without rebuilding.
- `raise`: Not this question's failure: every question after it would fail the same way, and one written as failed must later be asked of memory as it is now.
- `with contextlib.suppress(ZeroDivisionError):`: A benchmark that leaves failures out has nothing to score while every row failed.
