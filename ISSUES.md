# Known Issues

Behavioural bugs that are known but deliberately not fixed yet. Each entry says where the problem is and what a fix would involve. **Not all issues are fixed:** the entries below are still open; fixed ones are listed under [Resolved](#resolved).

## `research` intent repeats the same search

Routing to `search_resumes` from `human_feedback` re-runs the search with the current JD and requirements. Requirements now drive the search, but a refinement already re-runs it (`extract_requirements → search_resumes`), so `research` on its own gets no new input and returns the same shortlist.

**Fix:** give `research` something new to search with, e.g. extra terms from the user's message, a broader `top_k`, or relaxed requirements.

## Candidate lookup by first-name substring

`compare_candidates` and `generate_interview_questions` find candidates by checking whether their first name appears anywhere in the user's message. Short names can match inside other words, and two candidates with the same first name cannot be told apart.

**Fix:** match on whole words, and fall back to full name or rank number when a name is ambiguous.

## Free-tier rate limiting

Every node makes about one LLM call per candidate on each turn, and the model is fixed to `openrouter/free`, which runs out quickly and routes each call to whichever free model is available (the live injection eval saw 8 different models in one run), so answer quality varies between calls. `call_llm` now retries rate limits (429) with backoff and the nodes degrade instead of crashing, which softens this but does not reduce the number of calls.

**Fix:** batch candidates into a single prompt, or make the model configurable.

## Keyword score can be stuffed

`keyword_score` (`rag_engine/job_matcher.py`) checks whether each must-have skill appears as a substring of the resume's SKILLS text. A resume that simply lists every required skill gets a keyword score of 100 with no supporting experience. Repetition cannot push it above 100 (tested), but listing is enough. Substring matching also lets short skill names match inside longer words (for example `Go` inside `Google`).

**Fix:** give less weight to skills that are listed but never appear in EXPERIENCE, or score skills from the experience text.

## Zero-width characters can hide a data-block tag

`wrap_untrusted` NFKC-normalises text and escapes tags such as `</resume>`, but NFKC keeps zero-width characters, so a tag like `</re​sume>` is not escaped. Whether a model reads it as a closing tag is untested.

**Fix:** strip Unicode format characters (category `Cf`) before escaping tags.

## `parse_jd` reads any existing `.txt` path (CLI only)

`parse_jd` treats the message as a file path when it ends in `.txt` and the file exists, and reads it. In the CLI the message is hard-coded to `job_descriptions/jd_01.txt`, so this is harmless there. The API never runs `parse_jd`: `turn_app` starts at `extract_requirements` with the JD text already in state, so text sent to `POST /sessions` is never opened as a file (`tests/test_run_turn.py::test_jd_text_that_looks_like_a_path_is_not_read`).

**Fix (if the CLI ever takes untrusted input):** only read files inside `job_descriptions/`, or take the path from a command-line flag instead of the message.

## Minimum years written in words are not parsed

`extract_min_years_required` (`rag_engine/job_matcher.py`) only matches digits (`N years`, `N+ years`). `jd_02.txt` says "Minimum three years", so the regex path (`match_resumes_to_job`, `python3 -m rag_engine.job_matcher`) gets 0 and filters nothing. The agent is not affected: `extract_requirements` asks the LLM for the minimum years. Resume SUMMARY parsing (`extract_years_experience`) has the same limitation.

**Fix:** map number words (one to twenty) to digits before the regex, or let the regex accept them.

## API sessions are in memory, in one process

`api/sessions.py` keeps every session in a dict inside the uvicorn process. A restart loses them all, and a second worker would not see the first one's sessions, so the API must run with one worker. Turns are synchronous: each create or message holds a threadpool thread for the whole pipeline (often 1-2 minutes).

**Fix:** store state in Redis or a database (the state is plain JSON), and run turns as background jobs the client polls.

## A UI timeout can leave a session holding a slot

The UI waits 300 s for a response. If it gives up, the API still finishes. For `POST /sessions` the UI never receives the new session id, so it cannot delete the session, and it occupies one of `MAX_SESSIONS` slots until `SESSION_TTL_MIN` expires.

**Fix:** let the client choose the session id (or return it before the pipeline runs and poll for the result).

## One shared API key, no per-user isolation or rate limiting

Every client uses the same `API_KEY`, so anyone with it can read, continue or delete any session whose id they know. There is no per-client rate limit beyond the session cap, and `/docs` and `/openapi.json` are served without the key.

**Fix:** per-user keys or tokens with sessions bound to their owner; a rate limiter (for example per key); disable `/docs` in production (`FastAPI(docs_url=None, openapi_url=None)`).

## Agent node logs contain candidate names and answers

The nodes in `matching_agent.py` `print()` progress lines with candidate names and requirement lists, and print the full compare / explain / interview answers. Under the API these go to the container log. The API's own log lines carry no JD, message or resume text, but the node output is not filtered.

**Fix:** replace the prints with a logger and log names and answers only at DEBUG.

## `run_query` has no retry or timeout

`file_assistant/llm_file_assistant.run_query` calls the OpenAI client directly, so a rate limit or API error still raises, and its client has no timeout. Tool-call errors are handled; API errors are not.

**Fix:** route its calls through a retrying helper like `call_llm` (which would need to accept `tools`), and set a timeout on its client.

## Resolved

- **Refinement reply said "Requirements updated" when nothing changed.** Fixed in `86bbb5c`: `run_turn` compares requirements before and after the turn and says "Requirements unchanged" when `extract_requirements` kept the old values (same answer, or the LLM failed). Covered by `tests/test_run_turn.py`.

- **Refined requirements do not reach the search.** Fixed in `42a1d3d`: `search_resumes` converts `state["requirements"]` to a `Requirements` model and passes it to `match()`, so refinements change filtering and scoring. Covered by `tests/test_requirements.py`.
- **Session length capped by `recursion_limit`.** Fixed in `e8026cd`: `run_cli()` catches `GraphRecursionError` (and any unexpected error), prints a message and resumes at `human_feedback`, so the session continues. Covered by `tests/test_cli_session.py`.
