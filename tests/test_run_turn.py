"""run_initial / run_turn: one turn of the agent returned as data, for the API. The real compiled
turn_app runs with call_llm, match and time.sleep patched; input() raises if it is ever called."""
import builtins
import json

import pytest

import matching_agent

REQ_JSON = json.dumps({"must_have_skills": ["Python"], "nice_to_have_skills": [], "min_years_experience": 3})
REFINED_JSON = json.dumps({"must_have_skills": ["Python"], "nice_to_have_skills": [], "min_years_experience": 1})
REC_JSON = json.dumps({"recommendation": "hire", "confidence": "high", "justification": "Strong fit."})
REPORT = "Strong Python background with relevant backend experience; no major gaps found."

INTENTS = {  # user message -> label the fake classifier returns
    "compare Alice and Bob": "compare",
    "questions for Alice": "interview_questions",
    "why is Alice first?": "explain",
    "only 1 year needed": "refine_requirements",
    "search again": "research",
    "thanks, that's all": "end",
}


def candidate(name, score):
    return {"candidate_name": name, "match_score": score, "matched_skills": ["Python"],
            "relevant_excerpts": ["Python developer"], "resume_path": f"resumes/{name}.txt"}


def fake_llm(prompt):
    if "Classify the user's intent" in prompt:
        return next(label for msg, label in INTENTS.items() if f'"{msg}"' in prompt)
    if "Here are the current job requirements" in prompt:
        return REFINED_JSON
    if "final hiring recommendation" in prompt:
        return REC_JSON
    if "Return ONLY the JSON" in prompt:
        return REQ_JSON
    if "Compare these candidates" in prompt:
        return "COMPARISON: Alice has more Python depth than Bob."
    if "Generate 5 screening interview questions" in prompt:
        return "QUESTIONS: 1. Describe a Python service you built."
    if "answer the user's question" in prompt:
        return "EXPLANATION: Alice matched more must-have skills."
    return REPORT


@pytest.fixture
def world(monkeypatch):
    calls = {"match": [], "llm": []}

    def no_input(_prompt=""):
        raise AssertionError("input() must not be called on the API path")

    def fake_match(query, requirements=None, **kwargs):
        calls["match"].append((query, requirements, kwargs))
        return [candidate("Alice Smith", 90), candidate("Bob Jones", 80)]

    def llm(prompt):
        calls["llm"].append(prompt)
        return fake_llm(prompt)

    monkeypatch.setattr(builtins, "input", no_input)
    monkeypatch.setattr(matching_agent.time, "sleep", lambda s: None)
    monkeypatch.setattr(matching_agent, "call_llm", llm)
    monkeypatch.setattr(matching_agent, "match", fake_match)
    return calls


@pytest.fixture
def started(world):
    return matching_agent.run_initial("TITLE: Backend Developer\nREQUIRED_SKILLS: Python")


def test_run_initial_runs_the_pipeline(world, started):
    assert started["job_description"].startswith("TITLE: Backend Developer")
    assert started["requirements"]["must_have_skills"] == ["Python"]
    assert [c["candidate_name"] for c in started["candidate_shortlist"]] == ["Alice Smith", "Bob Jones"]
    assert all(c["detailed_report"] == REPORT for c in started["candidate_shortlist"])
    assert all(c["final_verdict"]["recommendation"] == "hire" for c in started["candidate_shortlist"])
    assert started["conversation_history"] == []
    assert len(world["match"]) == 1


def test_jd_text_that_looks_like_a_path_is_not_read(world, tmp_path, monkeypatch):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET CONTENTS")
    monkeypatch.setattr(matching_agent, "read_file", lambda *a, **k: pytest.fail("read_file called"))
    state = matching_agent.run_initial(str(secret))
    assert state["job_description"] == str(secret)
    assert not any("TOP SECRET" in p for p in world["llm"])
    assert world["match"][0][0] == str(secret)


@pytest.mark.parametrize("message, intent, reply_start", [
    ("compare Alice and Bob", "compare", "COMPARISON:"),
    ("questions for Alice", "interview_questions", "QUESTIONS:"),
    ("why is Alice first?", "explain", "EXPLANATION:"),
])
def test_action_turn_returns_the_nodes_answer(started, message, intent, reply_start):
    state, result = matching_agent.run_turn(started, message)
    assert result.intent == intent
    assert result.reply.startswith(reply_start)
    assert state["conversation_history"][-2:] == [
        {"role": "user", "content": message},
        {"role": "assistant", "content": result.reply},
    ]
    assert state["last_user_message"] == message


def test_refine_turn_updates_requirements_and_reruns_search(world, started):
    state, result = matching_agent.run_turn(started, "only 1 year needed")
    assert result.intent == "refine_requirements"
    assert state["requirements"]["min_years_experience"] == 1
    assert world["match"][-1][1].min_years == 1        # refined requirements reached match()
    assert len(world["match"]) == 2
    assert result.reply.startswith("Requirements updated")
    assert "min 1 years" in result.reply and "2 candidates" in result.reply
    assert all("final_verdict" in c for c in state["candidate_shortlist"])


@pytest.mark.parametrize("refined", ["same", "llm_down"])
def test_refine_turn_says_unchanged_when_requirements_did_not_change(world, started, monkeypatch, refined):
    def llm(prompt):
        if "Here are the current job requirements" in prompt:
            if refined == "llm_down":
                raise matching_agent.LLMError("rate limited")
            return REQ_JSON                              # identical to the current requirements
        return fake_llm(prompt)

    monkeypatch.setattr(matching_agent, "call_llm", llm)
    state, result = matching_agent.run_turn(started, "only 1 year needed")
    assert result.intent == "refine_requirements"
    assert state["requirements"] == started["requirements"]
    assert result.reply == ("Requirements unchanged: must-have ['Python'], min 3 years. "
                            "Shortlist re-ranked: 2 candidates.")


def test_research_turn_reruns_search(world, started):
    state, result = matching_agent.run_turn(started, "search again")
    assert result.intent == "research"
    assert len(world["match"]) == 2
    assert result.reply.startswith("Search re-run")


@pytest.mark.parametrize("message", ["thanks, that's all", "done"])
def test_end_turn(world, started, message):
    before = len(world["llm"])
    state, result = matching_agent.run_turn(started, message)
    assert result == ("end", "Session finished.")
    assert len(world["match"]) == 1
    if message == "done":
        assert len(world["llm"]) == before            # 'done' needs no classification call
    assert state["candidate_shortlist"] == started["candidate_shortlist"]


def test_turns_do_not_mutate_the_input_state(started):
    snapshot = json.loads(json.dumps(started))
    state, _ = matching_agent.run_turn(started, "compare Alice and Bob")
    assert started == snapshot
    assert len(state["conversation_history"]) == 2


def test_failed_turn_leaves_the_state_unchanged(started, monkeypatch):
    def boom(state):
        state["conversation_history"].append({"role": "assistant", "content": "half-written"})
        raise RuntimeError("compare blew up")

    # the compiled graph holds a reference to the node, so patch the underlying runnable
    node = matching_agent.turn_app.builder.nodes["compare"].runnable
    monkeypatch.setattr(node, "func", boom)
    turn_app = matching_agent.turn_graph.compile()
    monkeypatch.setattr(matching_agent, "turn_app", turn_app)

    snapshot = json.loads(json.dumps(started))
    with pytest.raises(RuntimeError, match="compare blew up"):
        matching_agent.run_turn(started, "compare Alice and Bob")
    assert started == snapshot


def test_successive_turns_accumulate_history(started):
    state, _ = matching_agent.run_turn(started, "compare Alice and Bob")
    state, _ = matching_agent.run_turn(state, "why is Alice first?")
    assert [m["role"] for m in state["conversation_history"]] == ["user", "assistant", "user", "assistant"]


def test_turn_app_and_app_share_action_nodes_and_routing():
    cli, turn = matching_agent.app.builder, matching_agent.turn_app.builder
    shared = {**matching_agent.PIPELINE_NODES, **matching_agent.ACTION_NODES}
    for name, func in shared.items():
        assert cli.nodes[name].runnable.func is func
        assert turn.nodes[name].runnable.func is func

    cli_branch = cli.branches["human_feedback"]["route_after_feedback"]
    turn_branch = turn.branches["receive_message"]["route_after_feedback"]
    assert cli_branch.path.func is turn_branch.path.func is matching_agent.route_after_feedback
    assert cli_branch.ends == turn_branch.ends == matching_agent.FEEDBACK_ROUTES

    # the CLI loops back to human_feedback; turn_app ends after one action
    for name in matching_agent.ACTION_NODES:
        assert (name, "human_feedback") in cli.edges
        assert (name, "__end__") in turn.edges
    assert "parse_jd" not in turn.nodes and "human_feedback" not in turn.nodes


def test_cli_graph_edges_are_unchanged():
    assert matching_agent.app.builder.edges == {
        ("parse_jd", "extract_requirements"), ("extract_requirements", "search_resumes"),
        ("search_resumes", "generate_report"), ("generate_report", "final_recommendation"),
        ("final_recommendation", "human_feedback"), ("compare", "human_feedback"),
        ("interview_questions", "human_feedback"), ("explain", "human_feedback"),
    }


def test_classify_intent_done_and_fallback(monkeypatch):
    monkeypatch.setattr(matching_agent, "call_llm", lambda p: pytest.fail("no LLM call for done"))
    assert matching_agent.classify_intent("  DONE ") == "end"
    monkeypatch.setattr(matching_agent, "call_llm", lambda p: "something else")
    assert matching_agent.classify_intent("hmm") == "explain"
