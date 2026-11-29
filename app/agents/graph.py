"""The LangGraph workflow.

    input_guard ─┬─ blocked ──────────────────────────────► END
                 └► router ─► researcher ─┬─ no evidence ─► output_guard ─► END
                                  ▲       └► responder ◄──► tools (search, calculate)
                                  │              │
                                  │           critic ─┬─ accept ─► output_guard ─► END
                                  └──── revise ◄──────┘   (at most MAX_REVISIONS times)

Router, Responder and Critic call a language model. Researcher and the two
guards are ordinary code.
"""

from __future__ import annotations

import logging
import operator
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from app.agents import prompts
from app.agents.parsing import Critique, Plan, extract_json
from app.agents.tools import TOOLS, run_calculation
from app.core.config import Settings
from app.core.llm import LLMGateway, LLMUnavailable
from app.guardrails import input_guard, output_guard

logger = logging.getLogger(__name__)

SOURCES_BY_TIER = {1: 3, 2: 5, 3: 7}


class AgentState(TypedDict, total=False):
    owner: str
    question: str
    history: list[dict]
    standalone_question: str
    tier: int
    search_queries: list[str]
    sources: list[dict]
    calculations: list[str]
    draft: str
    critique: dict
    revisions: int
    revise: bool
    status: str
    answer: str
    warnings: list[str]
    # these two are appended to by every node
    trace: Annotated[list[dict], operator.add]
    llm_calls: Annotated[list[dict], operator.add]


def normalise_citations(text: str) -> str:
    """Some models cite as \u30101\u3011 or \u30101\u2020L3-L5\u3011; the app uses [1]."""
    text = re.sub("\u3010\\s*(\\d+)[^\u3011]*\u3011", r"[\1]", text)
    return re.sub("\u3010([^\u3011]*)\u3011", r"[\1]", text)  # e.g. a "calculation" mark


def _step(node: str, started: float, summary: str, **extra) -> dict:
    return {"node": node, "summary": summary, "ms": round((time.monotonic() - started) * 1000, 1), **extra}


def _call(role: str, reply) -> dict:
    return {"role": role, "provider": reply.provider, "tokens": reply.tokens}


def format_sources(sources: list[dict], start: int = 1) -> str:
    return "\n\n".join(
        f'<source id="{number}" file="{s["source"]}" section="{s.get("section") or ""}">\n'
        f'{s["text"].replace("</source>", "")}\n</source>'
        for number, s in enumerate(sources, start))


def evidence_text(state: AgentState) -> str:
    """Everything a figure in the answer may legitimately come from."""
    return "\n".join([state["standalone_question"], *state.get("calculations", []),
                      *(f"{s.get('section') or ''}\n{s['text']}" for s in state["sources"])])


def _history_text(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history) or "(none)"


def build_graph(settings: Settings, llm: LLMGateway, knowledge_base):
    def guard_node(state: AgentState) -> dict:
        started = time.monotonic()
        safe, reason = (input_guard.check_input(state["question"])
                        if settings.input_guard_enabled else (True, ""))
        if safe:
            return {"revisions": 0, "calculations": [], "warnings": [],
                    "trace": [_step("input_guard", started, "passed")]}
        return {"status": "blocked", "answer": f"This question cannot be processed. {reason}",
                "warnings": [reason], "sources": [], "trace": [_step("input_guard", started, "blocked")]}

    def router_node(state: AgentState) -> dict:
        started = time.monotonic()
        question = state["question"]
        calls, fallback = [], False
        try:
            reply = llm.chat("fast", [
                SystemMessage(content=prompts.ROUTER),
                HumanMessage(content=f"Conversation:\n{_history_text(state.get('history', []))}\n\n"
                                     f"New question: {question}")])
            calls.append(_call("router", reply))
            plan = Plan.model_validate(extract_json(reply.text))
        except (LLMUnavailable, ValueError):
            fallback = True
            previous = next((m["content"] for m in reversed(state.get("history", [])) if m["role"] == "user"), "")
            plan = Plan(standalone_question=question, tier=2,
                        search_queries=[f"{previous} {question}".strip()])
        summary = (f"tier {plan.tier}, {len(plan.search_queries)} search quer"
                   f"{'y' if len(plan.search_queries) == 1 else 'ies'}" + (" (fallback plan)" if fallback else ""))
        return {"standalone_question": plan.standalone_question, "tier": plan.tier,
                "search_queries": plan.search_queries or [question], "llm_calls": calls,
                "trace": [_step("router", started, summary, queries=plan.search_queries)]}

    def researcher_node(state: AgentState) -> dict:
        started = time.monotonic()
        limit = SOURCES_BY_TIER[state.get("tier", 2)]
        queries = list(state["search_queries"])
        previous = state.get("sources", [])  # non-empty on a revision
        follow_up = state.get("critique", {}).get("follow_up_query", "").strip()
        if previous and follow_up:
            queries = [follow_up]

        results = [knowledge_base.search(state["owner"], q, top_n=limit, expand=True) for q in queries]
        # take the best result of each query in turn, so every query is represented
        merged, seen = list(previous), {s["id"] for s in previous}
        cap = limit + (3 if previous else 0)
        for position in range(limit):
            for found in results:
                if position < len(found) and found[position]["id"] not in seen and len(merged) < cap:
                    merged.append(found[position])
                    seen.add(found[position]["id"])

        update = {"sources": merged, "trace": [_step(
            "researcher", started, f"{len(merged)} passages from {len({s['source'] for s in merged})} document(s)",
            queries=queries)]}
        if not merged:
            update["critique"] = {"verdict": "NO_EVIDENCE"}
        return update

    def responder_node(state: AgentState) -> dict:
        started = time.monotonic()
        question = state["standalone_question"]
        sources = list(state["sources"])
        calculations = list(state.get("calculations", []))
        critique = state.get("critique", {})
        revision = ""
        if state.get("revisions"):
            revision = (f"\n\nA reviewer rejected your previous answer.\nPrevious answer:\n{state.get('draft', '')}\n"
                        f"Fix this: {critique.get('revision_instructions', '')}")

        def prompt() -> list:
            computed = "\n".join(calculations)
            return [SystemMessage(content=prompts.RESPONDER), HumanMessage(content=(
                f"Sources:\n{format_sources(sources)}\n\n"
                + (f"Calculations so far:\n{computed}\n\n" if computed else "")
                + f"Conversation:\n{_history_text(state.get('history', []))}\n\n"
                  f"Question: {question}{revision}"))]

        messages, tool_log, calls, draft = prompt(), [], [], ""
        try:
            for step in range(settings.max_tool_steps + 1):
                last = step == settings.max_tool_steps
                # on the last step start clean, without tools, so the model has to answer
                reply = llm.chat("smart", prompt() if last else messages,
                                 tools=None if last or not settings.max_tool_steps else TOOLS)
                calls.append(_call("responder", reply))
                requested = reply.message.tool_calls
                if not requested:
                    draft = normalise_citations(reply.text.strip())
                    break
                messages.append(reply.message)
                for call in requested:
                    argument = str(next(iter(call["args"].values()), ""))[:300]
                    if call["name"] == "calculate":
                        output = run_calculation(argument)
                        calculations.append(output)
                    elif call["name"] == "search_documents":
                        found = [r for r in knowledge_base.search(state["owner"], argument, top_n=3, expand=True)
                                 if r["id"] not in {s["id"] for s in sources}]
                        output = format_sources(found, start=len(sources) + 1) or "No new passages found."
                        sources += found
                    else:
                        output = "Unknown tool."
                    tool_log.append({"tool": call["name"], "input": argument})
                    messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
        except LLMUnavailable as exc:
            logger.warning("Responder has no model", extra={"data": {"reason": str(exc)}})

        summary = f"drafted answer, {len(tool_log)} tool call(s)" if draft else "no answer from any model"
        update = {"draft": draft, "sources": sources, "calculations": calculations, "llm_calls": calls,
                  "trace": [_step("responder", started, summary, tools=tool_log)]}
        if not draft:
            update["critique"] = {"verdict": "NO_ANSWER"}
        return update

    def critic_node(state: AgentState) -> dict:
        started = time.monotonic()
        calls = []
        try:
            reply = llm.chat("fast", [
                SystemMessage(content=prompts.CRITIC),
                HumanMessage(content=(
                    f"Question: {state['standalone_question']}\n\nSources:\n{format_sources(state['sources'])}\n\n"
                    f"Calculations:\n{chr(10).join(state.get('calculations', [])) or '(none)'}\n\n"
                    f"Answer to check:\n{state['draft']}"))])
            calls.append(_call("critic", reply))
            critique = Critique.model_validate(extract_json(reply.text)).model_dump()
        except (LLMUnavailable, ValueError):
            critique = {"verdict": "UNVERIFIED"}  # fail closed: an unchecked answer is never called verified
        # the code check can also send work back, even when the model critic is satisfied
        missing = (output_guard.ungrounded_numbers(state["draft"], evidence_text(state))
                   if settings.output_guard_enabled and critique["verdict"] == "PASS" else [])
        if missing:
            critique["revision_instructions"] = (
                f"These figures are in no source or calculation: {', '.join(missing[:8])}. "
                "Compute each with the calculate tool, or remove it.")
        wants_revision = critique["verdict"] == "NEEDS_REVISION" or bool(missing)
        revise = wants_revision and state.get("revisions", 0) < settings.max_revisions
        summary = critique["verdict"] + (", but some figures are unsupported" if missing else "")
        summary += " → revising" if revise else ""
        return {"critique": critique, "revise": revise, "llm_calls": calls,
                "revisions": state.get("revisions", 0) + int(revise),
                "trace": [_step("critic", started, summary, score=critique.get("faithfulness_score"))]}

    def output_node(state: AgentState) -> dict:
        started = time.monotonic()
        verdict = state.get("critique", {}).get("verdict")
        if verdict == "NO_EVIDENCE":
            result = {"status": "no_evidence", "warnings": [],
                      "answer": "No relevant passages are indexed. Upload a document or load the samples first."}
        elif verdict == "NO_ANSWER":
            result = {"status": "error", "warnings": ["No language model answered. Check the API key and quota."],
                      "answer": "The answer could not be generated. The passages that were found are listed below."}
        elif not settings.output_guard_enabled:
            result = {"status": "unverified", "answer": state["draft"], "warnings": ["Output guard is disabled."]}
        else:
            result = output_guard.assess(state["draft"], state["critique"], evidence_text(state),
                                         settings.faithfulness_threshold)
        if input_guard.asks_for_advice(state["question"]):
            result["warnings"] = [*result["warnings"], "This assistant does not give buy or sell advice."]
        return {**result, "trace": [_step("output_guard", started, result["status"])]}

    graph = StateGraph(AgentState)
    for name, node in [("input_guard", guard_node), ("router", router_node), ("researcher", researcher_node),
                       ("responder", responder_node), ("critic", critic_node), ("output_guard", output_node)]:
        graph.add_node(name, node)
    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard", lambda s: END if s.get("status") == "blocked" else "router",
                                [END, "router"])
    graph.add_edge("router", "researcher")
    graph.add_conditional_edges("researcher", lambda s: "responder" if s["sources"] else "output_guard",
                                ["responder", "output_guard"])
    graph.add_conditional_edges("responder", lambda s: "critic" if s["draft"] else "output_guard",
                                ["critic", "output_guard"])
    graph.add_conditional_edges("critic", lambda s: "researcher" if s["revise"] else "output_guard",
                                ["researcher", "output_guard"])
    graph.add_edge("output_guard", END)
    return graph.compile()
