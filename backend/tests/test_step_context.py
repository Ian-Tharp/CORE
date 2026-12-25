"""A later step must see the request and what earlier steps produced."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from app.core.agents.comprehension_agent import ComprehensionAgent
from app.core.agents.evaluation_agent import EvaluationAgent
from app.core.agents.orchestration_agent import OrchestrationAgent
from app.core.agents.reasoning_agent import ReasoningAgent
from app.core.langgraph.core_graph_v2 import COREGraph
from app.models.core_state import (
    COREState,
    EvaluationResult,
    ExecutionPlan,
    PlanStep,
    StepResult,
)
from app.services.pipeline_adapter import (
    compose_pipeline_input,
    pipeline_run_config,
)

REQUEST = "Add 17 and 25, then double it."


def _client(reply, prompts):
    def create(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions = SimpleNamespace(create=create)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _llm(agent, reply, prompts):
    return patch(
        f"app.core.agents.{agent}_agent.get_openai_client_sync",
        return_value=_client(reply, prompts),
    )


def _plan():
    add = PlanStep(name="Add", description="Add the numbers")
    double = PlanStep(name="Double", description="Double it", dependencies=[add.id])
    return ExecutionPlan(goal="g", steps=[add, double])


def test_dependencies_point_at_real_steps():
    raw = {
        "goal": "g",
        "steps": [
            {"id": "a", "name": "Add", "dependencies": []},
            {"id": "b", "name": "Double", "dependencies": ["a"]},
            {"name": "Check", "dependencies": ["step_1_id", "Double", 2, "nope"]},
        ],
    }
    with _llm("orchestration", json.dumps(raw), []):
        steps = OrchestrationAgent().create_plan(REQUEST).steps

    assert steps[1].dependencies == [steps[0].id]
    assert steps[2].dependencies == [steps[0].id, steps[1].id, "nope"]


def test_later_step_sees_request_and_earlier_output():
    prompts = []
    with _llm("reasoning", "forty-two", prompts):
        results = ReasoningAgent().execute_plan(_plan(), request=REQUEST)

    assert REQUEST in prompts[0] and "forty-two" not in prompts[0]
    assert REQUEST in prompts[1] and "forty-two" in prompts[1]
    assert "last step" not in prompts[0] and "last step" in prompts[1]
    assert all(r.status == "success" for r in results)


def test_retry_sees_why_it_was_rejected():
    plan, prompts = _plan(), []
    prior = [
        StepResult(step_id=s.id, status="success", outputs={"result": "x"})
        for s in plan.steps
    ]
    with _llm("reasoning", "84", prompts):
        ReasoningAgent().execute_plan(
            plan,
            start_from_step=plan.steps[1].id,
            prior_results=prior,
            request=REQUEST,
            feedback="You forgot to double",
        )

    assert len(prompts) == 1 and "You forgot to double" in prompts[0]


def _evaluate(plan, results, prompts, **verdict):
    reply = json.dumps({"next_action": "retry_step", **verdict})
    with _llm("evaluation", reply, prompts):
        return EvaluationAgent().evaluate_execution(REQUEST, None, plan, results)


def test_evaluator_sees_the_end_of_a_long_output():
    plan, prompts = _plan(), []
    long = "working " * 100 + "THE END"
    results = [
        StepResult(step_id=s.id, status="success", outputs={"result": long})
        for s in plan.steps
    ]

    verdict = _evaluate(plan, results, prompts, retry_step_id="2")

    assert "THE END" in prompts[0]
    assert verdict.retry_step_id == plan.steps[1].id


def test_retry_of_an_unknown_step_becomes_a_revision():
    plan = _plan()
    results = [
        StepResult(step_id=s.id, status="success", outputs={"result": "x"})
        for s in plan.steps
    ]

    verdict = _evaluate(plan, results, [], retry_step_id="step_id_or_null")

    assert verdict.next_action == "revise_plan"


def test_reply_is_the_final_answer_not_the_working_notes():
    plan = _plan()
    results = [
        StepResult(step_id=step.id, status="success", outputs={"result": text})
        for step, text in zip(plan.steps, ("notes", "84"))
    ]
    state = COREState(user_input=REQUEST, plan=plan, step_results=results)
    state.eval_result = EvaluationResult(
        overall_status="success",
        confidence=0.9,
        meets_requirements=True,
        quality_score=0.9,
        feedback="",
        next_action="finalize",
    )

    assert COREGraph().conversation_node(state).response == "84"


def test_clear_question_is_not_ambiguous():
    detect = ComprehensionAgent().detect_ambiguities
    assert not detect(
        "A shop has 12 crates of 30 apples. It sells 40 apples and after that "
        "it gets 2 more crates. How many apples are left?"
    )
    assert detect("Read it")


def _atlas_gate(message, history=None):
    """Run comprehension on a request shaped by the ATLAS adapter."""
    context = {"persona": {"persona_soul": "You are Atlas. Help people reason."}}
    if history:
        context["conversation"] = {"history": history}
    state = COREState(
        user_input=compose_pipeline_input(message=message, context=context)
    )
    state.config.update(pipeline_run_config(original_message=message, context=context))
    reply = json.dumps(
        {"type": "task", "description": message, "confidence": 0.95, "ambiguities": []}
    )
    with _llm("comprehension", reply, []):
        return COREGraph().comprehension_node(state).gate_outcome


def test_atlas_wrapping_does_not_hide_a_vague_message():
    turns = [{"role": "assistant", "content": "Rain taps the window"}]

    assert _atlas_gate("Fix it") == "clarify"
    assert _atlas_gate("Make it shorter", history=turns) == "proceed"
