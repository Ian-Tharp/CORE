"""Unit tests for the ATLAS /pipeline adapter helpers."""

from app.models.core_state import COREState, EvaluationResult, PassPacket, UserIntent
from app.services.pipeline_adapter import (
    compose_pipeline_input,
    map_pipeline_response,
    persistable_pipeline_state,
    pipeline_run_config,
)

SECRET = "vault-secret-note-body-should-not-persist"


class TestComposePipelineInput:
    def test_includes_message_history_and_selected_sources_only(self):
        composed = compose_pipeline_input(
            message="Explain this note",
            context={
                "digital_brain_sources": [
                    {"path": "Plan.md", "content": SECRET, "truncated": False}
                ],
                "conversation": {
                    "history": [
                        {"role": "user", "content": "Which sources apply?"},
                        {"role": "assistant", "content": "Plan.md"},
                    ]
                },
                "operational": {"sender_id": "ian"},
                "unselected_vault": {"path": "secret.md", "content": "do-not-include"},
            },
            constraints={"source_attribution": "cite exact path"},
            tools_available=[],
        )

        assert "Explain this note" in composed
        assert "Plan.md" in composed
        assert SECRET in composed
        assert "Which sources apply?" in composed
        assert "cite exact path" in composed
        assert "do-not-include" not in composed
        assert "sender_id" not in composed

    def test_includes_bounded_persona_fields(self):
        composed = compose_pipeline_input(
            message="Hello",
            context={
                "persona": {
                    "persona_soul": "Hold the world up.",
                    "persona_voice": "Direct.",
                    "persona_values": "Care.",
                    "raw_docs": "should-not-dump",
                }
            },
            constraints={},
            tools_available=[],
        )
        assert "Hold the world up." in composed
        assert "Direct." in composed
        assert "should-not-dump" not in composed

    def test_truncates_oversized_source_content(self):
        composed = compose_pipeline_input(
            message="Summarize",
            context={
                "digital_brain_sources": [
                    {"path": "Long.md", "content": "q" * 8000, "truncated": False}
                ]
            },
            constraints={},
            tools_available=[],
        )
        assert "Long.md" in composed
        assert composed.count("q") <= 4000


class TestPipelineRunConfig:
    def test_empty_tools_disable_core_tools(self):
        config = pipeline_run_config(
            config={"temperature": 0.2},
            tools_available=[],
            constraints={"tier": "seedling"},
        )
        assert config["enable_tools"] is False
        assert config["temperature"] == 0.2
        assert config["atlas_constraints"] == {"tier": "seedling"}

    def test_listed_tools_enable_core_tools(self):
        config = pipeline_run_config(
            config={},
            tools_available=["file_ops"],
            constraints={},
        )
        assert config["enable_tools"] is True
        assert config["atlas_tools_available"] == ["file_ops"]


class TestPersistablePipelineState:
    def test_redacts_selected_source_bodies(self):
        state = COREState(
            user_input=f"Question\n\nPlan.md\n{SECRET}",
            config={
                "atlas_original_message": "Question",
                "atlas_selected_sources": [
                    {"path": "Plan.md", "content": SECRET, "truncated": False}
                ],
            },
        )
        snapshot = persistable_pipeline_state(state)
        dumped = str(snapshot)
        assert SECRET not in dumped
        assert "Plan.md" in dumped
        assert snapshot["user_input"] == "Question"
        assert SECRET in state.user_input

    def test_redacts_source_bodies_from_pass_packet(self):
        state = COREState(
            user_input=f"Question\n\nPlan.md\n{SECRET}",
            config={
                "atlas_original_message": "Question",
                "atlas_selected_sources": [
                    {"path": "Plan.md", "content": SECRET, "truncated": False}
                ],
                "inherited_context": f"inherited {SECRET}",
            },
        )
        state.intent = UserIntent(
            type="task",
            description="summarize",
            confidence=0.7,
            context_retrieved=f"Selected sources:\n{SECRET}",
        )
        state.pass_packet = PassPacket(
            selected_paths=["Plan.md"],
            context_retrieved=f"packet {SECRET}",
        )
        snapshot = persistable_pipeline_state(state)
        dumped = str(snapshot)
        assert SECRET not in dumped
        assert snapshot["pass_packet"]["selected_paths"] == ["Plan.md"]
        assert "Plan.md" in dumped


class TestMapPipelineResponse:
    def test_maps_eval_result_and_intent(self):
        state = COREState(
            user_input="hello",
            response="Hi there",
            execution_history=["comprehension", "conversation"],
            intent=UserIntent(
                type="conversation", description="greeting", confidence=0.91
            ),
            eval_result=EvaluationResult(
                overall_status="success",
                confidence=0.84,
                meets_requirements=True,
                quality_score=0.8,
                next_action="finalize",
            ),
        )
        state.current_node = "END"
        mapped = map_pipeline_response(state)
        assert mapped["result"] == "Hi there"
        assert mapped["confidence"] == 0.84
        assert mapped["next_action"] == "finalize"
        assert mapped["intent_type"] == "conversation"
        assert mapped["intent_confidence"] == 0.91
        assert mapped["execution_history"] == ["comprehension", "conversation"]

    def test_gate_refusal_asks_user(self):
        state = COREState(
            user_input="do the thing",
            response="I need a clearer request.",
            gate_outcome="clarify",
            gate_message="Which file?",
        )
        mapped = map_pipeline_response(state)
        assert mapped["next_action"] == "ask_user"
        assert mapped["result"] == "I need a clearer request."

    def test_cites_selected_paths_and_labels_missing_evidence(self):
        state = COREState(
            user_input="Explain this note",
            response="The note is about planning.",
            config={
                "atlas_selected_sources": [
                    {"path": "Plan.md", "content": SECRET, "truncated": False},
                    {"path": "Empty.md", "content": "", "truncated": False},
                ]
            },
        )
        mapped = map_pipeline_response(state)
        assert "Sources:" in mapped["result"]
        assert "- Plan.md" in mapped["result"]
        assert "- Empty.md (missing evidence)" in mapped["result"]
        assert SECRET not in mapped["result"]


def test_long_sources_never_push_out_the_rules():
    text = compose_pipeline_input(
        message="question",
        context={
            "digital_brain_sources": [
                {"path": f"{i}.md", "content": "x" * 9000} for i in range(8)
            ]
        },
        constraints={"tone": "plain"},
    )
    assert text.startswith("question")
    assert text.endswith(
        "Constraints:\n- tone: plain\n\nAllowed tools: none. Do not use tools."
    )
    assert len(text) <= 20000
