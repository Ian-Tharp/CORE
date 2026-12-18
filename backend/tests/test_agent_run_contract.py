"""
What an agent run must keep doing across LangChain upgrades.

Each of these changed in LangChain 1.x without an import error. The agent graph
is the real one; only the LLM, the tools and the database are fake.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from app.models.agent_models import AgentConfig
from app.services.agent_factory_service import AgentFactoryService
from app.services.agent_response_service import AgentResponseService

CONFIG = AgentConfig(
    agent_id="agent-a",
    agent_name="A",
    agent_type="task_agent",
    display_name="A",
    system_prompt="You are a helpful test agent.",
)


class RecordingLLM(GenericFakeChatModel):
    seen: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _tool_call(i: int) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": "look", "args": {}, "id": f"call-{i}"}]
    )


async def _run(replies, tool_result="seen"):
    """Run the factory's agent: (messages it returned, inputs the LLM saw)."""

    async def look():
        return tool_result

    tool = StructuredTool.from_function(coroutine=look, name="look", description="Look")
    mcp = MagicMock(get_tools_for_agent=AsyncMock(return_value=[tool]))
    llm = RecordingLLM(messages=iter(replies), seen=[])
    with patch(
        "app.services.agent_factory_service.get_agent_mcp_service", return_value=mcp
    ), patch(
        "app.services.agent_factory_service.get_agent",
        new=AsyncMock(return_value=CONFIG),
    ):
        factory = AgentFactoryService(llm=MagicMock())
        with patch.object(factory, "_create_llm_for_agent", return_value=llm):
            instance = await factory.get_agent("agent-a")
    result = await instance.agent.ainvoke(
        {"messages": [{"role": "user", "content": "go"}]}
    )
    return result["messages"], llm.seen


@pytest.mark.asyncio
async def test_agent_that_keeps_calling_tools_is_stopped():
    messages, seen = await _run(_tool_call(i) for i in range(100))
    assert len(seen) == 13
    assert isinstance(messages[-1], AIMessage) and messages[-1].text


@pytest.mark.asyncio
async def test_text_tool_results_reach_the_model_as_one_string():
    blocks = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    _, seen = await _run([_tool_call(1), AIMessage("done")], tool_result=blocks)
    [tool_message] = [m for m in seen[-1] if isinstance(m, ToolMessage)]
    assert tool_message.content == "a\nb"


@pytest.mark.asyncio
async def test_tool_results_with_images_are_not_flattened():
    blocks = [
        {"type": "text", "text": "a"},
        {"type": "image", "base64": "aGk=", "mime_type": "image/png"},
    ]
    _, seen = await _run([_tool_call(1), AIMessage("done")], tool_result=blocks)
    [tool_message] = [m for m in seen[-1] if isinstance(m, ToolMessage)]
    assert tool_message.content == blocks


@pytest.mark.asyncio
async def test_reply_made_of_content_blocks_is_posted_as_text():
    """Models served by OpenAI's Responses API answer with a list of blocks."""
    messages = [
        _tool_call(1),
        ToolMessage("seen", name="look", tool_call_id="call-1"),
        AIMessage([{"type": "text", "text": "All good."}]),
    ]
    instance = SimpleNamespace(
        agent=SimpleNamespace(ainvoke=AsyncMock(return_value={"messages": messages}))
    )
    factory = SimpleNamespace(get_agent=AsyncMock(return_value=instance))
    with patch(
        "app.services.agent_response_service.get_agent_factory", return_value=factory
    ):
        service = AgentResponseService()
    service._start_typing_if_from_discord = AsyncMock()
    service._post_agent_response = AsyncMock()
    await service._invoke_agent_and_respond(
        CONFIG, "general", {"recent_messages": [], "trigger_message_id": "m"}
    )
    posted = service._post_agent_response.await_args.kwargs
    assert posted["content"] == "All good."
    assert posted["tools_used"] == [{"name": "look"}]
