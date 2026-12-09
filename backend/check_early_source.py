from langchain_core.messages import AIMessage, HumanMessage

from deerflow.agents.lead_agent.agent import _create_summarization_middleware
from deerflow.config.app_config import get_app_config

config = get_app_config()
middleware = _create_summarization_middleware(app_config=config)

early = HumanMessage(content="论文更正：p95 是 17 ms，出处是附录表 A2。")
reply = AIMessage(content="收到，已记录。")
late = HumanMessage(content="附录日志：这一行与实验指标无关。\n" * 50000)

history = [early, reply, late]
full_prompt, parts = middleware._summary_plan(history)
retained = parts or [full_prompt]
budget = config.summarization.trim_tokens_to_summarize
prompt_has_source = any("附录表 A2" in part for part in retained)
print("准备总结的历史有多少 Token：", middleware.token_counter(history))
print("摘要输入最多允许多少 Token：", budget)
print("分成了多少段：", len(retained))
print("待送入模型的片段里还找得到 A2：", prompt_has_source)
assert prompt_has_source
if parts:
    from langchain_core.messages import get_buffer_string

    assert "".join(parts) == get_buffer_string(history)
    assert all(middleware._count_summary_tokens(part) <= budget // 2 for part in parts)

import asyncio
from types import SimpleNamespace


class FakeSummaryModel:
    def __init__(self):
        self.prompts = []

    async def ainvoke(self, prompt, config=None):
        self.prompts.append(prompt)
        return SimpleNamespace(text=f"测试摘要第 {len(self.prompts)} 段")


async def check_chunked_summary():
    test_history = [
        HumanMessage(content="论文初稿记录：p95 是 15 ms。"),
        AIMessage(content="收到。"),
        HumanMessage(content="后来更正：p95 是 17 ms，出处是附录表 A2。"),
        HumanMessage(content="附录日志：这行和实验指标无关。\n" * 400),
    ]

    middleware.trim_tokens_to_summarize = 600
    fake_model = FakeSummaryModel()
    middleware._summary_model = fake_model

    final_summary = await middleware._asummarize_with(test_history)

    print("模型被调用了几次：", len(fake_model.prompts))
    print("有一次调用看到了 A2：", any(
        "附录表 A2" in prompt for prompt in fake_model.prompts
    ))
    print("第二次调用带上了第一段摘要：", (
        len(fake_model.prompts) > 1
        and "测试摘要第 1 段" in fake_model.prompts[1]
    ))
    print("最终交回的摘要：", final_summary)
    assert len(fake_model.prompts) > 1
    assert any("附录表 A2" in prompt for prompt in fake_model.prompts)
    assert "测试摘要第 1 段" in fake_model.prompts[1]
    assert all(middleware._count_summary_tokens(prompt) <= 600 for prompt in fake_model.prompts)

    class TimeoutOnSecondChunk(FakeSummaryModel):
        async def ainvoke(self, prompt, config=None):
            result = await super().ainvoke(prompt, config=config)
            if len(self.prompts) == 2:
                raise TimeoutError("test timeout on the second chunk")
            return result

    middleware._summary_model = failing_model = TimeoutOnSecondChunk()
    state = {"messages": test_history + [AIMessage(content="已收到日志。"), HumanMessage(content="继续处理。")]}
    original = [message.content for message in state["messages"]]
    update = await middleware.abefore_model(state, SimpleNamespace(context={}))
    assert update is None and len(failing_model.prompts) == 2
    assert [message.content for message in state["messages"]] == original
    print("第二段超时后保留原消息：", True)


asyncio.run(check_chunked_summary())