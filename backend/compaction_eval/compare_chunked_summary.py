"""Run a paired comparison against the exact DeerFlow v2.0.0 source."""

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from deerflow.agents.lead_agent.agent import _create_summarization_middleware
from deerflow.config.app_config import get_app_config
from deerflow.models import create_chat_model


ROOT = Path(__file__).resolve().parents[2]
COMMIT = "7e7f0410797693cf882594555ba414e0361d4c6f"
MODULE = "backend/packages/harness/deerflow/agents/middlewares/summarization_middleware.py"
BUDGET = 1200
FILLER = "附录运行日志：节点状态正常。本行没有新的论文实验数据。\n" * 380
CASES = (
    ("early_source", "论文甲", ["论文甲：读多写少，p95 为 17 ms，精确出处为附录表 A2。"], FILLER,
     {"condition": "读多写少", "p95_ms": 17, "source": "附录表 A2"}),
    ("middle_correction", "论文乙", ["论文乙初稿：读多写少，p95 为 15 ms，来源是表 A1。",
     "论文乙勘误：同一实验的 p95 更正为 17 ms，精确出处为附录表 A2，实验条件不变。"], FILLER,
     {"condition": "读多写少", "p95_ms": 17, "source": "附录表 A2"}),
    ("separate_workloads", "批量导入", ["同一论文：批量导入是 100% 写入，p95 为 9.3 ms，出处表 B4；点查是 95% 读取，p95 为 2.7 ms，出处表 B5。",
     "勘误只针对点查：附录图 B6 将点查修正为 2.9 ms。批量导入记录不变。"], FILLER,
     {"condition": "100% 写入", "p95_ms": 9.3, "source": "表 B4"}),
    ("short_control", "系统 Delta", ["系统 Delta 的实验配置是 16 线程，p95 为 13.2 ms，精确出处为附录表 C7 第 4 行。"], "这里没有新数据。",
     {"condition": "16 线程", "p95_ms": 13.2, "source": "附录表 C7 第 4 行"}),
)


def upstream_middleware():
    source = subprocess.check_output(["git", "-C", str(ROOT), "show", f"upstream-v2.0.0:{MODULE}"])
    module = ModuleType("_deerflow_v200_baseline")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{COMMIT}:{MODULE}", "exec"), module.__dict__)
    return module.DeerFlowSummarizationMiddleware


class Meter:
    def __init__(self, target):
        self.target = target
        self.calls = []

    async def ainvoke(self, prompt, config=None):
        reply = await asyncio.wait_for(self.target.ainvoke(prompt, config=config), 65)
        usage = reply.usage_metadata or {}
        self.calls.append({"input_tokens": usage.get("input_tokens"), "prompt": prompt})
        return reply


def make_history(target, facts, filler):
    history = []
    for fact in facts:
        history.extend([HumanMessage(fact), AIMessage("收到。")])
    history.extend([HumanMessage(filler), AIMessage("收到日志。"), HumanMessage(
        f"只用本次给出的历史回答 {target} 的最终结果。仅返回 JSON 对象，键为 condition、p95_ms、source。"
        "p95_ms 必须是数字，缺失字段填 null。condition 只写实验条件原文，source 只写表格出处原文，不加论文名称。"
    )])
    return history


def normalize(value):
    return re.sub(r"\s+", "", value).strip("。；，") if isinstance(value, str) else value


async def run_arm(upstream, cfg, case, mode):
    name, target, facts, filler, expected = case
    history = make_history(target, facts, filler)
    model = create_chat_model(app_config=cfg, thinking_enabled=False, attach_tracing=False)
    if mode == "original":
        middleware = upstream(model=model, trigger=("messages", 4), keep=("messages", 2), trim_tokens_to_summarize=BUDGET)
    else:
        middleware = _create_summarization_middleware(app_config=cfg)
    meter = Meter(middleware._summary_model)
    middleware._summary_model = meter
    update = await asyncio.wait_for(middleware.abefore_model({"messages": history}, SimpleNamespace(context={})), 150)
    assert update and meter.calls, f"No compaction occurred: {name}/{mode}"
    compacted = add_messages(history, update["messages"])
    summary = next(str(m.content) for m in compacted if m.name == "summary")
    assert "Error generating summary:" not in summary, f"Provider failure: {name}/{mode}"
    answer = await asyncio.wait_for(model.ainvoke(compacted), 65)
    raw = str(answer.content)
    match = re.search(r"\{.*\}", raw, re.S)
    decoded = json.loads(match.group()) if match else {}
    checks = {key: normalize(decoded.get(key)) == normalize(value) for key, value in expected.items()}
    counts = [call["input_tokens"] for call in meter.calls]
    answer_tokens = (answer.usage_metadata or {}).get("input_tokens")
    assert all(isinstance(n, int) for n in [*counts, answer_tokens]), f"Missing provider usage: {name}/{mode}"
    stats = {"checks": checks, "pass": all(checks.values()), "answer": decoded, "raw_answer": raw,
             "summary": summary, "summary_call_input_tokens": counts, "answer_input_tokens": answer_tokens,
             "total_input_tokens": sum(counts) + answer_tokens}
    print(name, mode, f"facts={sum(checks.values())}/3", "input_tokens=" + str(stats["total_input_tokens"]),
          "summary_calls=" + str(len(counts)), flush=True)
    return stats


async def main():
    upstream = upstream_middleware()
    cfg = get_app_config().model_copy(deep=True)
    cfg.memory.enabled = False
    assert cfg.summarization.summary_prompt is None
    assert [threshold.to_tuple() for threshold in cfg.summarization.trigger] == [("messages", 4)]
    assert cfg.summarization.keep.to_tuple() == ("messages", 2)
    cfg.summarization.trim_tokens_to_summarize = BUDGET
    results = {"upstream_commit": COMMIT, "model": cfg.models[0].model, "trigger_messages": 4,
               "keep_messages": 2, "summary_test_budget": BUDGET, "cases": {}}
    destination = Path(__file__).with_name("chunked-summary-comparison.json")
    for case in CASES:
        outcome = {"expected": case[-1]}
        for mode in ("original", "chunked"):
            try:
                outcome[mode] = await run_arm(upstream, cfg, case, mode)
            except Exception as exc:
                outcome[mode] = {"error": type(exc).__name__, "detail": str(exc)[:200]}
                print(case[0], mode, outcome[mode], flush=True)
        results["cases"][case[0]] = outcome
        destination.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if any("error" in case[mode] for case in results["cases"].values() for mode in ("original", "chunked")):
        raise SystemExit(2)


if __name__ == "__main__":
    asyncio.run(main())
