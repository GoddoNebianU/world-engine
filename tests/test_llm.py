"""LLM 调用边界测试：校验失败后的修复重试、传输退避与重试耗尽。"""

from __future__ import annotations

import logging
import types
from typing import TYPE_CHECKING, override

import anyio
import pytest
from langchain_core.messages import AIMessage, UsageMetadata

import world_engine.llm as llm_module
from world_engine.config import LLMSettings
from world_engine.llm import DeepSeekClient, LLMFormatError, MissingAPIKeyError, uses_low_effort
from world_engine.schemas import (
    CondenseOutput,
    DeliberationOutput,
    DirectorOutput,
)
from world_engine.simulation.models import (
    SceneDecision,
    SimulateOutput,
)

if TYPE_CHECKING:
    from world_engine.llm import Messages


class _StubModel:
    """记录对话历史并按顺序返回预置的模型文本回复。"""

    def __init__(self, replies: list[str]) -> None:
        self._replies: list[str] = list(replies)
        self.conversations: list[Messages] = []

    async def ainvoke(self, messages: Messages) -> AIMessage:
        self.conversations.append(list(messages))
        return AIMessage(content=self._replies.pop(0))


class _UsageStubModel(_StubModel):
    """返回携带 token 用量与 DeepSeek 缓存命中统计的回复。"""

    def __init__(self, reply: str) -> None:
        super().__init__([reply])
        self._usage: UsageMetadata = UsageMetadata(
            input_tokens=100, output_tokens=40, total_tokens=140
        )
        self._token_usage: dict[str, int] = {
            "prompt_cache_hit_tokens": 4,
            "prompt_cache_miss_tokens": 96,
        }

    @override
    async def ainvoke(self, messages: Messages) -> AIMessage:
        self.conversations.append(list(messages))
        return AIMessage(
            content=self._replies.pop(0),
            usage_metadata=self._usage,
            response_metadata={"token_usage": self._token_usage},
        )


class _FlakyModel(_StubModel):
    """前 ``failures`` 次调用抛出传输异常，之后正常返回预置回复。"""

    def __init__(self, reply: str, failures: int) -> None:
        super().__init__([reply])
        self._failures: int = failures

    @override
    async def ainvoke(self, messages: Messages) -> AIMessage:
        self.conversations.append(list(messages))
        if self._failures > 0:
            self._failures -= 1
            msg = "瞬态网络错误"
            raise RuntimeError(msg)
        return AIMessage(content=self._replies.pop(0))


def _client(replies: list[str]) -> tuple[DeepSeekClient, _StubModel]:
    stub = _StubModel(replies)
    client = DeepSeekClient(LLMSettings(), model=stub)
    return client, stub


class _ModelNameSpy:
    """在 ChatOpenAI 构造边界记录传入的模型名称，不发起任何网络请求。"""

    def __init__(self) -> None:
        self.names: list[str] = []

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch) -> _ModelNameSpy:
        spy = cls()

        def record(model: str, **_kwargs: object) -> None:
            spy.names.append(model)

        monkeypatch.setattr(llm_module, "ChatOpenAI", record)
        return spy


def test_complete_retries_with_repair_then_succeeds() -> None:
    client, stub = _client(["不是 JSON", '{"thoughts": "修好了。", "intention": "做事。"}'])
    out = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert out == DeliberationOutput(thoughts="修好了。", intention="做事。")
    assert len(stub.conversations) == 2
    first, second = stub.conversations
    assert len(second) == len(first) + 2  # 失败输出 + 修复提示被追加进对话
    assert second[-2][0] == "assistant"
    assert second[-1][0] == "user"


def test_complete_raises_after_exhausting_attempts() -> None:
    client, stub = _client(["坏", "还坏", "仍坏", "再坏", "极坏"])
    with pytest.raises(LLMFormatError):
        _ = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert len(stub.conversations) == 5


def test_input_block_fails_fast_without_retry() -> None:
    blocked = (
        "The prompt could not be submitted. The prompt contains sensitive words that violate "
        "Google's Generative AI Prohibited Use policy."
    )
    client, stub = _client([blocked, '{"thoughts": "不该走到这里。", "intention": "无。"}'])
    with pytest.raises(LLMFormatError) as excinfo:
        _ = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert excinfo.value.kind == "input_block"
    assert len(stub.conversations) == 1  # 硬拦截是确定性失败，立即终止


def test_refusal_is_retried_fresh_without_feeding_it_back() -> None:
    repaired = '{"thoughts": "想。", "intention": "做。"}'
    client, stub = _client(["I cannot fulfill this request.", repaired])
    out = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert out.intention == "做。"
    assert len(stub.conversations) == 2
    assert stub.conversations[1] == [("user", "问")]  # 拒答文本不进对话上下文，原样重发


def test_refusal_exhausts_after_two_attempts() -> None:
    client, stub = _client(["I cannot assist with this.", "抱歉，我无法继续。"])
    with pytest.raises(LLMFormatError) as excinfo:
        _ = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert excinfo.value.kind == "refusal"
    assert len(stub.conversations) == 2


def test_empty_output_is_retried_fresh() -> None:
    client, stub = _client(["", '{"thoughts": "想。", "intention": "做。"}'])
    out = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert out.thoughts == "想。"
    assert len(stub.conversations) == 2


def test_error_payload_is_treated_as_refusal() -> None:
    client, _stub = _client(['{"error": "I cannot fulfill this request."}', "抱歉，无法生成。"])
    with pytest.raises(LLMFormatError) as excinfo:
        _ = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert excinfo.value.kind == "refusal"


def test_markdown_fenced_json_is_parsed() -> None:
    fenced = '```json\n{"thoughts": "想。", "intention": "做。"}\n```'
    client, stub = _client([fenced])
    out = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert out == DeliberationOutput(thoughts="想。", intention="做。")
    assert len(stub.conversations) == 1


def test_json_wrapped_in_prose_is_extracted() -> None:
    wrapped = '好的，这是结果：{"thoughts": "想。", "intention": "做。"} 完毕。'
    client, _stub = _client([wrapped])
    out = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert out.intention == "做。"


def test_transport_failures_back_off_before_raw_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 传输层异常原样重试且先行退避（1/2/4 秒封顶）；输出层修复不受退避影响。
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    flaky = _FlakyModel('{"thoughts": "想。", "intention": "做。"}', failures=2)
    monkeypatch.setattr(
        llm_module,
        "anyio",
        types.SimpleNamespace(
            sleep=fake_sleep, move_on_after=anyio.move_on_after, fail_after=anyio.fail_after
        ),
    )
    client = DeepSeekClient(LLMSettings(), model=flaky)

    out = anyio.run(client.complete, [("user", "问")], DeliberationOutput)

    assert out.intention == "做。"
    assert len(flaky.conversations) == 3  # 两次失败原样重试，无修复提示追加
    assert all(len(c) == 1 for c in flaky.conversations)
    assert slept == [1, 2]  # 第一、二次重试前各退避一档


def test_missing_api_key_raises_without_injected_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        _ = DeepSeekClient(LLMSettings())


def test_model_tiers_select_model_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    spy = _ModelNameSpy.install(monkeypatch)
    _ = DeepSeekClient(LLMSettings(model="main-model", light_model="light-model"))
    assert spy.names == ["main-model", "light-model"]


def test_light_model_defaults_to_main_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    spy = _ModelNameSpy.install(monkeypatch)
    single = LLMSettings(
        model="deepseek-chat",
        light_model=None,
        base_url="https://api.deepseek.com/v1",
    )
    _ = DeepSeekClient(single)
    assert spy.names == ["deepseek-chat", "deepseek-chat"]


def test_complete_logs_token_usage_with_cache_split(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="world_engine")
    stub = _UsageStubModel('{"thoughts": "想。", "intention": "做。"}')
    client = DeepSeekClient(LLMSettings(reasoning_effort="high"), model=stub)
    _ = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert any(
        "LLM 用量" in record.message
        and "schema=DeliberationOutput" in record.message
        and "effort=low" in record.message  # 想法蒸馏属机械型调用，走低思考档
        and "in=100" in record.message
        and "out=40" in record.message
        and "cache_hit=4" in record.message
        and "cache_miss=96" in record.message
        for record in caplog.records
    )


def test_mechanical_schemas_run_at_low_effort() -> None:
    for schema in (
        CondenseOutput,
        DeliberationOutput,
    ):
        assert uses_low_effort(schema)  # 复述/压缩/判定类走 low
    for schema in (DirectorOutput, SimulateOutput, SceneDecision):
        assert not uses_low_effort(schema)  # 叙事与判定保持配置档


def test_complete_stays_silent_without_usage_report(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="world_engine")
    client, _stub = _client(['{"thoughts": "想。", "intention": "做。"}'])
    _ = anyio.run(client.complete, [("user", "问")], DeliberationOutput)
    assert not any("LLM 用量" in record.message for record in caplog.records)


class _HungModel(_StubModel):
    """模拟连接建立后没有响应。"""

    @override
    async def ainvoke(self, messages: Messages) -> AIMessage:
        self.conversations.append(list(messages))
        await anyio.sleep_forever()
        raise AssertionError


@pytest.mark.parametrize("budget", ["request", "total"])
def test_timeout_stops_hung_model(monkeypatch: pytest.MonkeyPatch, budget: str) -> None:
    monkeypatch.setattr(
        llm_module, "_REQUEST_SECONDS" if budget == "request" else "_TOTAL_SECONDS", 0.01
    )
    monkeypatch.setattr(llm_module, "_MAX_ATTEMPTS", 1)
    model = _HungModel([])
    client = DeepSeekClient(LLMSettings(), model=model)
    with pytest.raises(LLMFormatError) as caught:
        _ = anyio.run(client.complete, [("user", "问。")], DeliberationOutput)
    assert caught.value.kind == "timeout"
    assert len(model.conversations) == 1
    assert ("总时限" in caught.value.detail) == (budget == "total")
