"""模型调用边界：将模型的原始输出校验并解析为 Pydantic 实例，或抛出结构化异常。

这是唯一与底层大模型直接交互的模块。下游代码只接收通过校验的 Pydantic 对象，
不直接接触原始 JSON；token 用量统计与缓存命中日志也在此统一处理。
"""  # allow: SIZE_OK — 模型调用与重试边界集中地。

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeGuard, TypeVar, cast, override

import anyio
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from world_engine.schemas import (
    CondenseOutput,
    DeliberationOutput,
)

if TYPE_CHECKING:
    from world_engine.config import LLMSettings

_ = load_dotenv()

_log = logging.getLogger("world_engine")


_LOW_EFFORT_SCHEMAS: Final[set[type[BaseModel]]] = {
    CondenseOutput,
    DeliberationOutput,
}


def uses_low_effort(schema: type[BaseModel]) -> bool:
    """判断指定的输出模型是否使用 low 思考档位。"""
    return schema in _LOW_EFFORT_SCHEMAS


type Messages = list[tuple[str, str]]

T = TypeVar("T", bound=BaseModel)

_MAX_ATTEMPTS: int = 5
_REQUEST_SECONDS = 65
_TOTAL_SECONDS = 150

# 上游安全层拒绝作答时的重发上限：拒答与空输出都可能是偶发的，原样重发一次换个机会；
# 提示词被硬拦截则是确定性的，重发只会重复被拒，因此立即失败。
_MAX_REJECT_ATTEMPTS: int = 2

# 网络或接口异常重试前的退避等待时间（秒）：按 1/2/4 秒递增后封顶，留出瞬时故障恢复时间。
_BACKOFF_SECONDS: Final[tuple[int, ...]] = (1, 2, 4, 4)

_REPAIR_PROMPT = """输出不符合要求：{error}
请重新输出符合要求的单个 JSON 对象，不要包含解释文字或 Markdown 代码块。"""

# 提示词被上游安全策略硬拦截时，接口会把这段固定文案当作正文返回。
_BLOCK_MARKERS: Final[tuple[str, ...]] = (
    "could not be submitted",
    "Prohibited Use policy",
    "generative-ai/use-policy",
)

# 模型拒绝作答时的常见开头；仅当回复很短且不含 JSON 结构时才据此判定，避免误伤正文里的台词。
_REFUSAL_MARKERS: Final[tuple[str, ...]] = (
    "I cannot",
    "I can't",
    "I'm sorry",
    "I am unable",
    "I will not",
    "无法",
    "不能生成",
    "抱歉",
    "拒绝",
)

_REFUSAL_MAX_CHARS: Final[int] = 200

# Markdown 代码围栏：部分网关会无视 JSON 模式的要求，仍把 JSON 包在 ``` 里返回。
_FENCE: Final[re.Pattern[str]] = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.DOTALL)


class LLMClient(Protocol):
    """将提示消息发送给模型并解析为指定 Pydantic 实例的客户端协议。"""

    async def complete(self, messages: Messages, schema: type[T]) -> T:
        """调用模型并按 schema 校验输出；若格式不符则附带错误信息重试。"""
        ...


class ChatModel(Protocol):
    """``complete`` 所依赖的最小聊天模型接口，方便测试时注入桩对象。"""

    async def ainvoke(self, messages: Messages) -> AIMessage:
        """接收 ``(角色, 文本)`` 消息列表并返回模型回复。"""
        ...


@dataclass(frozen=True, slots=True)
class MissingAPIKeyError(Exception):
    """未设置所需的 API Key 环境变量。"""

    env_var: str

    @override
    def __str__(self) -> str:
        return f"环境变量 {self.env_var} 未设置"


@dataclass(frozen=True, slots=True)
class LLMFormatError(Exception):
    """模型在用尽所有重试次数后仍未能返回符合 schema 要求的输出。

    ``kind`` 区分具体成因：``format`` 为格式或字段校验失败，``input_block`` 为提示词被上游
    安全策略硬拦截，``refusal`` 为模型拒绝作答，``empty`` 为返回空内容。
    """

    schema_name: str
    detail: str
    kind: str = "format"

    @override
    def __str__(self) -> str:
        if self.kind == "transport":
            return f"{self.schema_name} 传输失败：{self.detail}"
        if self.kind == "timeout":
            return f"{self.schema_name} 调用超时：{self.detail}"
        if self.kind == "format":
            return f"{self.schema_name} 校验失败：{self.detail}"
        return f"{self.schema_name} 调用被拒绝（{self.kind}）：{self.detail}"


class _LangChainModel:
    """将 ChatOpenAI 适配为 ChatModel 接口：接收元组列表，返回 AIMessage。"""

    def __init__(self, model: ChatOpenAI) -> None:
        self._inner: ChatOpenAI = model

    async def ainvoke(self, messages: Messages) -> AIMessage:
        return await self._inner.ainvoke(_to_lc_messages(messages))


def _to_lc_messages(messages: Messages) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for role, text in messages:
        match role:
            case "system":
                converted.append(SystemMessage(content=text))
            case "user":
                converted.append(HumanMessage(content=text))
            case "assistant":
                converted.append(AIMessage(content=text))
            case _:
                msg = f"未知消息角色：{role}"
                raise ValueError(msg)
    return converted


class DeepSeekClient:
    """使用 JSON 模式调用模型并校验为目标 schema，支持带报错信息的自动修复重试。"""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        model: ChatModel | None = None,
    ) -> None:
        """初始化 JSON 模式的模型客户端；``model`` 参数供测试注入桩对象。"""
        self._base_effort: str | None = settings.reasoning_effort
        self._light_effort: str | None = "low" if settings.reasoning_effort is not None else None
        self._standard: ChatModel
        self._light: ChatModel
        if model is not None:
            self._standard = model
            self._light = model
            return
        env_var = "OPENAI_API_KEY"
        api_key = os.getenv(env_var)
        if api_key is None:
            raise MissingAPIKeyError(env_var)

        def build(model_name: str, effort: str | None) -> _LangChainModel:
            return _LangChainModel(
                ChatOpenAI(
                    model=model_name,
                    max_retries=0,
                    timeout=float(_REQUEST_SECONDS),
                    base_url=settings.base_url,
                    reasoning_effort=effort,
                    model_kwargs={"response_format": {"type": "json_object"}},
                )
            )

        self._standard = build(settings.model, settings.reasoning_effort)
        self._light = build(settings.light_model or settings.model, self._light_effort)

    async def complete(self, messages: Messages, schema: type[T]) -> T:
        """将模型输出的 JSON 解析为 ``schema`` 实例，失败时自动重试。

        重试分为三类情况：若是网络或接口异常，等待退避时间后按原消息重发，不污染对话上下文；
        若是 JSON 解析或字段校验失败，则将报错信息追加到对话末尾，让模型定向修正输出；
        若是被上游拒绝作答，则原样重发一次——把拒答文本当作上一轮回答喂回给模型只会让它继续
        拒答，因此这类失败绝不写入对话上下文。
        只有在所有重试次数用尽后才会抛出 ``LLMFormatError``，并汇总打印一条告警日志。
        """
        with anyio.move_on_after(_TOTAL_SECONDS):
            return await self._complete(messages, schema)
        raise LLMFormatError(schema.__name__, "模型调用超过总时限", "timeout")

    async def _complete(self, messages: Messages, schema: type[T]) -> T:
        conversation: Messages = list(messages)
        light = uses_low_effort(schema)
        chat = self._light if light else self._standard
        effort = self._light_effort if light else self._base_effort
        detail = "未发起任何请求"
        kind = "format"
        failures: list[str] = []
        rejects = 0
        for attempt in range(_MAX_ATTEMPTS):
            try:
                with anyio.fail_after(_REQUEST_SECONDS):
                    message: AIMessage = await chat.ainvoke(conversation)
            except Exception as err:  # noqa: BLE001
                # 网络或接口瞬时异常：等待退避后原样重试（CancelledError 不会被 Exception 捕获）。
                kind = "timeout" if isinstance(err, TimeoutError) else "transport"
                detail = f"{type(err).__name__}: {err}"
                failures.append(detail)
                if attempt < _MAX_ATTEMPTS - 1:
                    await anyio.sleep(_BACKOFF_SECONDS[min(attempt, len(_BACKOFF_SECONDS) - 1)])
                continue
            _log_usage(schema, effort, message)
            text = _content_to_text(message)
            rejected = _rejection(text)
            if rejected is not None:
                kind = rejected
                detail = _rejection_detail(rejected, text)
                failures.append(detail)
                rejects += 1
                # 硬拦截是确定性的；拒答与空输出再多给一次机会。
                if rejected == "input_block" or rejects >= _MAX_REJECT_ATTEMPTS:
                    break
                continue
            try:
                return schema.model_validate_json(_clean_json(text))
            except (ValidationError, json.JSONDecodeError) as err:
                kind = "format"
                detail = str(err)
                failures.append(f"{type(err).__name__}: {detail}")
                conversation.append(("assistant", text))
                conversation.append(("user", _REPAIR_PROMPT.format(error=err)))
        if failures:
            _log.warning(
                "模型输出重试耗尽 schema=%s attempts=%d kind=%s failures=%s",
                schema.__name__,
                len(failures),
                kind,
                failures,
            )
        raise LLMFormatError(schema.__name__, detail, kind)


def _rejection(text: str) -> str | None:
    """识别上游拒绝作答：返回 ``input_block`` / ``refusal`` / ``empty``，正常正文返回 ``None``。"""
    stripped = text.strip()
    if not stripped:
        return "empty"
    if any(marker in stripped for marker in _BLOCK_MARKERS):
        return "input_block"
    payload = _as_json_object(stripped)
    if payload is not None and len(payload) == 1 and "error" in payload:
        return "refusal"
    if (
        len(stripped) <= _REFUSAL_MAX_CHARS
        and "{" not in stripped
        and any(marker in stripped for marker in _REFUSAL_MARKERS)
    ):
        return "refusal"
    return None


def _rejection_detail(kind: str, text: str) -> str:
    """把一次拒绝压缩成一行可读的说明，避免把整段拒答文案塞进日志。"""
    head = " ".join(text.split())[:100]
    match kind:
        case "input_block":
            return f"提示词被上游安全策略拦截：{head}"
        case "empty":
            return "模型返回空内容（推理档位可能耗尽输出预算）"
        case _:
            return f"模型拒绝作答：{head}"


def _clean_json(text: str) -> str:
    """剥离 Markdown 代码围栏并截出首个 JSON 对象，兼容网关的额外包装。"""
    stripped = text.strip()
    if stripped.startswith("```"):
        fenced = _FENCE.search(stripped)
        if fenced is not None:
            stripped = fenced.group(1).strip()
    if stripped.startswith("{"):
        return stripped
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        return stripped
    candidate = stripped[start : end + 1]
    return candidate if _as_json_object(candidate) is not None else stripped


def _as_json_object(text: str) -> dict[str, object] | None:
    """尝试把文本解析成 JSON 对象；不是对象时返回 ``None``。"""
    try:
        payload = cast("object", json.loads(text))
    except json.JSONDecodeError:
        return None
    return payload if _string_map(payload) else None


def _log_usage(schema: type[BaseModel], effort: str | None, message: AIMessage) -> None:
    """记录单次模型调用的 token 用量；若接口未返回用量信息则直接跳过。"""
    usage = message.usage_metadata
    if usage is None:
        return
    hit, miss = _cache_tokens(usage, message.response_metadata)
    _log.info(
        "LLM 用量 schema=%s effort=%s in=%s out=%s cache_hit=%s cache_miss=%s",
        schema.__name__,
        effort if effort is not None else "默认",
        _int_or_none(_field(usage, "input_tokens")),
        _int_or_none(_field(usage, "output_tokens")),
        hit if hit is not None else "未知",
        miss if miss is not None else "未知",
    )


def _cache_tokens(
    usage: object, response_metadata: dict[str, object]
) -> tuple[int | None, int | None]:
    """提取 DeepSeek 前缀缓存的命中与未命中 token 数；接口未返回时为 ``None``。"""
    details = _field(usage, "input_token_details")
    hit = _int_or_none(_field(details, "cache_read")) if details is not None else None
    raw = response_metadata.get("token_usage")
    miss: int | None = None
    if _string_map(raw):
        hit = hit if hit is not None else _int_or_none(raw.get("prompt_cache_hit_tokens"))
        miss = _int_or_none(raw.get("prompt_cache_miss_tokens"))
    return hit, miss


def _field(source: object, key: str) -> object | None:
    if _string_map(source):
        return source.get(key)
    return getattr(source, key, None)


def _string_map(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _content_to_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return repr(content)
