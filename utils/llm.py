"""LLM client factory + robust JSON parsing.

Provider-agnostic: any OpenAI-compatible endpoint works (local Ollama, OpenAI, Groq,
Together, vLLM). Configure via env (see config.py / .env.example). Structured outputs
are done with plain-text + defensive JSON parsing (no tool-calling), per spec.

MockChat is a genuine LangChain `BaseChatModel`, not a duck-typed stub: implementing
`_stream` means the mock emits real token callbacks, so LangGraph's token streaming,
the SSE `token` events and the UI all behave identically with BOOKRAG_MOCK_LLM=1.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Iterator, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

import config


class MockChat(BaseChatModel):
    """Deterministic, network-free stand-in for a chat model.

    Inspects the prompt to return the right shape for each pipeline node, so the whole
    LangGraph runs (and the streaming UI can be built/verified) with no API key.
    Enabled via BOOKRAG_MOCK_LLM=1.
    """

    model: str = "mock"
    latency: float = 0.15        # simulate a little latency so timings look real
    token_delay: float = 0.01    # per-token delay while streaming

    @property
    def _llm_type(self) -> str:
        return "bookrag-mock"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    # ---------------------------------------------------------------- content
    def _reply(self, messages: list[BaseMessage]) -> str:
        text = "\n".join(_content_of(m) for m in messages)
        low = text.lower()

        if "respond only with" in low and "rewritten_query" in low:
            q = _extract_after(text, "User query:") or "your question"
            general = any(w in q.lower() for w in ("hi", "hello", "hey", "thanks", "thank you",
                                                   "who made you", "what can you do", "how are you"))
            return json.dumps({"rewritten_query": q.strip(),
                               "route": "general" if general else "rag"})

        if "strict fact-checker" in low:
            return json.dumps({"is_grounded": True,
                               "reason": "All claims trace to the provided excerpts."})

        if "query expander" in low:
            base = _extract_after(text, "The rewritten query:") or "query"
            return f"{base} wealth investing returns risk strategy portfolio"

        if "summarise this conversation" in low:
            return "The user asked finance questions; answers were grounded in the corpus."

        # Generation / general answer.
        titles = re.findall(r"Source: ([^\(\n]+)", text)
        cite = f" Based on {titles[0].strip()}." if titles else ""
        return (
            "**[MOCK RESPONSE]** This is a placeholder answer generated without an LLM so the "
            "UI can be tested end-to-end." + cite + " Add a `GROQ_API_KEY` to `.env` (or set "
            "`BOOKRAG_MOCK_LLM=0`) to get real, grounded answers from the corpus."
        )

    # ---------------------------------------------------------------- BaseChatModel
    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Optional[CallbackManagerForLLMRun] = None,
                  **kwargs: Any) -> ChatResult:
        time.sleep(self.latency)
        message = AIMessage(content=self._reply(messages))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, messages: list[BaseMessage], stop: list[str] | None = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        time.sleep(self.latency)
        for token in re.findall(r"\S+\s*|\s+", self._reply(messages)):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            if self.token_delay:
                time.sleep(self.token_delay)
            yield chunk


def _content_of(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("content", ""))
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


def _extract_after(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx == -1:
        return ""
    return text[idx + len(marker):].splitlines()[0].strip()


def make_llm(model: str, temperature: float = 0.2):
    if config.MOCK_LLM:
        return MockChat(model=model)
    return ChatOpenAI(
        model=model,
        base_url=config.llm_base_url(),
        api_key=config.LLM_API_KEY,
        temperature=temperature,
        timeout=config.LLM_TIMEOUT,
        max_retries=1,
        # NOTE: uncomment if your endpoint needs an auth header:
        # default_headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
    )


def invoke_text(llm, messages: list[dict]) -> str:
    """Call the LLM with a list of {'role','content'} dicts; return the text."""
    return llm.invoke(messages).content.strip()


async def astream_text(llm, messages: list[dict]) -> str:
    """Stream the LLM and return the full text.

    Uses `.astream()` rather than `.invoke()` specifically so LangGraph emits real
    per-token `messages` events for the SSE layer — the tokens the UI types out are the
    tokens the model actually produced. Falls back to a single `ainvoke` if the model
    (or endpoint) cannot stream.
    """
    try:
        parts: list[str] = []
        async for chunk in llm.astream(messages):
            content = getattr(chunk, "content", "")
            if isinstance(content, str) and content:
                parts.append(content)
        if parts:
            return "".join(parts).strip()
    except Exception as e:  # noqa: BLE001 - endpoint may not support streaming
        print(f"[llm] streaming unavailable ({type(e).__name__}: {e}); falling back to invoke.")
    result = await llm.ainvoke(messages)
    return (result.content or "").strip()


_FENCE = re.compile(r"^```(?:json)?|```$", re.MULTILINE)


def parse_json(text: str, default: Any = None) -> Any:
    """Strip markdown fences / prose and parse the first JSON object. Defensive."""
    if not text:
        return default
    cleaned = _FENCE.sub("", text).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)  # grab first {...}
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return default
    return default
