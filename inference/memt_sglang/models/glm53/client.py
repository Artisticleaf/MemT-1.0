"""GLM tokenizer, response parser and MemT-1.0 session client."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from memt_sglang.client import MemTSession, NativeClient
from memt_sglang.client.chat_format import ChatFormat


class GLMChatFormat(ChatFormat):
    encoding = "glm53-text-v1"

    def __init__(self, tokenizer, adapter_identity, reasoning_effort):
        super().__init__(
            tokenizer, chat_template_kwargs={"reasoning_effort": reasoning_effort}
        )
        self.adapter_identity = adapter_identity
        header = self.prefix([{"role": "user", "content": ""}])
        self.header = header[
            : header.index(tokenizer.convert_tokens_to_ids("<|user|>"))
        ]

    def replay(self, ids, *, has_memory):
        ids = super().replay(ids, has_memory=has_memory)
        if has_memory and ids[: len(self.header)] == self.header:
            return ids[len(self.header) :]
        return ids

    def query(self, turns, *, system=None, tools=None, has_memory=False):
        ids = super().query(turns, system=system, tools=tools, has_memory=has_memory)
        return self.replay(ids, has_memory=has_memory)

    def document(self, value, *, has_memory=False):
        return self.replay(super().document(value), has_memory=has_memory)

    @property
    def identity(self):
        return self.adapter_identity


class GLMResponseParser:
    def __init__(self, chat_format):
        self.format = chat_format

    def parse(self, ids, prompt, *, thinking=None, tools=None):
        tokenizer = self.format.tokenizer
        ids = list(ids)
        if ids and ids[-1] in self.format.eos_token_ids:
            ids.pop()
        # Split at the reserved token ID. A literal "</think>" can occur in reasoning.
        end = tokenizer.convert_tokens_to_ids("</think>")
        if end in ids:
            split = ids.index(end)
            reasoning_ids, answer_ids = ids[:split], ids[split + 1 :]
        elif prompt and prompt[-1] == tokenizer.convert_tokens_to_ids("<think>"):
            reasoning_ids, answer_ids = ids, []
        else:
            reasoning_ids, answer_ids = [], ids
        reasoning = tokenizer.decode(reasoning_ids, skip_special_tokens=False)
        answer = tokenizer.decode(answer_ids, skip_special_tokens=False).strip()
        calls = []
        if tools and tokenizer.convert_tokens_to_ids("<tool_call>") in answer_ids:
            from sglang.srt.entrypoints.openai.protocol import Tool
            from sglang.srt.function_call.function_call_parser import FunctionCallParser

            parser = FunctionCallParser(
                [Tool(**t) for t in tools], "glm47", tokenizer=tokenizer
            )
            answer, parsed = parser.parse_non_stream(answer)
            for item in parsed:
                calls.append(
                    {
                        "id": "call_" + uuid4().hex,
                        "type": "function",
                        "function": {"name": item.name, "arguments": item.parameters},
                    }
                )
        message = {
            "role": "assistant",
            "content": answer,
            "reasoning_content": reasoning,
        }
        if calls:
            message["tool_calls"] = calls
        return (
            (
                f"<think>{reasoning}</think>{answer}"
                if thinking and reasoning
                else answer
            ),
            calls,
            message,
        )


def connect(
    url, adapter, *, tokenizer_path=None, reasoning_effort="low", **session_options
):
    from transformers import AutoTokenizer

    raw = (Path(adapter) / "memory.json").read_bytes()
    base = tokenizer_path or json.loads(raw)["backbone"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    fmt = GLMChatFormat(tokenizer, hashlib.sha256(raw).hexdigest(), reasoning_effort)
    return MemTSession(
        NativeClient(url), fmt, GLMResponseParser(fmt), **session_options
    )
