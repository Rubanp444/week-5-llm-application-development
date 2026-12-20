from dataclasses import dataclass, field
from typing import Any

import tiktoken


@dataclass
class Conversation:
    model: str = "gpt-4o-mini"
    messages: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""

    def add(self, role: str, content: str) -> None:
        if role not in {"system", "user", "assistant"}:
            raise ValueError("Unsupported conversation role")
        self.messages.append({"role": role, "content": content})

    def _encoding(self):
        try:
            return tiktoken.encoding_for_model(self.model)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")

    def token_count(self, messages: list[dict[str, str]] | None = None) -> int:
        encoding = self._encoding()
        return sum(4 + len(encoding.encode(message.get("content", ""))) for message in (messages or self.messages)) + 2

    def fit_budget(self, summarizer: Any | None = None, system_budget: int = 500,
                   history_budget: int = 3000, output_budget: int = 1000) -> list[dict[str, str]]:
        system_messages = [m for m in self.messages if m["role"] == "system"]
        turns = [m for m in self.messages if m["role"] != "system"]
        system_text = "\n".join(m["content"] for m in system_messages)
        if system_messages and self.token_count(system_messages) > system_budget:
            system_text = self._encoding().decode(self._encoding().encode(system_text)[:system_budget * 3])
        available = max(1, history_budget - output_budget)
        recent: list[dict[str, str]] = []
        for message in reversed(turns):
            candidate = [message, *recent]
            if self.token_count(candidate) > available:
                break
            recent = candidate
        older = turns[:len(turns) - len(recent)]
        if older:
            old_text = "\n".join(f"{m['role']}: {m['content']}" for m in older)
            if summarizer:
                self.summary = summarizer(old_text)
            elif not self.summary:
                self.summary = old_text[:500] + "\n[Earlier details omitted]\n" + old_text[-1000:]
        result = ([{"role": "system", "content": system_text}] if system_text else [])
        if self.summary:
            result.append({"role": "system", "content": f"Earlier conversation summary: {self.summary}"})
        result.extend(recent)
        return result
