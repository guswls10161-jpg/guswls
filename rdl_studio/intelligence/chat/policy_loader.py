"""Resolve the configured prompt policy once when the language worker starts.

Only the local operator sets RDL_DIALOGUE_MODULE. User input is never imported.
"""

from dataclasses import dataclass
from importlib import import_module
from inspect import isfunction, iscoroutinefunction, signature
import os
from types import ModuleType

from . import dialogue

DEFAULT = "intelligence.chat.dialogue"


@dataclass(frozen=True)
class DialoguePolicy:
    module: ModuleType
    topic_prompt: str

    @property
    def name(self):
        return self.module.__name__

    def topic_for(self, message, context, prediction):
        value = self.module.topic_for(message, context, prediction)
        if value not in ("social", "board"):
            raise ValueError(f"{self.name}.topic_for must return social or board")
        return value

    def compose(self, req, topic):
        rows = self.module.compose(req, topic)
        if not isinstance(rows, list) or len(rows) < 2 or len(rows) % 2:
            raise ValueError(f"{self.name}.compose must return system, history pairs, user")
        for index, row in enumerate(rows):
            expected = "system" if index == 0 else "user" if index % 2 else "assistant"
            if (
                not isinstance(row, dict)
                or row.get("role") != expected
                or not isinstance(row.get("content"), str)
                or not row["content"].strip()
            ):
                raise ValueError(f"{self.name}.compose invalid {expected} message at {index}")
        return rows


def load_policy(name=None):
    name = (name or os.getenv("RDL_DIALOGUE_MODULE") or DEFAULT).strip()
    if not all(part.isidentifier() for part in name.split(".")):
        raise ValueError("RDL_DIALOGUE_MODULE must be a dotted Python module name")
    module = import_module(name)
    for attr, count in (("compose", 2), ("topic_for", 3)):
        callback = getattr(module, attr, None)
        if not isfunction(callback) or iscoroutinefunction(callback):
            raise TypeError(f"{name}.{attr} must be a synchronous function")
        try:
            signature(callback).bind(*([None] * count))
        except TypeError as err:
            raise TypeError(f"{name}.{attr} needs {count} positional arguments") from err
    prompt = getattr(module, "TOPIC", dialogue.TOPIC)
    if not isinstance(prompt, str) or not prompt.strip():
        raise TypeError(f"{name}.TOPIC must be a nonempty string")
    return DialoguePolicy(module, prompt)


def selfcheck():
    policy = load_policy()
    for label, question in (("A", "안녕하세요"), ("B", "배선 비용은 어떻게 계산해?")):
        ctx = {"이전 대화": []}
        topic = policy.topic_for(question, ctx, label)
        policy.compose({"message": question, "context": ctx}, topic)
    return policy.name


if __name__ == "__main__":
    print("Dialogue policy ready:", selfcheck())
