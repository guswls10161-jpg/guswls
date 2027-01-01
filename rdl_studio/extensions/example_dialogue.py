"""Example prompt customization. Does not affect strategy ranking or training."""

from intelligence.chat.dialogue import TOPIC, topic_for, compose as original

__all__ = ["TOPIC", "topic_for", "compose"]


def compose(req, topic):
    prompts = original(req, topic)
    if topic == "social":
        prompts[0]["content"] += "\n필요할 때만 간단한 예를 들어주세요."
    return prompts
