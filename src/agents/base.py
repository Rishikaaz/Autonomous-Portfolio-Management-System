"""Base agent abstractions and inter-agent message bus."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class AgentMessage:
    """Structured message passed between agents on the coordination bus."""

    day: int
    sender: str
    recipient: str
    topic: str
    payload: Dict[str, Any] = field(default_factory=dict)


class MessageBus:
    """Lightweight in-memory message bus with bounded history for auditability."""

    def __init__(self, keep_history: bool = True, max_history: int = 5000) -> None:
        self.keep_history = keep_history
        self.max_history = max_history
        self.messages: List[AgentMessage] = []
        self.total_messages_sent: int = 0

    def publish(self, msg: AgentMessage) -> None:
        self.total_messages_sent += 1
        if self.keep_history:
            if len(self.messages) >= self.max_history:
                self.messages.pop(0)
            self.messages.append(msg)
