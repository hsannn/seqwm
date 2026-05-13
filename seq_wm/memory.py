"""
Memory module for Agent Guide.
Stores persona, behavior list, and reflective memory (event, behavior, action) tuples.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class AgentMemory:
    persona: dict = field(default_factory=dict)
    behavior_list: List[str] = field(default_factory=list)
    reflective_memory: List[Tuple[str, str, str]] = field(default_factory=list)
    max_memory_size: int = 20

    def add_reflection(self, event: str, behavior: str, action: str):
        self.reflective_memory.append((event, behavior, action))
        if len(self.reflective_memory) > self.max_memory_size:
            self.reflective_memory = self.reflective_memory[-self.max_memory_size:]

    def get_recent_memories(self, n: int = 5) -> List[Tuple[str, str, str]]:
        return self.reflective_memory[-n:]

    def format_memory_for_prompt(self, n: int = 5) -> str:
        memories = self.get_recent_memories(n)
        if not memories:
            return "No previous interactions."
        lines = []
        for i, (event, behavior, action) in enumerate(memories, 1):
            lines.append(f"Round {i}: Event: {event} | Behavior: {behavior} | Action: {action}")
        return "\n".join(lines)

    def format_persona_for_prompt(self) -> str:
        if not self.persona:
            return "No persona defined."
        parts = []
        if "name" in self.persona:
            parts.append(f"Name: {self.persona['name']}")
        if "description" in self.persona:
            parts.append(f"Profile: {self.persona['description']}")
        return "\n".join(parts)
