"""skill_lib — regex-based slicing of the SKILL.md library artifact."""

from .render import extract_card, extract_cards, list_card_ids, read_skill_md

__all__ = [
    "read_skill_md",
    "extract_card",
    "extract_cards",
    "list_card_ids",
]