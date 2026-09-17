"""actor — composes the system prompt then delegates to the XSkill-derived tool loop."""

from .compose import compose

__all__ = ["compose"]