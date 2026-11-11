"""Dynamic Gemini model routing, API availability checking, and fallback management."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from config import TamyizSettings


class ModelTier(str, Enum):
    """Logical model routing tiers mapped to configured Gemini models."""

    FAST = "fast"          # Simple tasks: fast, economical Gemini model
    ROUTINE = "routine"    # Routine tasks: capable Flash model
    PRO = "pro"            # Complex reasoning: Gemini Pro model
    CODING = "coding"      # Complex coding & difficult analysis: Pro model
    REVIEW = "review"      # Final quality review / synthesis on complex tasks


@dataclass(frozen=True)
class ModelFallbackEvent:
    """Records when a model selection falls back due to availability or API limits."""

    agent_name: str
    requested_model: str
    selected_model: str
    reason: str


@dataclass
class ModelRouter:
    """Selects Gemini models by task complexity/role and handles availability fallbacks."""

    settings: TamyizSettings
    availability_checker: Callable[[str], bool] | None = None
    fallback_events: list[ModelFallbackEvent] = field(default_factory=list)
    _availability_cache: dict[str, bool] = field(default_factory=dict)

    def clear_events(self) -> None:
        """Clears recorded fallback events before a new task run."""
        self.fallback_events.clear()

    def _tier_to_configured_model(self, tier: ModelTier) -> Any:
        mapping = {
            ModelTier.FAST: self.settings.fast_model,
            ModelTier.ROUTINE: self.settings.routine_model,
            ModelTier.PRO: self.settings.pro_model,
            ModelTier.CODING: self.settings.coding_model,
            ModelTier.REVIEW: self.settings.review_model,
        }
        return mapping.get(tier, self.settings.routine_model)

    def is_model_available(self, model_or_obj: Any) -> bool:
        """Checks whether a Gemini model identifier is available on the configured API key."""
        if not isinstance(model_or_obj, str):
            # Custom BaseLlm instance injected directly (e.g., in tests)
            return True

        if model_or_obj in self._availability_cache:
            return self._availability_cache[model_or_obj]

        if self.availability_checker is not None:
            available = bool(self.availability_checker(model_or_obj))
            self._availability_cache[model_or_obj] = available
            return available

        # Default lightweight check: valid non-empty Gemini model name
        available = bool(model_or_obj.strip())
        self._availability_cache[model_or_obj] = available
        return available

    @staticmethod
    def fetch_live_api_models() -> set[str]:
        """Queries the Gemini API for models accessible to the active API key."""
        from google import genai

        client = genai.Client()
        names: set[str] = set()
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            names.add(raw_name.removeprefix("models/"))
        return names

    def resolve_model(
        self,
        *,
        agent_name: str,
        tier: ModelTier,
        fixed_override: Any = None,
    ) -> tuple[Any, str]:
        """Resolves the best available model for `agent_name` and `tier`.

        Returns:
            Tuple of `(model_or_llm_instance, human_readable_reason)`.
        """
        # If a custom BaseLlm object was passed in settings, preserve it directly.
        if fixed_override is not None and not isinstance(fixed_override, str):
            return fixed_override, f"Custom ADK BaseLlm instance ({getattr(fixed_override, 'model', 'custom')})"

        requested = self._tier_to_configured_model(tier)
        if not isinstance(requested, str):
            return requested, f"Tier '{tier.value}' configured with custom BaseLlm"

        if self.is_model_available(requested):
            return requested, f"Selected '{requested}' via '{tier.value}' tier"

        # Fallback chain when requested model is unavailable on this API key / quota
        for candidate in self.settings.fallback_models:
            cand_name = candidate if isinstance(candidate, str) else getattr(candidate, "model", str(candidate))
            if cand_name == requested:
                continue
            if self.is_model_available(candidate):
                event = ModelFallbackEvent(
                    agent_name=agent_name,
                    requested_model=requested,
                    selected_model=str(cand_name),
                    reason=f"Model '{requested}' unavailable; fell back to '{cand_name}'.",
                )
                self.fallback_events.append(event)
                return candidate, event.reason

        # Last resort: return routine_model
        fallback = self.settings.routine_model
        event = ModelFallbackEvent(
            agent_name=agent_name,
            requested_model=requested,
            selected_model=str(fallback),
            reason=f"No fallback candidate verified; defaulting to '{fallback}'.",
        )
        self.fallback_events.append(event)
        return fallback, event.reason

    def record_runtime_fallback(
        self,
        *,
        agent_name: str,
        failed_model: str,
        fallback_model: str,
        error_summary: str,
    ) -> ModelFallbackEvent:
        """Records a runtime fallback triggered by quota/rate-limit/model API errors."""
        event = ModelFallbackEvent(
            agent_name=agent_name,
            requested_model=failed_model,
            selected_model=fallback_model,
            reason=f"Runtime API error on '{failed_model}' ({error_summary}); switched to '{fallback_model}'.",
        )
        self.fallback_events.append(event)
        return event

