"""Token usage tracking, USD/INR cost estimation, budget guardrails, and duration estimation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from tamyiz.db.database import PlatformDatabase, utc_now_iso


class TaskBudgetExceededError(RuntimeError):
    """Raised when a task or tenant exceeds its configured token budget."""


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD pricing entry for a Gemini model."""

    model_prefix: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    cached_input_usd_per_1m: float


@dataclass
class UsageTurnRecord:
    """Single model-turn token and cost record captured from ADK LlmResponse.usage_metadata."""

    agent_name: str
    model_name: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    total_tokens: int
    duration_ms: int = 0
    tool_calls: int = 0
    estimated_cost_usd: float = 0.0
    estimated_cost_inr: float = 0.0


class ModelPricingRegistry:
    """Configurable registry of Gemini model prices (USD per 1M tokens) + USD->INR conversion."""

    def __init__(self, usd_to_inr_rate: float = 84.50) -> None:
        self.usd_to_inr_rate = max(1.0, usd_to_inr_rate)
        self._rates: list[ModelPricing] = [
            ModelPricing("gemini-3.5-flash-lite", 0.075, 0.30, 0.01875),
            ModelPricing("gemini-3.8-flash", 0.15, 0.60, 0.0375),
            ModelPricing("gemini-2.5-flash", 0.15, 0.60, 0.0375),
            ModelPricing("gemini-3-pro", 1.25, 5.00, 0.3125),
            ModelPricing("gemini-2.5-pro", 1.25, 5.00, 0.3125),
        ]
        self._default_rate = ModelPricing("default", 0.15, 0.60, 0.0375)

    def register_pricing(self, pricing: ModelPricing) -> None:
        self._rates.insert(0, pricing)

    def list_pricing(self) -> list[dict[str, Any]]:
        return [
            {
                "model_name": r.model_prefix,
                "input_usd_per_1m": r.input_usd_per_1m,
                "output_usd_per_1m": r.output_usd_per_1m,
                "cached_input_usd_per_1m": r.cached_input_usd_per_1m,
            }
            for r in self._rates
        ]

    def get_pricing(self, model_name: str) -> ModelPricing:
        cleaned = (model_name or "").strip().lower()
        for entry in self._rates:
            if cleaned.startswith(entry.model_prefix):
                return entry
        return self._default_rate

    def estimate_cost(
        self,
        *,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> tuple[float, float]:
        """Returns `(estimated_usd, estimated_inr)`.

        Note: Non-cached input tokens are billed at `input_usd_per_1m`, cached tokens at
        `cached_input_usd_per_1m`, and output tokens at `output_usd_per_1m`.
        """
        rate = self.get_pricing(model_name)
        non_cached_in = max(0, input_tokens - cached_tokens)
        usd = (
            (non_cached_in / 1_000_000.0) * rate.input_usd_per_1m
            + (max(0, cached_tokens) / 1_000_000.0) * rate.cached_input_usd_per_1m
            + (max(0, output_tokens) / 1_000_000.0) * rate.output_usd_per_1m
        )
        usd_rounded = round(usd, 8)
        inr_rounded = round(usd * self.usd_to_inr_rate, 6)
        return usd_rounded, inr_rounded


class UsageMeteringService:
    """Persists and aggregates per-task, per-agent, per-model, and per-tenant token/cost metrics."""

    def __init__(
        self,
        db: PlatformDatabase,
        pricing_registry: ModelPricingRegistry | None = None,
        settings: Any | None = None,
    ) -> None:
        self.db = db
        self.pricing = pricing_registry or ModelPricingRegistry()
        self.settings = settings

    def record_task_turns(
        self,
        *,
        tenant_id: str,
        user_id: str,
        task_id: str,
        turns: list[UsageTurnRecord],
    ) -> dict[str, Any]:
        tot_in = 0
        tot_out = 0
        tot_cached = 0
        tot_tokens = 0
        tot_usd = 0.0
        tot_inr = 0.0
        for turn in turns:
            rec = self.record_turn_usage(
                tenant_id=tenant_id,
                user_id=user_id,
                task_id=task_id,
                turn=turn,
            )
            tot_in += int(rec["input_tokens"])
            tot_out += int(rec["output_tokens"])
            tot_cached += int(rec["cached_tokens"])
            tot_tokens += int(rec["total_tokens"])
            tot_usd += float(rec["estimated_cost_usd"])
            tot_inr += float(rec["estimated_cost_inr"])

        max_tokens = getattr(self.settings, "max_task_tokens", 250_000) if self.settings else 250_000
        max_usd = getattr(self.settings, "max_task_budget_usd", 25.0) if self.settings else 25.0
        if tot_tokens > max_tokens or tot_usd > max_usd:
            raise TaskBudgetExceededError(
                f"Task exceeded budget limits (tokens={tot_tokens}/{max_tokens}, usd=${tot_usd:.4f}/${max_usd:.2f})."
            )
        return {
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "cached_tokens": tot_cached,
            "total_tokens": tot_tokens,
            "cost_usd": round(tot_usd, 6),
            "cost_inr": round(tot_inr, 4),
        }

    def record_turn_usage(
        self,
        *,
        tenant_id: str,
        user_id: str,
        task_id: str,
        turn: UsageTurnRecord,
    ) -> dict[str, Any]:
        usd, inr = self.pricing.estimate_cost(
            model_name=turn.model_name,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            cached_tokens=turn.cached_tokens,
        )
        turn.estimated_cost_usd = usd
        turn.estimated_cost_inr = inr

        usage_id = f"usg_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO usage_records (
                    usage_id, tenant_id, user_id, task_id, agent_name, model_name,
                    input_tokens, output_tokens, cached_tokens, total_tokens,
                    api_requests, tool_calls, duration_ms,
                    estimated_cost_usd, estimated_cost_inr, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                """,
                (
                    usage_id,
                    tenant_id,
                    user_id,
                    task_id,
                    turn.agent_name,
                    turn.model_name,
                    turn.input_tokens,
                    turn.output_tokens,
                    turn.cached_tokens,
                    turn.total_tokens,
                    turn.tool_calls,
                    turn.duration_ms,
                    usd,
                    inr,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM usage_records WHERE usage_id = ?", (usage_id,)
            ).fetchone()
            return dict(row)

    def get_tenant_analytics(self, *, tenant_id: str) -> dict[str, Any]:
        """Returns per-agent, per-model, per-task, and total usage + alerts for `tenant_id`."""
        tenant = self.db.get_tenant(tenant_id) or {}
        monthly_limit = int(tenant.get("monthly_token_limit", 5_000_000))

        with self.db.connect() as conn:
            totals_row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(api_requests), 0) AS api_requests,
                    COALESCE(SUM(tool_calls), 0) AS tool_calls,
                    COALESCE(ROUND(SUM(estimated_cost_usd), 6), 0.0) AS estimated_cost_usd,
                    COALESCE(ROUND(SUM(estimated_cost_inr), 4), 0.0) AS estimated_cost_inr
                FROM usage_records
                WHERE tenant_id = ?
                """,
                (tenant_id,),
            ).fetchone()

            by_agent_rows = conn.execute(
                """
                SELECT
                    agent_name,
                    SUM(input_tokens) AS input_tokens,
                    SUM(output_tokens) AS output_tokens,
                    SUM(total_tokens) AS total_tokens,
                    SUM(api_requests) AS api_requests,
                    ROUND(SUM(estimated_cost_usd), 6) AS estimated_cost_usd,
                    ROUND(SUM(estimated_cost_inr), 4) AS estimated_cost_inr
                FROM usage_records
                WHERE tenant_id = ?
                GROUP BY agent_name
                ORDER BY total_tokens DESC
                """,
                (tenant_id,),
            ).fetchall()

            by_model_rows = conn.execute(
                """
                SELECT
                    model_name,
                    SUM(input_tokens) AS input_tokens,
                    SUM(output_tokens) AS output_tokens,
                    SUM(total_tokens) AS total_tokens,
                    SUM(api_requests) AS api_requests,
                    ROUND(SUM(estimated_cost_usd), 6) AS estimated_cost_usd,
                    ROUND(SUM(estimated_cost_inr), 4) AS estimated_cost_inr
                FROM usage_records
                WHERE tenant_id = ?
                GROUP BY model_name
                ORDER BY total_tokens DESC
                """,
                (tenant_id,),
            ).fetchall()

        totals = dict(totals_row)
        total_tok = int(totals["total_tokens"])
        utilization_pct = round((total_tok / monthly_limit) * 100.0, 2) if monthly_limit > 0 else 0.0
        alerts: list[str] = []
        if utilization_pct >= 100.0:
            alerts.append("CRITICAL: Monthly tenant token budget reached (100%+).")
        elif utilization_pct >= 80.0:
            alerts.append(f"WARNING: Tenant has consumed {utilization_pct}% of monthly token budget.")

        return {
            "tenant_id": tenant_id,
            "billing_notice": "Costs shown are estimated from token usage and configured rates, not official provider invoices.",
            "usd_to_inr_rate": self.pricing.usd_to_inr_rate,
            "monthly_token_limit": monthly_limit,
            "budget_utilization_pct": utilization_pct,
            "spending_alerts": alerts,
            "totals": totals,
            "by_agent": [dict(r) for r in by_agent_rows],
            "by_model": [dict(r) for r in by_model_rows],
        }

    def estimate_remaining_duration(
        self,
        *,
        tenant_id: str,
        completed_stages: int,
        total_stages: int,
        elapsed_ms: int,
    ) -> str:
        """Estimates remaining task duration from observed progress or historical averages."""
        if total_stages <= 0 or completed_stages >= total_stages:
            return "0.0s"
        if completed_stages > 0 and elapsed_ms > 0:
            ms_per_stage = elapsed_ms / completed_stages
            rem_sec = ((total_stages - completed_stages) * ms_per_stage) / 1000.0
            return f"~{rem_sec:.1f}s (based on current stage pace)"

        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT AVG(duration_ms) AS avg_ms
                FROM tasks
                WHERE tenant_id = ? AND status = 'COMPLETED' AND duration_ms > 0
                """,
                (tenant_id,),
            ).fetchone()
        avg_ms = row["avg_ms"] if row and row["avg_ms"] else None
        if avg_ms is None:
            return "Estimating..."
        rem_ms = max(0.0, float(avg_ms) - elapsed_ms)
        return f"~{rem_ms / 1000.0:.1f}s (based on historical average)"
