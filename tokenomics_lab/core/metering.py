"""Metering_Engine: token and cost metering for the Platform_Core.

The Metering_Engine measures tokens **per model call** (never per retrieval)
and attributes every call to exactly one pipeline identifier and exactly one
query identifier. Cost is computed from a :class:`TokenPriceConfig` as

    cost = input_tokens * input_price_per_token
         + output_tokens * output_price_per_token

expressed in the configured currency. Per-query values are the sums over that
query's recorded calls; per-pipeline aggregates are the sums over the
pipeline's per-query values.

This module covers the happy path (recording calls, computing cost from a
defined price, and summing per query and per pipeline; Requirements 4.1-4.5,
2.3) as well as the two metering error paths:

    * Missing price (Requirement 4.6): a model call with no defined price is
      still recorded so its input and output token counts are retained, but
      with ``cost=None``; the call returns a typed
      :class:`PricingConfigurationError`.
    * Missing token data (Requirement 4.7): a response lacking an input or
      output token count records nothing at all (no cost) and returns a typed
      :class:`TokenMeteringError`.

The error-aware entry points are :meth:`meter_call` and :meth:`meter_response`,
which return a :class:`Result` (``Ok``/``Err``) per the platform's explicit,
typed-error convention. The simpler :meth:`record_call` happy-path API is
unchanged.

Boundary notes:
    * Use-case-neutral by construction: the engine keys on the generic
      ``pipeline_id`` / ``query_id`` pair and the model call, with no
      RAG-specific vocabulary (Requirement 2.3).
    * Standard library only.

The design assigns ``per_query`` and ``aggregate`` the return types
:class:`QueryMetrics` and :class:`AggregateMetrics`. Those report objects carry
fields the Metering_Engine does not own (accuracy, groundedness, cache hits,
latency, governance blocks). This engine populates the metering-owned fields
(``input_tokens``, ``output_tokens``, ``cost``) authoritatively and fills the
remaining fields with fail-closed neutral placeholders. The metrics-collection
layer overlays scoring, latency, and governance data onto these placeholders.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

from tokenomics_lab.shared.errors import (
    PlatformError,
    PricingConfigurationError,
    TokenMeteringError,
)
from tokenomics_lab.shared.models import (
    ACCURACY_INCORRECT,
    GROUNDEDNESS_HALLUCINATED,
    AggregateMetrics,
    CallRecord,
    LLMResponse,
    QueryMetrics,
    TokenPriceConfig,
)
from tokenomics_lab.shared.results import Err, Ok, Result


class MeteringEngine:
    """Records metered model calls and reports per-query and aggregate sums.

    The engine is constructed with a :class:`TokenPriceConfig` and accumulates
    :class:`CallRecord` entries in memory. Each call is attributed to exactly
    one ``pipeline_id`` and one ``query_id``.

    A single :class:`TokenPriceConfig` prices every call by default. When
    multiple models are priced, an optional ``model_prices`` mapping keyed by
    model id may be supplied: a call naming a model absent from that mapping
    has no defined price and is handled per Requirement 4.6.
    """

    def __init__(
        self,
        price_config: TokenPriceConfig,
        model_prices: Optional[Mapping[str, TokenPriceConfig]] = None,
    ) -> None:
        """Initialize the engine with the active pricing configuration.

        Args:
            price_config: Default per-token prices and currency used to compute
                cost for calls that do not name a model, or for every call when
                ``model_prices`` is not supplied.
            model_prices: Optional mapping of model id to its
                :class:`TokenPriceConfig`. When supplied, a call naming a model
                absent from this mapping has no defined price (Requirement 4.6).
        """
        self._price_config = price_config
        self._model_prices: Optional[Dict[str, TokenPriceConfig]] = (
            dict(model_prices) if model_prices is not None else None
        )
        self._calls: List[CallRecord] = []

    @property
    def price_config(self) -> TokenPriceConfig:
        """The active pricing configuration."""
        return self._price_config

    @property
    def calls(self) -> Tuple[CallRecord, ...]:
        """An immutable snapshot of every recorded call, in record order."""
        return tuple(self._calls)

    # --- Recording ---------------------------------------------------------

    def record_call(
        self,
        pipeline_id: str,
        query_id: str,
        input_tokens: int,
        output_tokens: int,
    ) -> CallRecord:
        """Record a single successful model call and compute its cost.

        Token counts must be non-negative integers; :class:`CallRecord`
        enforces this invariant at construction time. The cost is computed
        from the active :class:`TokenPriceConfig` and expressed in its
        currency (Requirements 4.1, 4.2, 4.3).

        Args:
            pipeline_id: The single pipeline this call is attributed to.
            query_id: The single query this call is attributed to.
            input_tokens: Non-negative input token count for the call.
            output_tokens: Non-negative output token count for the call.

        Returns:
            The recorded :class:`CallRecord`, including its computed cost.
        """
        cost = self._compute_cost(input_tokens, output_tokens)
        record = CallRecord(
            pipeline_id=pipeline_id,
            query_id=query_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
        )
        self._calls.append(record)
        return record

    def _compute_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Compute call cost from the active (default) pricing configuration."""
        return self._compute_cost_with(
            self._price_config, input_tokens, output_tokens
        )

    @staticmethod
    def _compute_cost_with(
        price_config: TokenPriceConfig, input_tokens: int, output_tokens: int
    ) -> float:
        """Compute call cost from a specific pricing configuration."""
        return (
            input_tokens * price_config.input_price_per_token
            + output_tokens * price_config.output_price_per_token
        )

    def _resolve_price(
        self, model_id: Optional[str]
    ) -> Optional[TokenPriceConfig]:
        """Return the price config for a call, or ``None`` when undefined.

        With no ``model_prices`` mapping the default config prices every call.
        With a mapping, an unnamed model uses the default config and a named
        model resolves through the mapping, yielding ``None`` when absent
        (the missing-price case of Requirement 4.6).
        """
        if self._model_prices is None or model_id is None:
            return self._price_config
        return self._model_prices.get(model_id)

    # --- Error-aware recording --------------------------------------------

    def meter_call(
        self,
        pipeline_id: str,
        query_id: str,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        model_id: Optional[str] = None,
    ) -> Result[CallRecord, PlatformError]:
        """Record a model call, returning a typed result for the error paths.

        Behavior by case:

        * **Missing token data (Requirement 4.7)**: if either token count is
          ``None``, nothing is recorded and no cost is computed; an
          :class:`Err` carrying a :class:`TokenMeteringError` identifying the
          offending pipeline and query is returned.
        * **Missing price (Requirement 4.6)**: if no price is defined for the
          named model, the call is still recorded with its token counts
          retained but ``cost=None``, and an :class:`Err` carrying a
          :class:`PricingConfigurationError` identifying the model is returned.
        * **Success**: the call is recorded with its computed cost and returned
          inside an :class:`Ok`.

        Args:
            pipeline_id: The single pipeline this call is attributed to.
            query_id: The single query this call is attributed to.
            input_tokens: Input token count, or ``None`` when missing.
            output_tokens: Output token count, or ``None`` when missing.
            model_id: Optional model id used to resolve a per-model price.

        Returns:
            ``Ok(CallRecord)`` on success, otherwise ``Err`` with the typed
            metering error.
        """
        # Requirement 4.7: missing token data records nothing and no cost.
        if input_tokens is None or output_tokens is None:
            return Err(
                TokenMeteringError(
                    message=(
                        "Model call is missing token data; no cost recorded "
                        f"for pipeline {pipeline_id!r}, query {query_id!r}."
                    ),
                    pipeline_id=pipeline_id,
                    query_id=query_id,
                )
            )

        # Requirement 4.6: no defined price retains token counts (cost=None).
        price_config = self._resolve_price(model_id)
        if price_config is None:
            record = CallRecord(
                pipeline_id=pipeline_id,
                query_id=query_id,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=None,
            )
            self._calls.append(record)
            return Err(
                PricingConfigurationError(
                    message=(
                        "No price defined for model "
                        f"{model_id!r}; recorded token counts retained, "
                        "cost not computed."
                    ),
                    model_id=model_id or "",
                )
            )

        # Success: record with computed cost.
        cost = self._compute_cost_with(price_config, input_tokens, output_tokens)
        record = CallRecord(
            pipeline_id=pipeline_id,
            query_id=query_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
        )
        self._calls.append(record)
        return Ok(record)

    def meter_response(
        self,
        pipeline_id: str,
        query_id: str,
        response: Optional[LLMResponse],
        model_id: Optional[str] = None,
    ) -> Result[CallRecord, PlatformError]:
        """Record a call from an :class:`LLMResponse`, returning a typed result.

        A ``None`` response models the model-metering error path where no token
        counts were returned (e.g. a failed or timed-out call); it yields a
        :class:`TokenMeteringError` and records nothing (Requirement 4.7).
        Otherwise the response's token counts are metered via
        :meth:`meter_call`.

        Args:
            pipeline_id: The single pipeline this call is attributed to.
            query_id: The single query this call is attributed to.
            response: The LLM response, or ``None`` when token data is absent.
            model_id: Optional model id used to resolve a per-model price.

        Returns:
            ``Ok(CallRecord)`` on success, otherwise ``Err`` with the typed
            metering error.
        """
        if response is None:
            return Err(
                TokenMeteringError(
                    message=(
                        "LLM response missing; no token data to meter for "
                        f"pipeline {pipeline_id!r}, query {query_id!r}."
                    ),
                    pipeline_id=pipeline_id,
                    query_id=query_id,
                )
            )
        return self.meter_call(
            pipeline_id,
            query_id,
            response.input_tokens,
            response.output_tokens,
            model_id,
        )

    # --- Per-query reporting ----------------------------------------------

    def per_query(self, pipeline_id: str, query_id: str) -> QueryMetrics:
        """Report per-query token and cost sums for one pipeline/query pair.

        Each per-query value equals the sum of the corresponding recorded
        values across all model calls attributed to that query within that
        pipeline (Requirement 4.4). Only the metering-owned fields
        (``input_tokens``, ``output_tokens``, ``cost``) are authoritative; the
        remaining fields are fail-closed neutral placeholders supplied for the
        metrics-collection layer to overlay.

        Args:
            pipeline_id: The pipeline whose calls are summed.
            query_id: The query whose calls are summed.

        Returns:
            A :class:`QueryMetrics` with metering-owned sums populated.
        """
        input_tokens = 0
        output_tokens = 0
        cost = 0.0
        for record in self._calls:
            if record.pipeline_id == pipeline_id and record.query_id == query_id:
                input_tokens += record.input_tokens
                output_tokens += record.output_tokens
                cost += record.cost if record.cost is not None else 0.0

        return QueryMetrics(
            query_id=query_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            accuracy=ACCURACY_INCORRECT,
            groundedness=GROUNDEDNESS_HALLUCINATED,
            hallucination=True,
            cache_hit=False,
            precision_at_k=0.0,
            latency_ms=0.0,
            failed=False,
        )

    # --- Aggregate reporting ----------------------------------------------

    def aggregate(self, pipeline_id: str) -> AggregateMetrics:
        """Report aggregate token and cost sums for one pipeline.

        Each aggregate value equals the sum of the corresponding per-query
        values across all queries attributed to that pipeline (Requirement
        4.5). The aggregate is computed by summing the per-query results rather
        than the raw calls directly, mirroring the design's definition.

        Only the metering-owned fields (``input_tokens``, ``output_tokens``,
        ``cost``) are authoritative; the remaining fields are fail-closed
        neutral placeholders for the metrics-collection layer to overlay.

        Args:
            pipeline_id: The pipeline whose per-query values are summed.

        Returns:
            An :class:`AggregateMetrics` with metering-owned sums populated.
        """
        input_tokens = 0
        output_tokens = 0
        cost = 0.0
        for query_id in self._query_ids_for(pipeline_id):
            query_metrics = self.per_query(pipeline_id, query_id)
            input_tokens += query_metrics.input_tokens
            output_tokens += query_metrics.output_tokens
            cost += query_metrics.cost

        return AggregateMetrics(
            pipeline_id=pipeline_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            cost_per_correct_answer=None,
            hallucination_rate=0.0,
            cache_hit_rate=0.0,
            precision_at_k=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            governance_blocks=0,
        )

    def _query_ids_for(self, pipeline_id: str) -> List[str]:
        """Return distinct query ids for a pipeline, in first-seen order."""
        seen: Dict[str, None] = {}
        for record in self._calls:
            if record.pipeline_id == pipeline_id and record.query_id not in seen:
                seen[record.query_id] = None
        return list(seen.keys())


__all__ = ["MeteringEngine"]
