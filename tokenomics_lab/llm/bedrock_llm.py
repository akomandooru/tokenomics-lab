"""Bedrock_LLM: the real, AWS-backed LLM_Client implementation.

``Bedrock_LLM`` routes model calls through AWS Bedrock and is the **only**
module in the platform permitted to import the AWS SDK or touch AWS services
(Requirements 5.9, 9.5). Every other component depends solely on the Python
standard library. To preserve that hard boundary, the AWS SDK (``boto3`` /
``botocore``) is imported *lazily inside this module* -- never at module import
time -- so that merely importing :mod:`tokenomics_lab` (the default, offline
``Mock_LLM`` path) never requires ``boto3`` to be installed. The selection
factory imports this module only when the operator explicitly selects the
``"bedrock"`` implementation.

Behavior (Requirement 5.7, 5.10, 5.11, 5.12):

* Model calls are routed through the Bedrock Runtime ``Converse`` API, which
  reports token usage in a model-agnostic shape.
* The model identifier is configurable and defaults to Anthropic Claude
  Sonnet 4.6 (:data:`DEFAULT_MODEL_ID` / :data:`DEFAULT_MODEL_NAME`).
* On success, :meth:`generate` returns an
  :class:`~tokenomics_lab.shared.models.LLMResponse` carrying the generated
  text together with the input and output token counts **reported by the
  model service**, mirroring the success shape of ``Mock_LLM`` so the two
  implementations stay swappable.
* A call that cannot complete within the configured 30-second timeout, or that
  otherwise fails, is converted into a returned
  :class:`~tokenomics_lab.shared.errors.ModelCallError` that identifies the
  failure cause and carries **no token counts** -- an explicit, typed error
  value rather than a raised exception.

This is the sole module that may break the standard-library-only rule, and it
does so only for AWS access.
"""

from __future__ import annotations

from typing import Optional, Union

from tokenomics_lab.shared.errors import ModelCallError
from tokenomics_lab.shared.models import LLMResponse

#: The Bedrock model identifier denoting **Anthropic Claude Sonnet 4.6**, used
#: as the configurable default when the operator does not specify one
#: (Requirement 5.10). This is the cross-region **inference profile** id (the
#: ``us.`` prefix): Bedrock's Claude models are invoked through an inference
#: profile rather than the bare on-demand model id, which otherwise raises a
#: ValidationException. It is exposed as a constant so the default is
#: discoverable and overridable (via ``--model-id``) without editing call sites.
DEFAULT_MODEL_ID = "us.anthropic.claude-sonnet-4-6"

#: Human-facing name of the default model, as named by the requirement.
DEFAULT_MODEL_NAME = "Anthropic Claude Sonnet 4.6"

#: The model-call timeout in seconds (Requirement 5.12). A call that cannot
#: complete within this window yields a :class:`ModelCallError`.
DEFAULT_TIMEOUT_SECONDS = 30

#: The Bedrock Runtime service name used to construct the client.
_BEDROCK_RUNTIME_SERVICE = "bedrock-runtime"


class BedrockLLM:
    """AWS Bedrock-backed implementation of the ``LLMClient`` protocol.

    Conforms to :class:`~tokenomics_lab.llm.client.LLMClient` structurally:
    it exposes a single :meth:`generate` operation that accepts a prompt and
    returns generated text plus service-reported token counts on success
    (Requirements 5.1, 5.11). On timeout or failure it returns a typed
    :class:`ModelCallError` instead (Requirement 5.12).

    The AWS SDK is imported lazily when an instance is constructed, keeping the
    AWS dependency out of the default offline path entirely (Requirements 5.9,
    9.5).
    """

    #: Stable identifier for this implementation, used by the selection factory.
    name = "bedrock"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        region_name: Optional[str] = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        client: Optional[object] = None,
    ) -> None:
        """Construct a Bedrock_LLM.

        Args:
            model_id: The Bedrock model identifier to invoke. Defaults to
                :data:`DEFAULT_MODEL_ID` (Anthropic Claude Sonnet 4.6) when not
                specified by the operator (Requirement 5.10).
            region_name: Optional AWS region for the Bedrock Runtime client. If
                omitted, the AWS SDK resolves the region from the standard
                environment / configuration chain.
            timeout_seconds: The per-call timeout in seconds (Requirement
                5.12). Applied to both connection and read phases of the call.
            client: An optional pre-built Bedrock Runtime client. Primarily a
                seam for tests (which inject a mocked AWS client); when
                provided, the AWS SDK is not imported and no client is created
                here.

        Raises:
            ImportError: If ``client`` is not supplied and the AWS SDK
                (``boto3``) is not installed. This surfaces only when Bedrock
                is actually selected -- never on the default offline path.
        """
        self._model_id = model_id
        self._region_name = region_name
        self._timeout_seconds = timeout_seconds
        self._client = client if client is not None else self._build_client()

    @property
    def model_id(self) -> str:
        """The configured Bedrock model identifier."""
        return self._model_id

    @property
    def timeout_seconds(self) -> int:
        """The configured per-call timeout in seconds."""
        return self._timeout_seconds

    def _build_client(self) -> object:
        """Create a Bedrock Runtime client with the configured timeout.

        The AWS SDK is imported here -- lazily, inside the module -- so that
        importing the platform on the default Mock path never requires
        ``boto3`` (Requirements 5.9, 9.5). The client is configured with the
        30-second connect/read timeout and retries disabled so the effective
        wall-clock budget is bounded by :attr:`timeout_seconds` rather than
        multiplied by automatic retries (Requirement 5.12).

        Returns:
            A configured ``bedrock-runtime`` client.
        """
        import boto3  # Lazy, module-confined AWS import (Requirements 5.9, 9.5).
        from botocore.config import Config

        config = Config(
            connect_timeout=self._timeout_seconds,
            read_timeout=self._timeout_seconds,
            retries={"max_attempts": 1, "mode": "standard"},
        )
        return boto3.client(
            _BEDROCK_RUNTIME_SERVICE,
            region_name=self._region_name,
            config=config,
        )

    def generate(self, prompt: str) -> Union[LLMResponse, ModelCallError]:
        """Route a prompt through AWS Bedrock and return text plus token counts.

        On success, returns an :class:`LLMResponse` whose ``input_tokens`` and
        ``output_tokens`` are the counts reported by the model service as
        non-negative integers (Requirement 5.11), matching the success shape of
        ``Mock_LLM``.

        If the call cannot complete within the configured 30-second timeout, or
        otherwise fails (service error, missing usage data, malformed
        response), returns a :class:`ModelCallError` identifying the failure
        cause and carrying no token counts (Requirement 5.12). The error is a
        returned typed value, consistent with the platform's explicit-error
        convention; no exception escapes this method for an AWS-side failure.

        Args:
            prompt: The prompt text to send to the model.

        Returns:
            An :class:`LLMResponse` on success, or a :class:`ModelCallError`
            on timeout/failure.
        """
        try:
            response = self._client.converse(
                modelId=self._model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
            )
        except Exception as exc:  # noqa: BLE001 -- convert any AWS failure to a typed error.
            return self._call_error(exc)

        return self._to_response(response)

    def _to_response(self, response: object) -> Union[LLMResponse, ModelCallError]:
        """Translate a Bedrock ``Converse`` response into an ``LLMResponse``.

        Extracts the generated text from the assistant message content and the
        service-reported token usage. A response missing the usage block or its
        token counts is treated as a failed call and returned as a
        :class:`ModelCallError` with no token counts (Requirement 5.12), since
        token usage is required to make the metrics credible (Requirement
        5.11).
        """
        try:
            usage = response["usage"]
            input_tokens = usage["inputTokens"]
            output_tokens = usage["outputTokens"]
            text = self._extract_text(response)
        except (KeyError, TypeError, IndexError) as exc:
            return ModelCallError(
                message=(
                    "Bedrock_LLM received a response without the expected token "
                    f"usage or content for model {self._model_id!r}."
                ),
                cause=f"{type(exc).__name__}: {exc}",
            )

        if input_tokens is None or output_tokens is None:
            return ModelCallError(
                message=(
                    "Bedrock_LLM response did not report input/output token "
                    f"counts for model {self._model_id!r}."
                ),
                cause="missing token usage in service response",
            )

        return LLMResponse(
            text=text,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
        )

    @staticmethod
    def _extract_text(response: object) -> str:
        """Concatenate the text blocks of the assistant message content.

        The ``Converse`` API returns assistant output as a list of content
        blocks; text generation places the answer in ``text`` blocks. Non-text
        blocks (if any) are ignored.
        """
        content = response["output"]["message"]["content"]
        return "".join(
            block["text"] for block in content if isinstance(block, dict) and "text" in block
        )

    def _call_error(self, exc: BaseException) -> ModelCallError:
        """Build a :class:`ModelCallError` from a raised AWS-side exception.

        Distinguishes the timeout case (Requirement 5.12) from other failures
        by inspecting the exception type name, so the returned error's message
        names the most likely cause without importing botocore's exception
        hierarchy eagerly.
        """
        exc_name = type(exc).__name__
        if "Timeout" in exc_name:
            message = (
                "Bedrock_LLM call exceeded the configured "
                f"{self._timeout_seconds}-second timeout for model "
                f"{self._model_id!r}."
            )
        else:
            message = (
                "Bedrock_LLM call failed for model "
                f"{self._model_id!r}."
            )
        return ModelCallError(message=message, cause=f"{exc_name}: {exc}")


__all__ = [
    "BedrockLLM",
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_TIMEOUT_SECONDS",
]
