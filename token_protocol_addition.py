

# ============ Token In / Token Out API Protocol ============


class GenerateRequest(OpenAIBaseModel):
    """Request for token-in/token-out generation API.
    
    This is the core request format for disaggregated serving where
    tokenization happens separately from generation.
    """
    
    request_id: str = Field(default_factory=lambda: f"gen-{random_uuid()}")
    """Unique identifier for this generation request."""
    
    token_ids: list[int]
    """Input token IDs for generation."""
    
    features: dict[str, Any] | None = None
    """Multimodal features (images, audio, etc.) as tensors or encoded data.
    Keys are feature identifiers, values are feature data."""
    
    placeholder_ranges: list[tuple[int, int]] | None = None
    """List of (start, end) ranges indicating where multimodal placeholders 
    are in the token sequence."""
    
    mm_identifiers: list[str] | None = None
    """List of multimodal content identifiers (e.g., hashes) for caching."""
    
    sampling_params: dict[str, Any] | None = None
    """Sampling parameters as a dictionary (will be converted to SamplingParams)."""
    
    kv_transfer_params: dict[str, Any] | None = None
    """Optional KV cache transfer parameters for disaggregated serving."""
    
    stream: bool = False
    """Whether to stream the response."""


class GenerateResponse(OpenAIBaseModel):
    """Response for token-in/token-out generation API (non-streaming)."""
    
    request_id: str
    """Request identifier matching the input request."""
    
    token_ids: list[int]
    """Generated output token IDs."""
    
    logprobs: list[dict[int, float]] | None = None
    """Log probabilities for each generated token."""
    
    prompt_logprobs: list[dict[int, float]] | None = None
    """Log probabilities for prompt tokens."""
    
    finish_reason: str | None = None
    """Reason generation finished: 'stop', 'length', or 'abort'."""
    
    stop_reason: int | str | None = None
    """Specific stop token or string that caused completion."""
    
    kv_transfer_params: dict[str, Any] | None = None
    """KV cache transfer parameters for disaggregated serving."""


class GenerateResponseStreaming(OpenAIBaseModel):
    """Streaming chunk for token-in/token-out generation API."""
    
    request_id: str
    """Request identifier matching the input request."""
    
    token_ids: list[int]
    """Newly generated token IDs in this chunk."""
    
    logprobs: list[dict[int, float]] | None = None
    """Log probabilities for tokens in this chunk."""
    
    prompt_logprobs: list[dict[int, float]] | None = None
    """Log probabilities for prompt tokens (only in first chunk)."""
    
    finish_reason: str | None = None
    """Reason generation finished (only in final chunk)."""
    
    stop_reason: int | str | None = None
    """Specific stop token or string that caused completion (only in final chunk)."""
