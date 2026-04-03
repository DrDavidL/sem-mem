"""
Async version of SemanticMemory for use with FastAPI and other async frameworks.
"""

import logging
import os
import json
import asyncio
import aiofiles
import numpy as np
from openai import AsyncOpenAI, RateLimitError, APIError, APIConnectionError, APITimeoutError
from typing import List, Dict, Optional, Tuple, TypeVar, Callable, Awaitable
from datetime import datetime

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def async_retry_with_backoff(
    func: Callable[[], Awaitable[T]],
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    retryable_errors: tuple = (RateLimitError, APIConnectionError, APITimeoutError),
) -> T:
    """
    Execute an async function with exponential backoff retry on specific errors.

    Args:
        func: Async function to execute
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds before first retry
        max_delay: Maximum delay between retries
        backoff_factor: Multiplier for delay after each retry
        retryable_errors: Tuple of exception types to retry on

    Returns:
        Result of the function call

    Raises:
        The last exception if all retries are exhausted
    """
    delay = initial_delay
    last_exception = None

    for attempt in range(max_retries + 1):
        try:
            return await func()
        except retryable_errors as e:
            last_exception = e
            if attempt == max_retries:
                logger.error(f"All {max_retries + 1} attempts failed: {e}")
                raise

            # Check for specific rate limit info in the error
            retry_after = None
            if hasattr(e, "response") and e.response is not None:
                retry_after = e.response.headers.get("retry-after")
                if retry_after:
                    try:
                        delay = min(float(retry_after), max_delay)
                    except ValueError:
                        pass

            logger.warning(
                f"Attempt {attempt + 1}/{max_retries + 1} failed with {type(e).__name__}: {e}. "
                f"Retrying in {delay:.1f}s..."
            )
            await asyncio.sleep(delay)
            delay = min(delay * backoff_factor, max_delay)
        except APIError as e:
            # For other API errors, check if it's a server error (5xx) worth retrying
            if hasattr(e, "status_code") and e.status_code and 500 <= e.status_code < 600:
                last_exception = e
                if attempt == max_retries:
                    logger.error(f"All {max_retries + 1} attempts failed: {e}")
                    raise
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries + 1} failed with server error: {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                await asyncio.sleep(delay)
                delay = min(delay * backoff_factor, max_delay)
            else:
                raise

    raise last_exception


from .core import SmartCache, get_memory_system_context
from .thread_storage import ThreadStorage
from .backup import MemoryBackup
from .config import (
    QUERY_EXPANSION_MODEL,
    OUTCOME_LEARNING_ENABLED,
    OUTCOME_EWMA_ALPHA,
    OUTCOME_RETRIEVAL_ALPHA,
    PATTERN_MIN_SUCCESSES,
    PATTERN_MIN_UTILITY,
    OUTCOME_VALUES,
    get_api_key,
    get_provider_kwargs,
    get_model_provider,
    DEFAULT_CHAT_PROVIDER,
)
from .vector_index import HNSWIndex
from .providers import get_chat_provider
from .web_search import (
    WebSearchManager,
    format_search_results_for_context,
    WebFetcher,
    format_fetch_result_for_context,
    get_web_fetch_tool_definition,
)
from .file_access import (
    fetch_file,
    format_file_read_result,
    get_file_read_tool_definition,
    load_whitelist,
)
from .stock_tools import (
    fetch_stock_price,
    format_stock_price_result,
    get_stock_price_tool_definition,
    get_polygon_api_key,
)


class AsyncSemanticMemory:
    """
    Async-native semantic memory with the same features as SemanticMemory.

    Use this with FastAPI, async web frameworks, or when processing
    multiple documents concurrently.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        storage_dir: str = "./local_memory",
        cache_size: int = 20,
        embedding_model: str = "text-embedding-3-small",
        embedding_dim: int = 1536,
        max_concurrent_embeddings: int = 10,
        chat_model: str = "gpt-5.1",
        reasoning_effort: str = "low",
        auto_memory: bool = True,
        auto_memory_threshold: float = 0.5,
        include_memory_context: bool = True,
        include_file_access: bool = False,
        web_search: bool = False,
        web_fetch: bool = False,
    ):
        # Resolve API key
        resolved_api_key = api_key or get_api_key(provider=DEFAULT_CHAT_PROVIDER)
        self._resolved_api_key = resolved_api_key

        self.client = AsyncOpenAI(api_key=resolved_api_key)
        # Reusable sync client for offline operations (consolidation)
        self._sync_client = None
        self._sync_api_key = resolved_api_key
        self.storage_dir = storage_dir
        self.instructions_file = os.path.join(storage_dir, "instructions.txt")
        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self._chat_model = chat_model
        self.reasoning_effort = reasoning_effort
        self.auto_memory_enabled = auto_memory
        self.auto_memory_threshold = auto_memory_threshold
        self.include_memory_context = include_memory_context
        self.include_file_access = include_file_access
        self.web_search_enabled = web_search
        self.web_fetch_enabled = web_fetch

        # Web search manager (auto-detects Exa > Tavily > Google PSE > OpenAI)
        self._web_search = WebSearchManager()

        # Web fetcher for URL content extraction
        self._web_fetcher = WebFetcher()

        # Store provider kwargs for potential re-initialization
        self._all_provider_kwargs = get_provider_kwargs()

        # Initialize sync chat provider based on model's provider
        chat_provider_name = get_model_provider(chat_model)
        chat_api_key = get_api_key(provider=chat_provider_name) or resolved_api_key
        self._chat_provider = get_chat_provider(
            chat_provider_name,
            api_key=chat_api_key,
            **self._all_provider_kwargs,
        )
        self._chat_provider_name = chat_provider_name

        # Semaphore to limit concurrent API calls
        self._embedding_semaphore = asyncio.Semaphore(max_concurrent_embeddings)

        # Reuse thread-safe SmartCache (sync operations are fast enough)
        self.local_cache = SmartCache(capacity=cache_size)

        # HNSW index for L2 storage (sync - operations are fast)
        self.vector_index = HNSWIndex(
            storage_dir=storage_dir,
            embedding_dim=embedding_dim,
        )

        # Auto-memory evaluator (lazy init)
        self._auto_memory = None

        # Thread storage and backup manager (sync operations, fast)
        self._thread_storage = ThreadStorage(storage_dir=storage_dir)
        self._backup = MemoryBackup(
            storage_dir=storage_dir,
            vector_index=self.vector_index,
            thread_storage=self._thread_storage,
            embedding_provider=None,  # Async uses its own embedding via _get_embedding
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )

        # Ensure storage directory exists (sync is fine for init)
        if not os.path.exists(storage_dir):
            os.makedirs(storage_dir)

    @property
    def chat_provider(self):
        """
        Access to the chat provider for internal operations.

        Use this for operations like title generation, summarization, etc.
        that need to call the LLM but shouldn't go through chat_with_memory.
        """
        return self._chat_provider

    @property
    def chat_provider_name(self) -> str:
        """Get the name of the current chat provider (e.g., 'openai', 'ollama')."""
        return self._chat_provider_name

    @property
    def internal_operations_model(self) -> str:
        """
        Get the appropriate model for internal operations (title gen, summarization).

        When using OpenAI provider, uses gpt-4.1-mini.
        When using Ollama provider, uses the current chat model (avoids cross-provider calls).
        """
        if self._chat_provider_name == "ollama":
            # Use current model for Ollama (avoids needing OpenAI key)
            return self._chat_model
        # Default to gpt-4.1-mini for OpenAI and other providers
        return "gpt-4.1-mini"

    @property
    def chat_model(self) -> str:
        """Get the current chat model."""
        return self._chat_model

    @chat_model.setter
    def chat_model(self, value: str):
        """
        Set the chat model, switching providers if necessary.

        When switching to a model from a different provider (e.g., from OpenAI's
        gpt-5.1 to Ollama's gpt-oss:20b), this will automatically reinitialize
        the chat provider.
        """
        new_provider = get_model_provider(value)
        current_provider = self._chat_provider_name

        if new_provider != current_provider:
            # Need to switch providers
            new_api_key = get_api_key(provider=new_provider) or self._resolved_api_key
            self._chat_provider = get_chat_provider(
                new_provider,
                api_key=new_api_key,
                **self._all_provider_kwargs,
            )
            self._chat_provider_name = new_provider

        self._chat_model = value

    @property
    def auto_memory(self):
        """Lazy-initialize async auto-memory evaluator."""
        if self._auto_memory is None and self.auto_memory_enabled:
            from .auto_memory import AsyncAutoMemory
            self._auto_memory = AsyncAutoMemory(
                client=self.client,
                salience_threshold=self.auto_memory_threshold,
            )
        return self._auto_memory

    @property
    def is_exa_available(self) -> bool:
        """Check if Exa is configured for web search."""
        return self._web_search.is_exa_available()

    @property
    def is_tavily_available(self) -> bool:
        """Check if Tavily is configured for web search."""
        return self._web_search.is_tavily_available()

    @property
    def is_google_pse_available(self) -> bool:
        """Check if Google PSE is configured for web search."""
        return self._web_search.is_google_pse_available()

    @property
    def web_search_backend(self) -> str:
        """Get the active web search backend name."""
        return self._web_search.get_available_backend()

    def fetch_url(self, url: str) -> tuple:
        """
        Fetch content from a URL.

        Args:
            url: URL to fetch

        Returns:
            Tuple of (formatted_content, success)
        """
        result = self._web_fetcher.fetch(url)
        formatted = format_fetch_result_for_context(result)
        return formatted, result.success

    def _extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text."""
        import re
        # Match http/https URLs
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
        urls = re.findall(url_pattern, text)
        # Clean trailing punctuation
        cleaned = []
        for url in urls:
            # Remove trailing punctuation that's likely not part of the URL
            url = url.rstrip('.,;:!?)\'"]')
            if url:
                cleaned.append(url)
        return cleaned

    async def load_instructions(self) -> str:
        """Load user instructions from file.

        If no instructions file exists, copies from instructions.example.txt
        if available in the project root.

        Note: This returns only user-defined instructions. System context
        (memory capabilities, file access, timestamps) is added separately
        in chat_with_memory() and is not user-editable.
        """
        if os.path.exists(self.instructions_file):
            async with aiofiles.open(self.instructions_file, 'r') as f:
                return await f.read()

        # Try to copy from example file on first run
        example_file = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "instructions.example.txt"
        )
        if os.path.exists(example_file):
            import shutil
            shutil.copy(example_file, self.instructions_file)
            async with aiofiles.open(self.instructions_file, 'r') as f:
                return await f.read()

        return ""

    async def save_instructions(self, text: str):
        """Save instructions to file."""
        async with aiofiles.open(self.instructions_file, 'w') as f:
            await f.write(text)

    async def add_instruction(self, text: str):
        """Append a new instruction."""
        current = await self.load_instructions()
        new_text = f"{current}\n{text}" if current else text
        await self.save_instructions(new_text)

    async def _expand_query(self, query: str) -> List[str]:
        """
        Use a fast/cheap model to generate alternative search queries.
        This improves recall by searching with multiple phrasings.
        """
        try:
            async def _call():
                return await self.client.chat.completions.create(
                    model=QUERY_EXPANSION_MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Generate 2-3 alternative phrasings of the user's question "
                                "that would match stored facts. Focus on:\n"
                                "- Converting questions to statements (e.g., 'Where do I live?' -> 'I live in')\n"
                                "- Extracting key entities and topics\n"
                                "- Using synonyms\n\n"
                                "Return ONLY the alternative queries, one per line. No numbering or explanations."
                            )
                        },
                        {"role": "user", "content": query}
                    ],
                    temperature=0.3,
                    max_tokens=100,
                )

            response = await async_retry_with_backoff(_call)
            content = response.choices[0].message.content or ""
            alternatives = content.strip().split("\n")
            alternatives = [q.strip() for q in alternatives if q.strip()]
            return [query] + alternatives[:3]
        except Exception:
            return [query]

    async def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding with rate limiting and retry on rate limit errors."""
        async with self._embedding_semaphore:
            async def _call():
                return await self.client.embeddings.create(
                    input=text,
                    model=self.embedding_model
                )

            resp = await async_retry_with_backoff(_call)
            return np.array(resp.data[0].embedding)

    async def _get_embeddings_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Get multiple embeddings concurrently."""
        tasks = [self._get_embedding(text) for text in texts]
        return await asyncio.gather(*tasks)

    async def remember(self, text: str, metadata: Optional[Dict] = None) -> str:
        """
        Store a memory in L2 (HNSW index) and promote to L1 (cache).
        """
        vector = await self._get_embedding(text)

        entry = {
            "text": text,
            "vector": vector.tolist(),
            "metadata": metadata or {}
        }

        # Add to HNSW index (L2) - sync operation is fast
        entry_id, is_new = self.vector_index.add(text, vector, metadata)

        if is_new:
            self.vector_index.save()
            msg = f"Stored in HNSW index (id={entry_id})"
        else:
            msg = "Memory already exists."

        # Promote to L1 (RAM cache)
        if entry not in self.local_cache:
            self.local_cache.add(entry)
            msg += " & Promoted to Hot Cache."

        return msg

    async def remember_batch(
        self,
        texts: List[str],
        metadata: Optional[Dict] = None
    ) -> int:
        """
        Store multiple memories concurrently.
        Returns count of new memories added.
        """
        # Get all embeddings concurrently
        vectors = await self._get_embeddings_batch(texts)

        added = 0
        for text, vector in zip(texts, vectors):
            entry = {
                "text": text,
                "vector": vector.tolist(),
                "metadata": metadata or {}
            }

            # Add to HNSW index
            _, is_new = self.vector_index.add(text, vector, metadata)
            if is_new:
                added += 1
                # Add to L1
                self.local_cache.add(entry)

        if added:
            self.vector_index.save()

        return added

    def save_memory(
        self,
        text: str,
        kind: str = "fact",
        metadata: Optional[Dict] = None,
    ) -> Tuple[int, bool]:
        """
        Save a memory to L2 with specified kind.

        This is a sync method used by consolidation and other subsystems.
        For async usage, use remember() instead.

        Args:
            text: Memory text content
            kind: Memory type ("fact", "pattern", "impression", "correction", etc.)
            metadata: Additional metadata

        Returns:
            Tuple of (memory_id, is_new) where is_new is False if text already existed
        """
        combined_metadata = dict(metadata or {})
        combined_metadata["kind"] = kind

        # Lazy-init reusable sync client (avoids creating one per call)
        if self._sync_client is None:
            from openai import OpenAI
            self._sync_client = OpenAI(api_key=self._sync_api_key)

        response = self._sync_client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        vector = np.array(response.data[0].embedding)

        memory_id, is_new = self.vector_index.add(text, vector, combined_metadata)

        if is_new:
            self.vector_index.flush()

        return memory_id, is_new

    def _persist_hot_items(self):
        """Save frequently accessed L1 items to L2."""
        items = self.local_cache.get_pending_persist()
        for item in items:
            text = item['text']
            vector = np.array(item['vector'])
            metadata = item.get('metadata', {})

            # Add to HNSW if not already there
            self.vector_index.add(text, vector, metadata)

        # Single flush at end instead of per-item saves
        if items:
            self.vector_index.flush()

    async def recall(
        self,
        query: str,
        limit: int = 3,
        threshold: float = 0.40,
        expand_query: bool = False,
        use_outcomes: bool = True,
        include_metadata: bool = False,
    ) -> Tuple[List, List[str]]:
        """
        Retrieve relevant memories using semantic search.

        Args:
            query: The search query
            limit: Maximum number of results to return
            threshold: Minimum similarity score (0-1)
            expand_query: If True, use LLM to generate alternative query phrasings
            use_outcomes: If True, adjust scores based on utility_score (default True)
            include_metadata: If True, return rich dicts with id, scores, etc.
                             If False (default), return list of text strings.

        Returns:
            If include_metadata=False (default):
                Tuple of (memories, logs) where memories is list of text strings.
            If include_metadata=True:
                Tuple of (memories, logs) where memories is list of dicts with:
                    - id: memory_id for use with record_outcome()
                    - text: memory text
                    - sim_score: raw similarity score
                    - utility_score: outcome-based utility (0-1)
                    - final_score: combined score used for ranking
                    - is_pattern: whether this memory is a "proven useful" pattern

        Invariant: if both an older fact and a newer correction are retrieved,
        the model should see the correction after the older fact, treating it as overriding.
        """
        logs = []

        # --- Query Expansion ---
        if expand_query:
            queries = await self._expand_query(query)
            if len(queries) > 1:
                logs.append(f"🔍 Expanded to {len(queries)} queries")
        else:
            queries = [query]

        # Get embeddings for all query variants concurrently
        query_vecs = await self._get_embeddings_batch(queries)

        # --- TIER 1: Check Smart Cache ---
        all_cache_items = list(self.local_cache)

        l1_hits = []
        seen_texts = set()
        for query_vec in query_vecs:
            for item in all_cache_items:
                if item['text'] in seen_texts:
                    continue
                score = np.dot(query_vec, np.array(item['vector']))
                if score > threshold:
                    seen_texts.add(item['text'])
                    l1_hits.append((score, item))

        if l1_hits:
            l1_hits.sort(key=lambda x: x[0], reverse=True)
            best_hit = l1_hits[0][1]
            _, status, _ = self.local_cache.get(best_hit['text'])
            logs.append(f"⚡ L1 HIT ({status}) | Conf: {l1_hits[0][0]:.2f}")
            self._persist_hot_items()

            if include_metadata:
                # For L1 hits, we need to look up memory_id from index
                result_dicts = []
                for score, item in l1_hits[:limit]:
                    entry_info = self.vector_index.get_entry_by_text(item['text'])
                    memory_id = entry_info[0] if entry_info else None
                    utility = item.get('utility_score', 0.5)
                    result_dicts.append({
                        "id": memory_id,
                        "text": item['text'],
                        "sim_score": round(score, 4),
                        "utility_score": round(utility, 4),
                        "final_score": round(score, 4),  # No adjustment for L1 hits
                        "is_pattern": item.get('is_pattern', False),
                    })
                return result_dicts, logs
            else:
                raw_memories = [x[1]['text'] for x in l1_hits[:limit]]
                return self._format_memories_for_display(raw_memories), logs

        # --- TIER 2: Search HNSW Index ---
        logs.append("🔍 L1 Miss... Searching HNSW index...")

        # Search HNSW with all query variants - returns (score, memory_id, entry) tuples
        results = self.vector_index.search(
            query_vectors=query_vecs,
            k=limit * 2,
            threshold=threshold,
        )

        if not results:
            if include_metadata:
                return [], logs
            return [], logs

        # Apply outcome-based scoring adjustment
        if use_outcomes and OUTCOME_LEARNING_ENABLED:
            adjusted = []
            for sim_score, memory_id, entry in results:
                utility = entry.get("utility_score", 0.5)
                # final_score = sim_score + alpha * (utility - 0.5)
                final_score = sim_score + OUTCOME_RETRIEVAL_ALPHA * (utility - 0.5)
                adjusted.append((final_score, sim_score, memory_id, entry))
            adjusted.sort(key=lambda x: x[0], reverse=True)
            logs.append("📊 Applied outcome scoring")
        else:
            # No adjustment - keep original scores
            adjusted = [(sim_score, sim_score, memory_id, entry) for sim_score, memory_id, entry in results]

        # Limit results
        top_results = adjusted[:limit]

        # Promote to L1 cache
        promoted = 0
        for _, _, _, entry in top_results:
            self.local_cache.add(entry)
            promoted += 1

        if promoted:
            logs.append(f"🔼 Promoted {promoted} to Probation.")

        # Format output
        if include_metadata:
            return [
                {
                    "id": memory_id,
                    "text": entry["text"],
                    "sim_score": round(sim_score, 4),
                    "utility_score": round(entry.get("utility_score", 0.5), 4),
                    "final_score": round(final_score, 4),
                    "is_pattern": entry.get("is_pattern", False),
                }
                for final_score, sim_score, memory_id, entry in top_results
            ], logs
        else:
            raw_memories = [entry["text"] for _, _, _, entry in top_results]
            return self._format_memories_for_display(raw_memories), logs

    def _format_memories_for_display(self, memories: List[str]) -> List[str]:
        """
        Format memories for display, parsing structured memories and
        ordering so corrections appear last (most recent).

        Args:
            memories: List of raw memory strings (may be JSON-structured or plain text)

        Returns:
            List of formatted memory strings, with corrections at the end
        """
        from .auto_memory import parse_structured_memory, MEMORY_KIND_CORRECTION

        regular_memories = []
        corrections = []

        for mem in memories:
            text, metadata = parse_structured_memory(mem)
            kind = metadata.get("kind", "fact")

            # Format with kind prefix for clarity when it's a special type
            if kind == MEMORY_KIND_CORRECTION:
                corrections.append(f"[CORRECTION] {text}")
            elif kind in ("identity", "preference", "decision"):
                regular_memories.append(text)
            else:
                regular_memories.append(text)

        # Return regular memories first, then corrections (so model sees corrections last)
        return regular_memories + corrections

    async def chat_with_memory(
        self,
        user_query: str,
        previous_response_id: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        auto_remember: Optional[bool] = None,
        web_search: Optional[bool] = None,
        web_fetch: Optional[bool] = None,
        instructions: Optional[str] = None,
    ) -> Tuple[str, str, List[str], List[str]]:
        """
        Chat with RAG using Responses API.

        Args:
            user_query: The user's question
            previous_response_id: For conversation continuity
            model: Override the default chat model (gpt-5.1, gpt-4.1)
            reasoning_effort: For reasoning models: "low", "medium", "high"
            auto_remember: Override auto-memory setting for this call
            web_search: Override web search setting for this call
            web_fetch: Override web fetch setting for this call
            instructions: Override instructions (None = use global instructions.txt)

        Returns:
            Tuple of (response_text, response_id, memories, logs)
        """
        memories, logs = await self.recall(user_query, expand_query=True)

        # Build instructions: memory context (with current timestamp) + user instructions
        # Use provided instructions, or fall back to global instructions.txt
        user_instructions = instructions if instructions is not None else (await self.load_instructions() or "You are a helpful assistant.")
        if self.include_memory_context:
            system_context = get_memory_system_context(include_files=self.include_file_access)
            full_instructions = f"{system_context}\n\n{user_instructions}"
        else:
            full_instructions = user_instructions

        if memories:
            context_block = "\n".join([f"- {m}" for m in memories])
            input_text = f"Relevant context from memory:\n{context_block}\n\nUser question: {user_query}"
        else:
            input_text = user_query

        # Use provided model or fall back to instance default
        use_model = model or self.chat_model
        use_reasoning = reasoning_effort or self.reasoning_effort
        use_web_search = web_search if web_search is not None else self.web_search_enabled
        use_web_fetch = web_fetch if web_fetch is not None else self.web_fetch_enabled

        # Build base parameters
        create_params: Dict = {
            "model": use_model,
            "instructions": full_instructions,
            "input": input_text,
        }

        if previous_response_id:
            create_params["previous_response_id"] = previous_response_id

        # Web search: use best available backend (Exa > Tavily > Google PSE > OpenAI)
        if use_web_search:
            backend = self._web_search.get_available_backend()
            if backend in ("exa", "tavily", "google_pse"):
                # Use Exa, Tavily, or Google PSE (inject results as context)
                try:
                    search_response = self._web_search.search(user_query, num_results=5)
                    if search_response and search_response.results:
                        web_context = format_search_results_for_context(search_response)
                        create_params["input"] = f"{web_context}\n\n{input_text}"
                        backend_names = {
                            "exa": "Exa",
                            "tavily": "Tavily",
                            "google_pse": "Google PSE"
                        }
                        backend_name = backend_names.get(search_response.backend, search_response.backend)
                        logs.append(f"🔍 {backend_name}: {len(search_response.results)} results")
                except Exception as e:
                    logs.append(f"⚠️ {backend} error: {e}")
                    # Fall back to OpenAI web search
                    create_params["tools"] = [{"type": "web_search_preview"}]
                    logs.append("🌐 Fallback to OpenAI web search")
            else:
                # Use OpenAI's web_search_preview tool
                create_params["tools"] = [{"type": "web_search_preview"}]
                logs.append("🌐 OpenAI web search enabled")

        # Web fetch: extract content from URLs in the query (passive mode)
        # Also add web_fetch as a callable tool if enabled (active/agentic mode)
        if use_web_fetch:
            # Passive: extract and fetch URLs from the query
            urls = self._extract_urls(user_query)
            if urls:
                fetched_contents = []
                for url in urls[:3]:  # Limit to 3 URLs
                    content, success = self.fetch_url(url)
                    if success:
                        fetched_contents.append(content)
                        logs.append(f"📥 Fetched: {url}")
                    else:
                        logs.append(f"⚠️ Fetch failed: {url}")
                if fetched_contents:
                    web_fetch_context = "\n\n---\n\n".join(fetched_contents)
                    create_params["input"] = f"Fetched URL content:\n{web_fetch_context}\n\n{create_params['input']}"

            # Active: add web_fetch as a callable tool for the LLM
            if "tools" not in create_params:
                create_params["tools"] = []
            create_params["tools"].append(get_web_fetch_tool_definition())
            logs.append("🔧 Web fetch tool enabled")

        # File access: add file_read as a callable tool when file access is enabled
        if self.include_file_access:
            allowed_files = load_whitelist()
            if allowed_files:
                if "tools" not in create_params:
                    create_params["tools"] = []
                create_params["tools"].append(get_file_read_tool_definition())
                logs.append(f"📂 File read tool enabled ({len(allowed_files)} files)")
                # Store for use in tool loop
                self._allowed_files_cache = allowed_files

        # Stock price: add stock_price tool if Polygon API key is configured
        if get_polygon_api_key():
            if "tools" not in create_params:
                create_params["tools"] = []
            create_params["tools"].append(get_stock_price_tool_definition())
            logs.append("📈 Stock price tool enabled")

        # Reasoning models (gpt-5.1, o1, o3) require special handling
        if use_model in ("gpt-5.1", "o1", "o3"):
            create_params["reasoning"] = {"effort": use_reasoning}
        else:
            create_params["temperature"] = 0.7

        async def _call():
            return await self.client.responses.create(**create_params)  # type: ignore

        response = await async_retry_with_backoff(_call)

        # Handle tool calls (agentic loop)
        # The model may request tool calls (e.g., web_fetch, file_read) which we execute
        # and then feed results back to get a final response
        max_tool_iterations = 3  # Prevent infinite loops
        iteration = 0

        while hasattr(response, 'output') and response.output and iteration < max_tool_iterations:
            # Check for function calls in the output
            tool_calls = []
            for item in response.output:
                if hasattr(item, 'type') and item.type == 'function_call':
                    tool_calls.append(item)

            if not tool_calls:
                break

            iteration += 1
            tool_results = []

            for tool_call in tool_calls:
                if tool_call.name == "web_fetch":
                    import json
                    try:
                        args = json.loads(tool_call.arguments) if isinstance(tool_call.arguments, str) else tool_call.arguments
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    url = args.get("url", "")
                    logs.append(f"🔧 Tool call: web_fetch({url})")

                    content, success = self.fetch_url(url)
                    if success:
                        logs.append(f"📥 Fetched: {url}")
                        tool_results.append({
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": content,
                        })
                    else:
                        logs.append(f"⚠️ Fetch failed: {url}")
                        tool_results.append({
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": f"Failed to fetch URL: {content}",
                        })

                elif tool_call.name == "file_read":
                    import json
                    try:
                        args = json.loads(tool_call.arguments) if isinstance(tool_call.arguments, str) else tool_call.arguments
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    file_path = args.get("path", "")
                    logs.append(f"🔧 Tool call: file_read({file_path})")

                    # Use cached whitelist if available
                    allowed = getattr(self, "_allowed_files_cache", None)
                    result = fetch_file(file_path, allowed_files=allowed)
                    formatted = format_file_read_result(result)

                    if result.success:
                        logs.append(f"📄 Read: {file_path} ({result.size} chars)")
                        tool_results.append({
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": formatted,
                        })
                    else:
                        logs.append(f"⚠️ Read failed: {file_path} - {result.error}")
                        tool_results.append({
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": formatted,
                        })

                elif tool_call.name == "stock_price":
                    import json
                    try:
                        args = json.loads(tool_call.arguments) if isinstance(tool_call.arguments, str) else tool_call.arguments
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    ticker = args.get("ticker", "")
                    logs.append(f"🔧 Tool call: stock_price({ticker})")

                    result = fetch_stock_price(ticker)
                    formatted = format_stock_price_result(result)

                    if result.success:
                        logs.append(f"📈 Stock: {ticker} @ ${result.price:.2f}")
                        tool_results.append({
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": formatted,
                        })
                    else:
                        logs.append(f"⚠️ Stock lookup failed: {ticker} - {result.error}")
                        tool_results.append({
                            "type": "function_call_output",
                            "call_id": tool_call.call_id,
                            "output": formatted,
                        })

                else:
                    # Unknown tool - return error
                    logs.append(f"⚠️ Unknown tool: {tool_call.name}")
                    tool_results.append({
                        "type": "function_call_output",
                        "call_id": tool_call.call_id,
                        "output": f"Error: Unknown tool '{tool_call.name}'",
                    })

            # Submit tool results and get next response
            if tool_results:
                submit_params = {
                    "model": use_model,
                    "previous_response_id": response.id,
                    "input": tool_results,
                }
                if "tools" in create_params:
                    submit_params["tools"] = create_params["tools"]
                if use_model in ("gpt-5.1", "o1", "o3"):
                    submit_params["reasoning"] = {"effort": use_reasoning}
                else:
                    submit_params["temperature"] = 0.7

                async def _submit_call():
                    return await self.client.responses.create(**submit_params)

                response = await async_retry_with_backoff(_submit_call)

        if iteration >= max_tool_iterations:
            logs.append(f"⚠️ Tool loop limit reached ({max_tool_iterations} iterations)")

        response_text = response.output_text

        # Auto-memory: evaluate and store salient exchanges
        should_auto_remember = auto_remember if auto_remember is not None else self.auto_memory_enabled
        if should_auto_remember and self.auto_memory:
            signal = await self.auto_memory.evaluate(user_query, response_text)
            if signal.should_remember and signal.memory_text:
                # Use structured memory format for better retrieval handling
                from .auto_memory import format_structured_memory
                structured_memory = format_structured_memory(
                    text=signal.memory_text,
                    kind=signal.kind,
                    meta={
                        "source": "auto_memory",
                        "salience": signal.salience,
                        "reason": signal.reason,
                    }
                )
                await self.remember(structured_memory, metadata={
                    "source": "auto_memory",
                    "kind": signal.kind,
                    "salience": signal.salience,
                })
                logs.append(f"💾 Auto-saved ({signal.kind}): {signal.reason} (salience: {signal.salience:.2f})")

        return response_text, response.id, memories, logs

    async def bulk_learn_texts(
        self,
        texts: List[str],
        metadata: Optional[Dict] = None
    ) -> int:
        """
        Learn multiple text chunks concurrently.
        More efficient than calling remember() in a loop.
        """
        return await self.remember_batch(texts, metadata)

    def get_stats(self) -> Dict:
        """Get memory statistics."""
        return {
            "l2_memories": self.vector_index.get_entry_count(),
            "l1_cache_size": len(list(self.local_cache)),
        }

    def record_outcome(
        self,
        memory_id: int,
        outcome: str,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Record whether a retrieved memory was helpful.

        This updates the memory's utility_score using EWMA (Exponentially Weighted
        Moving Average), allowing the system to learn which memories actually help
        users rather than just which are semantically similar.

        Note: This is a sync method since the index operations are fast.

        Args:
            memory_id: Internal ID from recall results (with include_metadata=True)
            outcome: "success" (memory helped), "failure" (memory was unhelpful),
                    or "neutral" (no clear signal)
            metadata: Optional context about the outcome (reserved for future use)

        Returns:
            Updated entry dict with new utility scores:
                - utility_score: EWMA-smoothed utility (0-1)
                - success_count: Total successful retrievals
                - failure_count: Total failed retrievals
                - last_outcome_at: ISO timestamp of this update
                - is_pattern: True if promoted to "proven useful" tier

        Raises:
            ValueError: If outcome is not "success", "failure", or "neutral"
            KeyError: If memory_id not found in index

        Example:
            # Get memories with IDs
            memories, logs = await memory.recall("my query", include_metadata=True)

            # After user feedback or implicit signal
            for mem in memories:
                if user_found_helpful(mem):
                    memory.record_outcome(mem["id"], "success")
                else:
                    memory.record_outcome(mem["id"], "failure")
        """
        if outcome not in OUTCOME_VALUES:
            raise ValueError(
                f"Invalid outcome: {outcome}. Must be one of {list(OUTCOME_VALUES.keys())}"
            )

        entry = self.vector_index.get_entry(memory_id)
        if not entry:
            raise KeyError(f"Memory not found: {memory_id}")

        # EWMA update: new = alpha * value + (1 - alpha) * old
        old_utility = entry.get("utility_score", 0.5)
        value = OUTCOME_VALUES[outcome]
        new_utility = OUTCOME_EWMA_ALPHA * value + (1 - OUTCOME_EWMA_ALPHA) * old_utility

        # Update counts
        success_count = entry.get("success_count", 0)
        failure_count = entry.get("failure_count", 0)
        if outcome == "success":
            success_count += 1
        elif outcome == "failure":
            failure_count += 1

        # Check for pattern promotion
        is_pattern = entry.get("is_pattern", False)
        if not is_pattern:
            if success_count >= PATTERN_MIN_SUCCESSES and new_utility >= PATTERN_MIN_UTILITY:
                is_pattern = True

        # Apply updates
        updates = {
            "utility_score": new_utility,
            "success_count": success_count,
            "failure_count": failure_count,
            "last_outcome_at": datetime.now().isoformat(),
            "is_pattern": is_pattern,
        }
        self.vector_index.update_entry(memory_id, **updates)
        self.vector_index.save()  # Persist changes

        return {**entry, **updates}

    # ==========================================================================
    # Thread Persistence Methods (async file I/O)
    # ==========================================================================

    async def save_threads(self, threads: Dict[str, Dict]) -> None:
        """
        Save all conversation threads to disk.

        Args:
            threads: Dict mapping thread names to thread data
        """
        data = {"version": self._thread_storage.VERSION, "threads": threads}
        temp_path = self._thread_storage.threads_file + ".tmp"
        async with aiofiles.open(temp_path, 'w') as f:
            await f.write(json.dumps(data, indent=2))
        os.replace(temp_path, self._thread_storage.threads_file)

    async def load_threads(self) -> Dict[str, Dict]:
        """
        Load conversation threads from disk.

        Returns:
            Dict mapping thread names to thread data.
        """
        if not os.path.exists(self._thread_storage.threads_file):
            return {}
        try:
            async with aiofiles.open(self._thread_storage.threads_file, 'r') as f:
                content = await f.read()
                data = json.loads(content)
                return data.get("threads", {})
        except (json.JSONDecodeError, IOError):
            return {}

    async def save_thread(self, name: str, thread: Dict) -> None:
        """
        Save a single conversation thread.

        Args:
            name: Thread name/identifier
            thread: Thread data dict
        """
        threads = await self.load_threads()
        threads[name] = thread
        await self.save_threads(threads)

    async def get_thread(self, name: str) -> Optional[Dict]:
        """
        Get a single thread by name.

        Args:
            name: Thread name/identifier

        Returns:
            Thread data dict, or None if not found
        """
        threads = await self.load_threads()
        return threads.get(name)

    async def delete_thread(self, name: str) -> bool:
        """
        Delete a conversation thread from persistent storage.

        Args:
            name: Thread name to delete

        Returns:
            True if deleted, False if thread didn't exist
        """
        threads = await self.load_threads()
        if name in threads:
            del threads[name]
            await self.save_threads(threads)
            return True
        return False

    # ==========================================================================
    # Backup and Export Methods
    # ==========================================================================

    def export_all(
        self,
        include_vectors: bool = True,
        include_threads: bool = True,
    ) -> Dict:
        """
        Export all memory data to a JSON-serializable dict.

        Note: This is sync because the actual work is fast (in-memory).

        Args:
            include_vectors: Include embedding vectors
            include_threads: Include conversation threads

        Returns:
            Complete backup dict
        """
        return self._backup.export_all(
            include_vectors=include_vectors,
            include_threads=include_threads,
        )

    async def backup(self, backup_name: Optional[str] = None) -> Dict:
        """
        Create a timestamped backup of all memory data.

        Args:
            backup_name: Optional custom name (without .json)

        Returns:
            {"path": "backups/...", "stats": {...}}
        """
        # Export data (sync, fast)
        data = self._backup.export_all(include_vectors=True, include_threads=True)

        # Generate filename
        if backup_name:
            safe_name = "".join(c for c in backup_name if c.isalnum() or c in "-_")
            filename = f"{safe_name}.json"
        else:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"backup_{timestamp}.json"

        backup_path = os.path.join(self._backup.backups_dir, filename)
        relative_path = os.path.join("backups", filename)

        # Write async
        async with aiofiles.open(backup_path, 'w') as f:
            await f.write(json.dumps(data, indent=2))

        return {
            "path": relative_path,
            "stats": {
                "memory_count": data["metadata"]["memory_count"],
                "thread_count": data["metadata"]["thread_count"],
                "created_at": data["created_at"],
            }
        }

    async def restore(
        self,
        backup_name: str,
        merge: bool = False,
        re_embed: bool = False,
    ) -> Dict:
        """
        Restore memory from a backup file.

        Args:
            backup_name: Backup filename (with or without .json)
            merge: If True, merge with existing data. If False, replace.
            re_embed: If True, recompute vectors.

        Returns:
            Restore statistics dict

        Raises:
            FileNotFoundError: If backup doesn't exist
        """
        backup_path = self._backup.get_backup_path(backup_name)

        # Read async
        async with aiofiles.open(backup_path, 'r') as f:
            content = await f.read()
            data = json.loads(content)

        # Most restore logic is sync (fast index operations)
        # Only re-embedding needs async
        if re_embed:
            # Re-embed memories async
            memories = data.get("memories", [])
            for memory in memories:
                vector = await self._get_embedding(memory["text"])
                memory["vector"] = vector.tolist()

        # Now do sync restore with pre-computed vectors
        self._backup.vector_index = self.vector_index
        # Temporarily mark as having vectors
        if "metadata" in data:
            data["metadata"]["include_vectors"] = True

        # Write modified data to temp file and restore
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            # Rename to backup dir temporarily
            temp_backup_name = f"_temp_restore_{os.getpid()}.json"
            final_temp_path = os.path.join(self._backup.backups_dir, temp_backup_name)
            os.rename(temp_path, final_temp_path)

            result = self._backup.restore_backup(
                backup_name=temp_backup_name,
                merge=merge,
                re_embed=False,  # Already re-embedded above
            )

            # Clean up temp backup
            os.remove(final_temp_path)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise

        self.vector_index = self._backup.vector_index
        if re_embed:
            result["re_embedded"] = len(data.get("memories", []))

        return result

    def list_backups(self) -> List[Dict]:
        """
        List available backups.

        Returns:
            List of backup info dicts
        """
        return self._backup.list_backups()

    def delete_backup(self, backup_name: str) -> bool:
        """
        Delete a backup file.

        Args:
            backup_name: Backup filename

        Returns:
            True if deleted, False if didn't exist
        """
        return self._backup.delete_backup(backup_name)
