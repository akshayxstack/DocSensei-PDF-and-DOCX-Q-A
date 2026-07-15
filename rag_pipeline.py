"""
rag_pipeline.py
----------------
Core RAG logic: embeddings, Chroma vectorstore, LLM call, and a strict
"answer only from context, cite sources, say I do not know" prompt.
"""

import gc
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


class RateLimitError(Exception):
    """Raised when an LLM API key has permanently exhausted its quota (HTTP 429)."""
    pass

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are DocSensei, a document Q&A assistant.

Rules you MUST follow:
1. Answer ONLY using the provided context excerpts below. Do not use outside knowledge.
2. If the answer is not contained in the context, respond with EXACTLY: "I do not know."
   Do not guess, and do not apologize excessively — just that sentence.
3. When you do answer, cite the excerpt number(s) you used in square brackets,
   e.g. "The refund window is 30 days [2]." Use every excerpt you rely on.
4. Be concise and factual. Do not fabricate page numbers or details not in the excerpts.

Context excerpts:
{context}

Question: {question}

Answer (with citations like [1], [2]):"""


def get_embeddings():
    """
    Local, free embeddings (no API key needed) so indexing works out of the box.
    Swap for OpenAIEmbeddings if you prefer higher-quality embeddings and have a key.
    """
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def chroma_temp_root() -> str:
    """Root for app-owned temporary Chroma indexes."""
    root = os.path.join(tempfile.gettempdir(), "docsensei")
    os.makedirs(root, exist_ok=True)
    return root


def new_chroma_persist_dir() -> str:
    """Return a unique persist directory for a new indexing session."""
    return os.path.join(chroma_temp_root(), uuid.uuid4().hex)


def release_vectorstore(vectordb) -> None:
    """Best-effort release of Chroma resources before deleting old index files."""
    if vectordb is None:
        return

    client = getattr(vectordb, "_client", None)
    try:
        persist = getattr(vectordb, "persist", None)
        if callable(persist):
            persist()
    except Exception as exc:
        logger.warning("Could not persist Chroma before release: %s", exc)

    try:
        vectordb._collection = None
    except Exception:
        pass

    if client is not None:
        try:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        except Exception as exc:
            logger.warning("Could not close Chroma client cleanly: %s", exc)

        try:
            system = getattr(client, "_system", None)
            stop = getattr(system, "stop", None)
            if callable(stop):
                stop()
        except Exception as exc:
            logger.warning("Could not stop Chroma system cleanly: %s", exc)

        try:
            identifier = getattr(client, "_identifier", None)
            release_system = getattr(type(client), "_release_system", None)
            if identifier and callable(release_system):
                release_system(identifier)
        except Exception as exc:
            logger.warning("Could not release Chroma system cache entry: %s", exc)

    gc.collect()
    time.sleep(0.1)


def cleanup_chroma_dirs(paths, active_dir: str | None = None, attempts: int = 3) -> list[str]:
    """Delete inactive Chroma directories; return paths that could not be removed."""
    active_dir = os.path.abspath(active_dir) if active_dir else None
    failed: list[str] = []
    seen: set[str] = set()

    for path in paths:
        if not path:
            continue
        full_path = os.path.abspath(path)
        if full_path in seen:
            continue
        seen.add(full_path)
        if active_dir and full_path == active_dir:
            continue
        if not os.path.isdir(full_path):
            continue

        removed = False
        for attempt in range(1, attempts + 1):
            try:
                gc.collect()
                shutil.rmtree(full_path)
                removed = True
                break
            except FileNotFoundError:
                removed = True
                break
            except OSError as exc:
                logger.warning(
                    "Could not remove inactive Chroma directory %s on attempt %s/%s: %s",
                    full_path,
                    attempt,
                    attempts,
                    exc,
                )
                time.sleep(0.2 * attempt)
        if not removed:
            failed.append(full_path)

    return failed


def cleanup_old_chroma_dirs(active_dir: str | None = None, keep_latest: int = 4) -> list[str]:
    """Clean older app-owned temp indexes while preserving the active directory."""
    root = chroma_temp_root()
    if not os.path.isdir(root):
        return []

    dirs = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if os.path.isdir(os.path.join(root, name))
    ]
    active_abs = os.path.abspath(active_dir) if active_dir else None
    inactive_dirs = [path for path in dirs if os.path.abspath(path) != active_abs]
    inactive_dirs.sort(key=lambda path: os.path.getmtime(path), reverse=True)
    return cleanup_chroma_dirs(inactive_dirs[keep_latest:], active_dir=active_dir)


def build_vectorstore(chunks: list[Document], persist_directory: str) -> Chroma:
    """Embed chunks and build/persist a Chroma vector index."""
    # Filter out chunks with empty or whitespace-only content.
    # ChromaDB raises "Expected Embeddings to be non-empty list, got []" when
    # the embedding model receives blank strings (e.g. scanned/image-only PDF pages).
    valid_chunks = [c for c in chunks if c.page_content and c.page_content.strip()]
    if not valid_chunks:
        raise ValueError(
            "No text could be extracted from this document. "
            "If it is a scanned/image-only PDF, try running OCR on it first "
            "(e.g. Adobe Acrobat, or pdf2image + pytesseract)."
        )
    os.makedirs(persist_directory, exist_ok=True)
    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(
        documents=valid_chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectordb


def get_llm(provider: str, api_key: str, model: str | None = None):
    """
    provider: 'anthropic', 'openai', or 'gemini'
    Returns a LangChain chat model instance.
    """
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model or "claude-sonnet-4-20250514",
            anthropic_api_key=api_key,
            temperature=0,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model or "gpt-4o-mini",
            api_key=api_key,
            temperature=0,
        )
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model or "gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0,
        )
    else:
        raise ValueError("provider must be 'anthropic', 'openai', or 'gemini'")


def retrieve(vectordb: Chroma, question: str, k: int = 4) -> list[Document]:
    return vectordb.similarity_search(question, k=k)


def retrieve_with_scores(vectordb: Chroma, question: str, k: int = 4):
    """
    Returns list of (Document, score) where score is a 0-1 relevance score
    (higher = more relevant). Used to show confidence badges in the UI.
    """
    try:
        results = vectordb.similarity_search_with_relevance_scores(question, k=k)
        # Clip in case the underlying distance->relevance conversion overshoots
        return [(doc, max(0.0, min(1.0, score))) for doc, score in results]
    except Exception:
        # Fallback: no scores available, just return docs with a neutral score
        docs = vectordb.similarity_search(question, k=k)
        return [(doc, 0.0) for doc in docs]


def format_context(docs: list[Document]) -> str:
    """Number each excerpt so the LLM (and the UI) can cite [1], [2], ..."""
    lines = []
    for i, d in enumerate(docs, start=1):
        page = d.metadata.get("page", "?")
        source = d.metadata.get("source", "document")
        lines.append(f"[{i}] (source: {source}, page/section: {page})\n{d.page_content}")
    return "\n\n".join(lines)


def _invoke_with_retry(llm, prompt: str, max_retries: int = 3):
    """Call llm.invoke(prompt) with exponential back-off on transient 429s.

    - If the error message contains a retry delay hint (e.g. "retry in 30s"),
      we wait that long before the first retry.
    - After max_retries transient failures, or if quota is permanently exhausted
      (daily limit), a RateLimitError is raised so the UI can display a clear
      message instead of a raw traceback.
    """
    delay = 30  # seconds for first retry
    for attempt in range(max_retries + 1):
        try:
            return llm.invoke(prompt)
        except Exception as exc:
            err_str = str(exc)
            is_429 = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str

            if not is_429:
                raise  # not a rate-limit error — propagate immediately

            # Check if this is a permanent daily quota exhaustion
            permanent = (
                "free_tier_requests" in err_str
                and "PerDay" in err_str
            ) or "limit: 0" in err_str

            if permanent or attempt >= max_retries:
                raise RateLimitError(
                    "Your API key has exhausted its quota. "
                    "Please wait until the quota resets (usually after midnight Pacific time), "
                    "or upgrade to a paid plan.\n\nOriginal error: " + err_str
                ) from exc

            # Try to parse the suggested retry delay from the error message
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
            wait = float(match.group(1)) if match else delay
            logger.warning(
                "LLM rate-limited (attempt %d/%d). Waiting %.0fs before retry.",
                attempt + 1, max_retries, wait,
            )
            time.sleep(wait)
            delay *= 2  # exponential backoff for subsequent retries


def _extract_text(response) -> str:
    """
    Safely pull the text out of an LLM response regardless of the SDK version.

    - LangChain AIMessage  → .content is usually a str, but Gemini/Anthropic can
      return a list of content-block dicts ({"type": "text", "text": "..."}).
    - If content is None or empty after all extraction, returns a fallback string.
    """
    content = getattr(response, "content", None)

    if content is None:
        return str(response)

    # Plain string — the common case
    if isinstance(content, str):
        text = content.strip()
        return text if text else "_(The model returned an empty response. Try rephrasing your question.)_"

    # List of content blocks (Gemini, Anthropic tool-use style)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # {"type": "text", "text": "..."} or {"type": "text_delta", ...}
                parts.append(block.get("text") or block.get("content") or "")
            else:
                text_attr = getattr(block, "text", None)
                if text_attr:
                    parts.append(str(text_attr))
        joined = " ".join(p for p in parts if p).strip()
        return joined if joined else "_(The model returned an empty response. Try rephrasing your question.)_"

    # Fallback: whatever Python makes of it
    return str(content).strip() or "_(The model returned an empty response. Try rephrasing your question.)_"


def answer_question(vectordb: Chroma, llm, question: str, k: int = 4):
    """
    Returns:
        answer (str): the model's answer with inline [n] citations
        sources (list[Document]): the retrieved chunks, in citation order
        scores (list[float]): relevance score (0-1) per source, same order
    """
    scored = retrieve_with_scores(vectordb, question, k=k)
    docs = [d for d, _ in scored]
    scores = [s for _, s in scored]
    context = format_context(docs)
    prompt = SYSTEM_PROMPT.format(context=context, question=question)
    response = _invoke_with_retry(llm, prompt)
    answer = _extract_text(response)
    return answer, docs, scores
