"""
chunking_strategies.py
-----------------------
Implements the two chunking strategies shown in the UI as "Strategy A" and
"Strategy B" -- both real LangChain splitters, matching the project brief's
tech stack (LangChain) and the comparison deliverable.

  Strategy A -> RecursiveCharacterTextSplitter (hierarchical separators,
                falls back \n\n -> \n -> ". " -> " " -> "")
  Strategy B -> CharacterTextSplitter (single separator, simpler/naiver)

Both preserve the source metadata (page/section) from document_loader.py
by copying it onto every chunk, plus adding a 'chunk_id' for citation display.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter

STRATEGY_A_NAME = "Strategy A"
STRATEGY_A_SPLITTER = "RecursiveCharacterTextSplitter"
STRATEGY_B_NAME = "Strategy B"
STRATEGY_B_SPLITTER = "CharacterTextSplitter"


def strategy_a_recursive(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Strategy A: RecursiveCharacterTextSplitter -- tries \\n\\n, then \\n,
    then sentence, then word boundaries, falling back only when needed.
    Generally keeps ideas more intact than a single fixed separator."""
    chunk_overlap = min(chunk_overlap, max(0, chunk_size // 2))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return _tag_chunks(chunks, STRATEGY_A_NAME, STRATEGY_A_SPLITTER)


def strategy_b_character(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 0
) -> list[Document]:
    """Strategy B: CharacterTextSplitter -- splits on a single separator
    (newline) and merges pieces up to chunk_size. Simpler, but more prone
    to cutting ideas mid-thought when that separator is sparse or dense."""
    chunk_overlap = min(chunk_overlap, max(0, chunk_size // 2))
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    return _tag_chunks(chunks, STRATEGY_B_NAME, STRATEGY_B_SPLITTER)


def _tag_chunks(chunks: list[Document], strategy_name: str, splitter_name: str) -> list[Document]:
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
        c.metadata["strategy"] = strategy_name
        c.metadata["splitter"] = splitter_name
    return chunks


STRATEGIES = {
    STRATEGY_A_NAME: {
        "splitter_name": STRATEGY_A_SPLITTER,
        "fn": strategy_a_recursive,
        "default_overlap": 200,
        "description": "Splits text recursively using separators (\\n\\n, \\n, .., etc.)",
    },
    STRATEGY_B_NAME: {
        "splitter_name": STRATEGY_B_SPLITTER,
        "fn": strategy_b_character,
        "default_overlap": 0,
        "description": "Splits text on a single separator (\\n)",
    },
}
