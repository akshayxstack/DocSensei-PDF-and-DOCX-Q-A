"""
document_loader.py
-------------------
Loads a PDF or DOCX file into a list of LangChain Document objects,
preserving metadata needed for citations (source filename + page/section number).
"""

import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_core.documents import Document


def load_document(file_path: str) -> list[Document]:
    """
    Load a PDF or DOCX file and return a list of Documents.

    - PDFs: one Document per page, metadata['page'] = page number (1-indexed).
    - DOCX: python-docx doesn't have "pages", so we split by paragraph
      blocks and tag each chunk with a synthetic 'section' number so we
      still have something citable.
    """
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()  # already split per page, metadata has 'page' (0-indexed)
        for d in docs:
            d.metadata["source"] = filename
            # PyPDFLoader gives 0-indexed pages; make them human-friendly
            d.metadata["page"] = d.metadata.get("page", 0) + 1
        return docs

    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
        raw_docs = loader.load()  # returns ONE Document with all text
        full_text = raw_docs[0].page_content

        # Split into pseudo-sections by blank-line-separated paragraph blocks
        # so we have citable units similar to PDF pages.
        blocks = [b.strip() for b in full_text.split("\n\n") if b.strip()]

        # Group blocks into ~1 "section" per ~800 characters so sections
        # aren't too tiny (a paragraph) or too huge (whole doc).
        sections = []
        current = ""
        for b in blocks:
            if len(current) + len(b) > 800 and current:
                sections.append(current.strip())
                current = b
            else:
                current += ("\n\n" if current else "") + b
        if current:
            sections.append(current.strip())

        docs = []
        for i, sec in enumerate(sections, start=1):
            docs.append(
                Document(
                    page_content=sec,
                    metadata={"source": filename, "page": i, "unit": "section"},
                )
            )
        return docs

    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF or DOCX.")
