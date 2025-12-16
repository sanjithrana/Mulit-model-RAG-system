# chunker.py
import re
from typing import List, Dict

class MultiModalChunker:
    """
    Implements modality-aware chunking per assignment specs:
    - Text: semantic splitting (paragraphs > sentences) with overlap
    - Tables/Images: kept atomic + prefixed for LLM citation
    - Preserves page number and type for source attribution
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_elements(self, elements: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Input: elements from pdf_loader.py = [{"type": "text"|"table"|"image", "content": str, "page": int}]
        Output: LLM-ready chunks with modality tags and page info
        """
        chunks = []

        for el in elements:
            typ = el["type"]
            content = el["content"]
            page = el["page"]

            if typ == "text":
                # Semantic chunking with overlap
                for chunk in self._split_text(content):
                    if chunk.strip():
                        chunks.append({
                            "type": "text",
                            "content": chunk.strip(),
                            "page": page
                        })
            elif typ == "table":
                # Keep tables whole; prepend tag for LLM
                tagged = f"[TABLE from page {page}]\n{content}"
                chunks.append({"type": "table", "content": tagged.strip(), "page": page})
            elif typ == "image":
                # Keep OCR output whole tag as figure
                tagged = f"[FIGURE from page {page}] {content}"
                chunks.append({"type": "image", "content": tagged.strip(), "page": page})

        return chunks

    def _split_text(self, text: str) -> List[str]:
        """Split by paragraphs first, then sentences if needed."""
        if len(text) <= self.chunk_size:
            return [text]

        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        chunks = []
        current = ""

        for para in paragraphs:
            combined = current + "\n\n" + para if current else para
            if len(combined) <= self.chunk_size:
                current = combined
            else:
                if current:
                    chunks.append(current)
                    # Overlap: carry last N words
                    words = current.split()
                    overlap = " ".join(words[-(self.chunk_overlap // 5):]) if words else ""
                    current = overlap + " " + para if overlap else para
                else:
                    # Paragraph too long sentence split
                    sentences = re.split(r'(?<=[.!?])\s+', para)
                    sent_chunk = ""
                    for sent in sentences:
                        test = (sent_chunk + " " + sent).strip() if sent_chunk else sent
                        if len(test) <= self.chunk_size:
                            sent_chunk = test
                        else:
                            if sent_chunk:
                                chunks.append(sent_chunk)
                                sent_chunk = sent
                    current = sent_chunk

        if current:
            chunks.append(current)
        return chunks