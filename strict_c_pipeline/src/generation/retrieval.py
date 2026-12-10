import os
import re
from typing import List, Dict, Any

class RetrievalEngine:
    """
    Semantic Retrieval Engine for grounding Teacher prompts in authoritative specs.
    Uses SentenceTransformers for semantic search, falls back to keyword matching.
    """
    def __init__(self, catalog_paths: List[str]):
        self.catalog_paths = catalog_paths
        self.chunks = []
        self.embeddings = None
        self.model = None
        self.util = None
        
        self._load_and_chunk()
        if os.getenv("STRICT_C_ENABLE_SEMANTIC_RETRIEVAL", "").strip().lower() in {"1", "true", "yes", "on"}:
            try:
                from sentence_transformers import SentenceTransformer, util
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
                self.embeddings = self.model.encode([c['text'] for c in self.chunks], convert_to_tensor=True)
                self.util = util
            except Exception as e:
                print(f"Warning: Could not initialize embedding model: {e}")
                self.model = None
                self.embeddings = None
                self.util = None

    def _load_and_chunk(self):
        """Simple markdown chunker based on headers."""
        for path in self.catalog_paths:
            if not os.path.exists(path):
                continue
            with open(path, "r") as f:
                content = f.read()
                # Chunk by ## headers
                sections = re.split(r'\n(?=## )', content)
                for sec in sections:
                    lines = sec.strip().split('\n')
                    if not lines: continue
                    title = lines[0].replace('## ', '').strip()
                    self.chunks.append({
                        "source": os.path.basename(path),
                        "topic": title,
                        "text": sec.strip()
                    })

    _MIN_SEMANTIC_SCORE = 0.2   # cosine floor for the semantic path (all-MiniLM); below -> not grounding
    # codex sample-gen audit (LOW, high-effort rerun): a single GENERIC-word overlap (e.g. "the", "a",
    # "return") is not relevance, yet it was enough to inject a whole catalog chunk as grounding. Discount
    # these common tokens from the keyword overlap so a chunk must share a MEANINGFUL term to qualify.
    _KEYWORD_STOPWORDS = frozenset({
        "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "with", "as",
        "by", "that", "this", "it", "at", "from", "return", "returns", "value", "values", "using", "use",
        "given", "write", "implement", "function", "code", "c", "int", "void",
    })

    def retrieve(self, query: str, k: int = 2) -> str:
        """Retrieves top-K relevant chunks."""
        if not self.chunks:
            return ""

        # gen-audit LOW: apply a RELEVANCE FLOOR on both paths so an IRRELEVANT chunk is never injected
        # as "grounding". Without it the semantic path returned top-k regardless of score, and the keyword
        # path returned the first k even when EVERY overlap is 0 (no shared words). Below the floor on both
        # sides -> ungrounded '' (the same signal the empty-catalog branch above returns).
        if self.model and self.embeddings is not None and self.util is not None:
            query_emb = self.model.encode(query, convert_to_tensor=True)
            hits = self.util.semantic_search(query_emb, self.embeddings, top_k=k)[0]
            results = [self.chunks[hit['corpus_id']]['text']
                       for hit in hits if float(hit.get('score', 0.0)) >= self._MIN_SEMANTIC_SCORE]
        else:
            # Fallback: Simple keyword overlap, discounting generic stopwords (see _KEYWORD_STOPWORDS).
            query_words = set(re.findall(r'\w+', query.lower())) - self._KEYWORD_STOPWORDS
            def score(chunk_text):
                chunk_words = set(re.findall(r'\w+', chunk_text.lower())) - self._KEYWORD_STOPWORDS
                return len(query_words.intersection(chunk_words))

            scored = sorted(((score(c['text']), c['text']) for c in self.chunks),
                            key=lambda st: st[0], reverse=True)
            results = [text for s, text in scored if s > 0][:k]   # drop chunks with no MEANINGFUL overlap

        return "\n\n---\n\n".join(results)
