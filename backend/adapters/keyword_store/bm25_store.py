from rank_bm25 import BM25Okapi
from backend.domain.interfaces import KeywordStore
import nltk
from nltk.tokenize import word_tokenize
from typing import List, Dict

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

class BM25Store(KeywordStore):
    def __init__(self):
        self.index = None
        self.corpus = []
        self.metadatas = []

    def index(self, corpus: List[str], metadatas: List[Dict]):
        self.corpus = corpus
        self.metadatas = metadatas
        tokenized = [word_tokenize(doc.lower()) for doc in corpus]
        self.index = BM25Okapi(tokenized)

    def search(self, query: str, k: int) -> List[Dict]:
        if not self.index:
            return []
        tokenized_query = word_tokenize(query.lower())
        scores = self.index.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = []
        for idx in top_indices:
            results.append({
                "text": self.corpus[idx],
                "metadata": self.metadatas[idx] if idx < len(self.metadatas) else {},
                "score": float(scores[idx])
            })
        return results