from dataclasses import dataclass
from typing import Dict, Any, List, Optional

@dataclass
class Chunk:
    text: str
    metadata: Dict[str, Any]

@dataclass
class Document:
    filename: str
    content: str
    chunks: Optional[List[Chunk]] = None

@dataclass
class Answer:
    text: str
    sources: List[Dict]
    confidence: float