import docx
from backend.domain.interfaces import DocumentLoader

class DocxLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        doc = docx.Document(file_path)
        return "\n".join([p.text for p in doc.paragraphs])