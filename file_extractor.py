
from pathlib import Path
from pypdf import PdfReader
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def extract_text(file_path):
    """Extract readable text from a supported document."""
    path = Path(file_path)

    try:
        if path.suffix.lower() == ".txt":
            return path.read_text(
                encoding="utf-8", errors="ignore"
            )

        elif path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif path.suffix.lower() == ".docx":
            document = Document(str(path))
            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

    except Exception as error:
        print(f"Could not read {path.name}: {error}")

    return ""


def scan_folder(folder_path):
    """Find supported documents inside a selected folder."""
    documents = []

    for path in Path(folder_path).rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        # Skip temporary Word files.
        if path.name.startswith("~$"):
            continue

        text = extract_text(path)

        if text.strip():
            documents.append({
                "name": path.name,
                "path": str(path.resolve()),
                "text": text
            })

    return documents
