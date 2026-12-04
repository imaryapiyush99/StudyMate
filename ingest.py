import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter


def extract_pages(file, file_name: str) -> list[dict[str, int | str]]:
    """Extracts non-empty text from each page of a PDF file."""
    with pdfplumber.open(file) as pdf:
        pages = []
        for i, page in enumerate(pdf.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"page": i + 1, "source": file_name, "text": text})
    if not pages:
        raise ValueError(f"No extractable text found in {file_name}.")
    return pages


def chunk_pages(pages: list[dict[str, int | str]], source: str, chunk_size: int = 1500, overlap: int = 150) -> list[dict[str, int | str]]:
    """Splits extracted page text into smaller overlapping chunks."""
    chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    for page in pages:
        text = page["text"]
        if not text or not text.strip():
            continue
        for split in splitter.split_text(text):
            if split.strip():
                chunks.append({"source": page["source"], "page": page["page"], "text": split})
    return chunks


def ingest_pdf(file, file_name: str) -> list[dict[str, int | str]]:
    """Extracts text from a PDF file and splits it into chunks."""
    try:
        pages = extract_pages(file, file_name=file_name)
        return chunk_pages(pages, source=file_name)
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Failed to ingest PDF: {e}")
