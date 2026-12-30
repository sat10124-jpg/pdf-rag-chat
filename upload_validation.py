from pathlib import PurePosixPath

MAX_BYTES = 10 * 1024 * 1024

def validate_pdf(filename, raw):
    # The name is used only for display, never to create a path.
    name = PurePosixPath((filename or "").replace("\\", "/")).name
    if not name.lower().endswith(".pdf"):
        raise ValueError("Please upload a PDF file.")
    if len(raw) > MAX_BYTES:
        raise ValueError("PDF must be 10 MB or smaller.")
    if not raw.startswith(b"%PDF-"):
        raise ValueError("This file does not appear to be a PDF.")
    return name
