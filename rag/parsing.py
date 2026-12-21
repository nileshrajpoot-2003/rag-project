from __future__ import annotations

import statistics

import pymupdf as fitz
from langchain_core.documents import Document


def parse_pdf(
    file_bytes: bytes,
    filename: str,
    ocr_language: str = "eng",
    ocr_dpi: int = 200,
) -> list[Document]:
    if not file_bytes or not file_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is empty or is not a valid PDF.")

    documents = []
    current_section = "Document"
    try:
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
    except (fitz.FileDataError, RuntimeError) as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc

    with pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if not pdf.page_count:
            raise ValueError("The PDF contains no pages.")

        for page_number, page in enumerate(pdf, start=1):
            page_data = page.get_text("dict", sort=True)
            lines = []
            font_sizes = [
                span["size"]
                for block in page_data["blocks"]
                if block.get("type") == 0
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]
            median_font_size = statistics.median(font_sizes) if font_sizes else 0

            for block in page_data["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(
                        span.get("text", "") for span in spans
                    ).strip()
                    if not line_text:
                        continue

                    font_size = max(
                        (span.get("size", 0) for span in spans),
                        default=0,
                    )
                    is_bold = any(
                        "bold" in span.get("font", "").lower()
                        or span.get("flags", 0) & 16
                        for span in spans
                    )
                    is_heading = len(line_text) <= 120 and (
                        font_size >= max(14, median_font_size * 1.2)
                        or (is_bold and font_size >= median_font_size * 1.1)
                    )
                    if is_heading:
                        current_section = line_text
                        lines.append(f"# {line_text}")
                    else:
                        lines.append(line_text)

            page_text = "\n".join(lines).strip()
            if len(page_text) < 40 and page.get_images(full=True):
                try:
                    ocr_page = page.get_textpage_ocr(
                        language=ocr_language,
                        dpi=ocr_dpi,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        "This PDF needs OCR, but OCR could not run. Install Tesseract "
                        "and ensure it is available on PATH."
                    ) from exc
                ocr_text = page.get_text(
                    "text",
                    textpage=ocr_page,
                    sort=True,
                ).strip()
                if ocr_text:
                    page_text = ocr_text

            try:
                table_finder = page.find_tables()
            except (AttributeError, RuntimeError):
                table_finder = None
            if table_finder:
                extracted_tables = []
                for table in table_finder.tables:
                    rows = table.extract()
                    if rows:
                        extracted_tables.append(
                            "\n".join(
                                "\t".join(str(cell or "").strip() for cell in row)
                                for row in rows
                            )
                        )
                if extracted_tables:
                    page_text = "\n\n".join(
                        part
                        for part in (
                            page_text,
                            "Extracted table:\n" + "\n\n".join(extracted_tables),
                        )
                        if part
                    )

            if page_text:
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source": filename,
                            "page": page_number,
                            "section": current_section,
                        },
                    )
                )

    if not documents:
        raise ValueError("No readable text was found in the PDF, including with OCR.")
    return documents
