# ingestion/pdf_loader.py
import fitz
import pdfplumber
import easyocr
from typing import List, Dict
import io
from PIL import Image
import numpy as np

# Initialize EasyOCR once
OCR_READER = easyocr.Reader(['en'], verbose=False)

def extract_pdf_elements(pdf_path: str) -> List[Dict[str, str]]:
    elements = []

    #PyMuPDF
    doc = fitz.open("qatar_test_doc.pdf")
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # Text 
        text = page.get_text("text").strip()
        if text:
            elements.append({"type": "text", "content": text, "page": page_num + 1})
        
        # Images OCR
        for img in page.get_images():
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            ocr_result = OCR_READER.readtext(np.array(pil_img), detail=0)
            ocr_text = " ".join(ocr_result).strip()
            if ocr_text:
                elements.append({
                    "type": "image",
                    "content": f"[OCR from figure] {ocr_text}",
                    "page": page_num + 1
                })
    doc.close()

    # TABLES (pdfplumber)
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            for i, table in enumerate(tables):
                if table and any(cell for row in table for cell in row if cell):
                    table_str = "\n".join(
                        " | ".join(str(cell) if cell else "" for cell in row) 
                        for row in table
                    )
                    elements.append({
                        "type": "table",
                        "content": f"[TABLE {i+1}]\n{table_str}",
                        "page": page_num + 1
                    })

    return elements