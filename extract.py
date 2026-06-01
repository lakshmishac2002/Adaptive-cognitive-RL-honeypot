import sys
from pypdf import PdfReader

def extract(pdf_path, out_path):
    try:
        reader = PdfReader(pdf_path)
        with open(out_path, 'w', encoding='utf-8') as f:
            for i, page in enumerate(reader.pages):
                f.write(f"--- Page {i+1} ---\n")
                f.write(page.extract_text() + "\n")
        print(f"Successfully extracted {pdf_path}")
    except Exception as e:
        print(f"Error extracting {pdf_path}: {e}")

extract('ppt.pdf', 'ppt_text.txt')
extract('template.pdf', 'template_text.txt')
