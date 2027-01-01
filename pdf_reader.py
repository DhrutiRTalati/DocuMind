
import pymupdf
import os

def extract_pdf_text(pdf_path):

    # Check whether PDF exists
    if not os.path.exists(pdf_path):
        print("Error: PDF file not found!")
        return []

    extracted_pages = []

    try:
        # Open the PDF
        document = pymupdf.open(pdf_path)

        print(f"\nPDF opened successfully!")
        print(f"Total pages: {len(document)}")

        # Extract text from every page
        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text")

            extracted_pages.append({
                "page": page_number,
                "text": text
            })

        document.close()

        return extracted_pages

    except Exception as e:
        print("Error reading PDF:", e)
        return []


# Main program
if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    pages = extract_pdf_text(pdf_path)

    if pages:

        print("\n========== EXTRACTED PDF TEXT ==========")

        for page in pages:
            print(f"\n--- Page {page['page']} ---")
            print(page["text"][:1500])

        print("\n========== EXTRACTION COMPLETED ==========")

        empty_pages = [
            page["page"] for page in pages if not page["text"].strip()
        ]

        if empty_pages:
            print("Pages without extractable text:", empty_pages)
            print("These may contain scanned images.")

