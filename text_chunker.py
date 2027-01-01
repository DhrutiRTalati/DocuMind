
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pdf_reader import extract_pdf_text


def create_chunks(pages):

    # Configure the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    # Split each page separately
    for page in pages:

        text = page["text"]

        chunks = text_splitter.split_text(text)

        # Store chunks with their page numbers
        for chunk in chunks:

            all_chunks.append({
                "text": chunk,
                "page": page["page"]
            })

    return all_chunks


# Main program
if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    pages = extract_pdf_text(pdf_path)

    if pages:

        chunks = create_chunks(pages)

        print("\n========== TEXT CHUNKING RESULTS ==========")

        print("Total pages:", len(pages))
        print("Total chunks:", len(chunks))

        for i, chunk in enumerate(chunks[:5], start=1):

            print(f"\n--- Chunk {i} ---")
            print("Page:", chunk["page"])
            print("Text:", chunk["text"])

        print("\n========== CHUNKING COMPLETED ==========")
