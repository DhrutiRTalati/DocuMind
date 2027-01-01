
import os
import json
import numpy as np

from sentence_transformers import SentenceTransformer
from text_chunker import create_chunks
from pdf_reader import extract_pdf_text


# Step 1: Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")


# Step 2: Convert chunks into embeddings
def create_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings.astype("float32")


# Step 3: Save vector database
def create_vector_database(chunks, embeddings):

    os.makedirs("vector_database", exist_ok=True)

    # Save embeddings
    np.save("vector_database/embeddings.npy", embeddings)

    # Save original text and page numbers
    with open(
        "vector_database/chunks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(chunks, file, ensure_ascii=False, indent=4)

    print("\nVector database created successfully!")

    return embeddings


# Step 4: Search for similar chunks
def search_similar_chunks(question, embeddings, chunks, top_k=3):

    # Convert question into embedding
    question_embedding = model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # Calculate similarity using NumPy
    similarity_scores = np.dot(
        embeddings,
        question_embedding[0]
    )

    # Get indices of top matching chunks
    top_indices = np.argsort(similarity_scores)[::-1][:top_k]

    results = []

    for idx in top_indices:

        results.append({
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"],
            "score": float(similarity_scores[idx])
        })

    return results


# Main program
if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    print("\nReading PDF...")

    pages = extract_pdf_text(pdf_path)

    if not pages:
        print("No PDF content found.")
        exit()

    print("\nCreating text chunks...")

    chunks = create_chunks(pages)

    if not chunks:
        print("No text chunks were created.")
        exit()

    print("Total chunks:", len(chunks))

    print("\nGenerating embeddings...")

    embeddings = create_embeddings(chunks)

    print("Embedding shape:", embeddings.shape)

    print("\nCreating vector database...")

    embeddings = create_vector_database(chunks, embeddings)

    question = input("\nAsk a question about your PDF: ")

    results = search_similar_chunks(
        question,
        embeddings,
        chunks
    )

    print("\n========== SEARCH RESULTS ==========")

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("Page:", result["page"])
        print("Similarity score:", round(result["score"], 4))
        print("Text:", result["text"])

    print("\n========== SEARCH COMPLETED ==========")
