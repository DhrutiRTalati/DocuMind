
import os
from dotenv import load_dotenv
from groq import Groq

from vector_store import (
    model,
    create_embeddings,
    search_similar_chunks
)

from pdf_reader import extract_pdf_text
from text_chunker import create_chunks


# LOAD API KEY
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found in .env file")

client = Groq(api_key=api_key)


# PREPARE PDF
def prepare_pdf(pdf_path):

    print("Reading PDF...")

    pages = extract_pdf_text(pdf_path)

    if not pages:
        return None, None

    print("Creating chunks...")

    chunks = create_chunks(pages)

    if not chunks:
        return None, None

    print("Generating embeddings...")

    embeddings = create_embeddings(chunks)

    print("PDF knowledge base ready!")

    return chunks, embeddings


# RETRIEVE RELEVANT CONTEXT
def retrieve_context(question, embeddings, chunks):

    results = search_similar_chunks(
        question,
        embeddings,
        chunks,
        top_k=3
    )

    # Filter irrelevant passages
    relevant_results = [
        result for result in results
        if result["score"] >= 0.15
    ]

    return relevant_results


# GENERATE ANSWER
def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "I could not find the answer in the uploaded PDF."

    context = ""

    for chunk in retrieved_chunks:
        context += f"\n[Page {chunk['page']}]\n{chunk['text']}\n"

    prompt = f"""
You are DocuMind, an intelligent PDF question-answering assistant.

Answer the user's question using ONLY the provided PDF context.

Rules:
1. Do not make up information.
2. If the answer is not present in the context, say:
   "I could not find the answer in the uploaded PDF."
3. Give clear and simple answers.
4. Mention the relevant page numbers.
5. Do not use outside knowledge.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=500
    )

    return response.choices[0].message.content


# MAIN PROGRAM
if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    chunks, embeddings = prepare_pdf(pdf_path)

    if chunks is None:
        print("Unable to process PDF.")
        exit()

    print("\n========== DOCUMIND IS READY ==========")

    while True:

        question = input("\nAsk a question (type 'exit' to stop): ")

        if question.lower().strip() == "exit":
            print("Thank you for using DocuMind!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        retrieved_chunks = retrieve_context(
            question,
            embeddings,
            chunks
        )

        answer = generate_answer(
            question,
            retrieved_chunks
        )

        print("\n========== DOCUMIND ANSWER ==========")
        print(answer)
        print("\n========== END ==========")
