
#  DocuMind – AI-Powered PDF Question Answering System

DocuMind is an AI-powered PDF Question Answering application that allows users to upload PDF documents and ask questions about their content using natural language.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate context-based answers using an LLM.

##  Features

- Upload and process PDF documents.
- Extract text from PDF files.
- Split documents into smaller text chunks.
- Generate semantic embeddings using Sentence Transformers.
- Retrieve relevant passages using cosine similarity.
- Generate answers using Groq LLM.
- Interactive chat interface built with Streamlit.
- Display retrieved passages and PDF page references.
- Filter low-similarity search results.

##  Technologies Used

- Python
- Streamlit
- Groq API
- Sentence Transformers
- NumPy
- PyMuPDF
- LangChain Text Splitters
- Python-dotenv

## System Architecture

1. User uploads a PDF.
2. PyMuPDF extracts the document text.
3. Text Splitter divides the content into chunks.
4. Sentence Transformer converts chunks into embeddings.
5. NumPy performs cosine similarity-based retrieval.
6. Relevant passages are passed to the Groq LLM.
7. The LLM generates an answer based on the retrieved context.
8. Streamlit displays the answer and source passages.

## Project Structure

```text
DocuMind/
│
├── app.py
├── rag_pipeline.py
├── vector_store.py
├── pdf_reader.py
├── text_chunker.py
├── test_groq.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
└── data/
    └── sample.pdf
```

##  Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DocuMind
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Groq API Key

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from https://console.groq.com/

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

##  Security

- API keys are stored in environment variables.
- The `.env` file is excluded from Git using `.gitignore`.

##  Future Improvements

- Support for multiple PDF uploads.
- Improved retrieval accuracy.
- Conversation memory.
- Document summarization.
- Deployment on Streamlit Community Cloud.

##  Author

Developed as a personal AI/ML project to explore Retrieval-Augmented Generation, semantic search, and Large Language Models.
