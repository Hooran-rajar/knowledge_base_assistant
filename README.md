
# 🎓 University Student & Academic Knowledge Assistant

An AI-powered University Student and Academic Knowledge Assistant built using Retrieval-Augmented Generation (RAG).

The application enables students to ask natural-language questions about university policies, academic regulations, student services, and other institutional information using multiple PDF documents as its knowledge source.

The system combines semantic search, vector similarity retrieval, and Large Language Models to provide context-grounded answers with document-level source traceability.

---

## 🚀 Project Overview

The University Knowledge Assistant is designed to provide a centralized and intelligent interface for accessing academic information.

Instead of manually searching through multiple PDF documents, students can ask questions and receive relevant answers generated from the university knowledge base.

The application uses pre-generated document embeddings stored in FAISS, avoiding repeated document embedding generation during application runtime.

### Key Features

- Multi-document PDF knowledge base.
- Retrieval-Augmented Generation (RAG).
- Semantic search using Sentence Transformers.
- FAISS vector database.
- Groq-powered AI responses.
- Document and page-level source references.
- Configurable technical explanation levels.
- Configurable response length.
- Adjustable retrieval parameters.
- Conversation history.
- Knowledge base explorer.
- Strict document-grounded response instructions.
- Professional university-style interface.

---

## 🏗️ System Architecture

```text
             UNIVERSITY PDF DOCUMENTS
                       |
                       v
              GOOGLE COLAB PIPELINE
                       |
                       v
               TEXT EXTRACTION
                       |
                       v
                 TEXT CHUNKING
                       |
                       v
              SENTENCE TRANSFORMERS
                       |
                       v
                FAISS DATABASE
                       |
              -------------------
              |        |        |
              v        v        v
          index.faiss chunks  config
                       |
                       v
               STREAMLIT APP
                       |
                 STUDENT QUERY
                       |
                       v
              QUERY EMBEDDING
                       |
                       v
                FAISS SEARCH
                       |
                       v
             RETRIEVED DOCUMENTS
                       |
                       v
                 GROQ LLM
                       |
                       v
             CONTEXTUAL ANSWER
                       |
                       v
             SOURCE REFERENCES
```

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Streamlit | User interface |
| FAISS | Vector similarity search |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| Groq | LLM inference |
| NumPy | Numerical operations |
| PyMuPDF | PDF text extraction during indexing |

---

## 📁 Project Structure

```text
university-knowledge-assistant/
│
├── app.py
├── requirements.txt
├── README.md
│
└── faiss_index/
    ├── index.faiss
    ├── chunks.json
    ├── config.json
    └── documents_manifest.json
```

### Knowledge Base Files

| File | Description |
|---|---|
| index.faiss | Pre-generated FAISS vector index |
| chunks.json | Text chunks and source metadata |
| config.json | Embedding and index configuration |
| documents_manifest.json | Original document inventory |

---

## 🧠 RAG Implementation

### 1. Document Processing

University PDF documents are downloaded and processed using Google Colab.

The indexing pipeline performs:

- PDF text extraction.
- Page-wise content processing.
- Text cleaning.
- Overlapping text chunking.
- Embedding generation.
- FAISS indexing.
- Metadata storage.

### 2. Embedding Model

Model:

`sentence-transformers/all-MiniLM-L6-v2`

Embedding dimension:

`384`

The document embeddings are generated once during the indexing stage.

At runtime, the application generates embeddings only for incoming student queries.

### 3. Vector Database

FAISS uses:

`IndexFlatIP`

The vectors are normalized before indexing. Inner-product search on normalized vectors provides cosine similarity retrieval.

### 4. Metadata and Source Traceability

Every stored chunk contains metadata including:

- Document ID.
- Source filename.
- Source path.
- Page number.
- Page count.
- Chunk index.
- Chunk ID.
- SHA-256 document hash.

This metadata supports document-level source identification.

### 5. LLM Integration

Groq provides language model inference.

Default model:

`openai/gpt-oss-20b`

The LLM receives the student's question and retrieved document context.

The assistant is instructed to avoid unsupported university-specific claims and report when information cannot be found.

---

## ⚙️ Local Installation

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project

```bash
cd university-knowledge-assistant
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment

Windows:

```powershell
venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure the Groq API key

Create a `.streamlit` directory and a `secrets.toml` file inside it.

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Never upload your actual API key to GitHub.

### Step 7: Run the application

```bash
streamlit run app.py
```

---

## ☁️ Streamlit Cloud Deployment

1. Upload the complete project to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the project repository.
5. Choose `app.py` as the main application file.
6. Select Python 3.11.
7. Open the application settings and configure your secrets.

Add:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

8. Deploy the application.

---

## 🔐 Knowledge Grounding

The assistant follows document-grounding instructions:

- Answers are based on retrieved university documents.
- Unsupported university-specific information must not be invented.
- Missing information should be reported clearly.
- Retrieved source documents and page numbers are displayed.
- Similarity scores help identify retrieved content.

Note: Retrieval scores are similarity measurements, not probabilities of factual correctness. LLM-generated answers should still be evaluated against their cited source documents.

---

## 📌 Important Configuration

The application expects the same embedding model used during the Colab indexing process.

Do not change the embedding model without rebuilding the FAISS index.

The application loads the pre-generated document vectors and metadata. It does not reprocess the original PDFs at startup.

The embedding model is loaded for query encoding, which is necessary for semantic retrieval.

---

## 🔮 Future Enhancements

- Student authentication.
- University-specific access control.
- Administrative knowledge-base management.
- Multiple university repositories.
- Conversation persistence.
- Improved retrieval and reranking.
- PDF source previews.
- Feedback and answer evaluation.
- Analytics dashboard.
- Multilingual academic assistance.

---

## 🎯 Project Goal

To develop an intelligent, centralized, and accessible university knowledge platform that helps students retrieve academic information efficiently using Retrieval-Augmented Generation.

---

## 👩‍💻 Technologies

Python | Streamlit | FAISS | Sentence Transformers | Groq | RAG

**University Student & Academic Knowledge Assistant**
