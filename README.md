# Enterprise RAG Assistant

A chatbot that answers questions from private company documents (HR policies, IT SOPs, handbooks) and shows the exact source of every answer. If the answer is not in the documents, it says so instead of guessing.

**Live demo:** https://vineet-enterprise-rag.streamlit.app/

Built with Python, ChromaDB, Sentence-Transformers, an OpenAI-compatible LLM API (tested with Groq), and Streamlit.

## Demo

**Question answered from the HR policy, with sources**

![HR question](images/hr-question.png)

**Question answered from the IT security SOP**

![IT question](images/it-question.png)

**Question not in the documents (no hallucination)**

![Not found](images/not-found.png)

## Features

- Upload PDF, TXT, and MD files and index them from the browser
- Semantic search over document chunks using embeddings
- Answers grounded only in retrieved context
- Source citations with file name, page number, and similarity score
- Says "I could not find this in the provided documents" when nothing relevant is found
- Chat memory for follow-up questions
- Filter by document ("Search in" dropdown)
- Retrieval evaluation script (hit rate)
- Works with any OpenAI-compatible API (Groq, Gemini, Ollama)

## How it works

```
Documents (PDF/TXT/MD)
   -> Load text page by page
   -> Split into ~800-character chunks (150 overlap)
   -> Embed each chunk (all-MiniLM-L6-v2)
   -> Store in ChromaDB (persistent, cosine similarity)

User question
   -> Embed the question
   -> Retrieve top 4 similar chunks (minimum similarity 0.25)
   -> Build a prompt: question + retrieved context
   -> LLM answers only from that context and cites sources
   -> Show answer + sources in the Streamlit UI
```

## Tech stack

| Part | Tool |
|---|---|
| Language | Python |
| UI | Streamlit |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector database | ChromaDB |
| PDF parsing | pypdf |
| LLM | Any OpenAI-compatible API (Groq used for testing) |

## Project structure

```
enterprise-rag-assistant/
├── app.py              # Streamlit chat UI
├── rag.py              # Load, chunk, embed, retrieve, generate
├── evaluate.py         # Retrieval hit-rate evaluation
├── test_questions.json # Test questions for evaluation
├── requirements.txt
├── .env.example        # Template for API settings
├── images/             # README screenshots
└── data/               # Uploaded documents (not committed)
```

## Setup

1. Clone the repo and open the folder

   ```
   git clone https://github.com/Vineet4265/enterprise-rag-assistant.git
   cd enterprise-rag-assistant
   ```

2. Create and activate a virtual environment

   ```
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # Mac/Linux
   ```

3. Install the packages

   ```
   pip install -r requirements.txt
   ```

4. Create a `.env` file (see `.env.example`) and add your API key

   ```
   LLM_API_KEY=your_key_here
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_MODEL=openai/gpt-oss-20b
   ```

   Model names change over time. Check your provider's current model list if you get a "model not found" error.

5. Run the app

   ```
   streamlit run app.py
   ```

6. Upload documents in the sidebar, click **Index uploaded files**, and start asking questions.

## Evaluation

`evaluate.py` measures retrieval hit rate: for each test question, does the correct document appear in the top 4 results?

```
python evaluate.py
```

Results on my sample set of 15 questions: **15/15 (100%)** retrieval hit rate @ 4

Note: this is a small test with 2 sample documents. It measures only whether the correct document is retrieved in the top 4 chunks, not the quality of the generated answers.

## Limitations

- Scanned (image-only) PDFs are not supported because there is no OCR
- Chunking is character-based, so tables and complex layouts may split awkwardly
- No user login or role-based access yet
- The sample PDFs are fictional documents made for testing

## Future improvements

- Reranking with a cross-encoder for better retrieval
- OCR for scanned documents
- Role-based access to documents
- Delete-document button in the UI
- Docker setup and deployment to Streamlit Cloud or Hugging Face Spaces
- Automated answer-quality evaluation (for example with RAGAS)

## Author

Vineet Kumar - [LinkedIn](https://www.linkedin.com/in/vineet-kumar-b08a90239/) - [GitHub](https://github.com/Vineet4265)
