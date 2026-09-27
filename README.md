# PDF Question-Answering Bot (RAG)

A command-line Q&A bot that answers questions about a PDF using **Retrieval-Augmented Generation (RAG)**. It pulls the most relevant passages from the document and has an open-source LLM answer **only from that context**. If the answer isn't in the document, it replies "I don't know" instead of making something up.

## How it works

```
PDF ──► PyPDFLoader ──► RecursiveCharacterTextSplitter (500 chars, 100 overlap)
                                   │
                                   ▼
               HuggingFace embeddings (all-MiniLM-L6-v2)
                                   │
                                   ▼
                         Chroma vector store
                                   │
      question ──► similarity search (top-3 chunks) ──► prompt + context
                                                             │
                                                             ▼
                              Qwen2.5-1.5B-Instruct (HF Inference API)
                                                             │
                                                             ▼
                                                      grounded answer
```

## Tech stack

| Layer | Tool |
|---|---|
| Document loading | LangChain `PyPDFLoader` |
| Chunking | `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB |
| LLM | `Qwen/Qwen2.5-1.5B-Instruct` via Hugging Face `InferenceClient` |

## Setup

```bash
git clone https://github.com/priyadhurai/PDF-Question-Answering-Bot-RAG.git
cd PDF-Question-Answering-Bot-RAG
pip install -r requirements.txt
```

Create a `.env` file:

```
HF_API_KEY=your_hugging_face_token
```

Put your PDF in `docs/` and set its path in `app.py` (the default is `docs/php_tutorial.pdf`).

## Run

```bash
python app.py
```

```
Ask something: What is a PHP session?

--- Answer ---
<answer grounded in the PDF>
```

## Design choices

- **Grounded answers only.** The system prompt tells the model to use only the retrieved context, which cuts down on made-up answers.
- **Low temperature (0.2)** for factual, consistent answers.
- **Chunk overlap** keeps sentences that fall across chunk boundaries retrievable.

## Roadmap

- [ ] Streamlit / Gradio UI with file upload
- [ ] Source citations (page numbers) in each answer
- [ ] Hybrid search (BM25 + vectors) and re-ranking
- [ ] Evaluation with RAGAS (faithfulness, answer relevancy)
