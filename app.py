import os
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings  # correct package

from huggingface_hub import InferenceClient

# -------------------------------------------------
# Load API Key
# -------------------------------------------------
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

if not HF_API_KEY:
    raise ValueError("HF_API_KEY missing in .env")

# -------------------------------------------------
# HF Client (NO model here)
# -------------------------------------------------
client = InferenceClient(token=HF_API_KEY)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # free-tier working model

# -------------------------------------------------
# Load PDF
# -------------------------------------------------
loader = PyPDFLoader("docs/php_tutorial.pdf")
docs = loader.load()

# -------------------------------------------------
# Chunk PDF
# -------------------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(docs)

# -------------------------------------------------
# Embeddings + Chroma
# -------------------------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(chunks, embeddings)


def search_docs(query):
    return vectorstore.similarity_search(query, k=3)

# -------------------------------------------------
# RAG Chat
# -------------------------------------------------


def rag_chat(query):
    results = search_docs(query)
    context = "\n\n".join([r.page_content for r in results])

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. "
                "Use ONLY the given context. "
                "If the answer isn't in the context, say: 'I don't know.'"
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}"
        }
    ]

    response = client.chat_completion(
        model=MODEL,
        messages=messages,
        max_tokens=200,
        temperature=0.2
    )

    return response.choices[0].message["content"]


# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    while True:
        question = input("Ask something: ")
        print("\n--- Answer ---")
        print(rag_chat(question))
