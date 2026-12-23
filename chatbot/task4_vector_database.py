
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# 1. Load document
loader = TextLoader("data/genai_guide.txt", encoding="utf-8")
raw_docs = loader.load()

# 2. Split document
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(raw_docs)

# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Create FAISS vector database
vectorstore = FAISS.from_documents(chunks, embeddings)

# 5. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 6. Search relevant documents
query = "What is Retrieval-Augmented Generation?"
results = retriever.invoke(query)

# 7. Display results
print("Total chunks stored:", len(chunks))
print("\nRelevant retrieved chunks:\n")

for i, doc in enumerate(results):
    print(f"\n--- Result {i + 1} ---")
    print(doc.page_content)
