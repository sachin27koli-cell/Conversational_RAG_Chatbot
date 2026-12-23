
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load document
loader = TextLoader("data/genai_guide.txt", encoding="utf-8")
raw_docs = loader.load()

# 2. Split document
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(raw_docs)

# 3. Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Convert first chunk into a vector
vector = embeddings.embed_query(chunks[0].page_content)

# 5. Display results
print("Total chunks:", len(chunks))
print("Embedding vector length:", len(vector))
print("\nFirst 10 vector values:")
print(vector[:10])
