
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load document
loader = TextLoader("data/genai_guide.txt", encoding="utf-8")
raw_docs = loader.load()

# 2. Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 3. Split document into chunks
chunks = splitter.split_documents(raw_docs)

# 4. Print results
print("Original documents:", len(raw_docs))
print("Total chunks created:", len(chunks))

# 5. Display sample chunks
for i, chunk in enumerate(chunks[:3]):
    print(f"\n========== CHUNK {i + 1} ==========")
    print(chunk.page_content)
    print("Metadata:", chunk.metadata)
