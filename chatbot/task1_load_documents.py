
from langchain_community.document_loaders import TextLoader

# 1. Load the text document
loader = TextLoader("data/genai_guide.txt", encoding="utf-8")

raw_docs = loader.load()

# 2. Print number of documents
print("Total documents loaded:", len(raw_docs))

# 3. Print sample content
print("\nSample document content:\n")
print(raw_docs[0].page_content[:1000])

# 4. Print metadata
print("\nDocument metadata:")
print(raw_docs[0].metadata)
