
from langchain_core.messages import HumanMessage, AIMessage

# 1. Create sample conversation history
chat_history = [
    HumanMessage(content="What is Generative AI?"),
    AIMessage(content="Generative AI creates new content."),
    HumanMessage(content="What are embeddings?"),
    AIMessage(content="Embeddings convert text into numerical vectors."),
    HumanMessage(content="What is RAG?"),
    AIMessage(content="RAG combines retrieval with generation."),
    HumanMessage(content="What is FAISS?"),
    AIMessage(content="FAISS is a vector database library."),
    HumanMessage(content="What is LangChain?"),
    AIMessage(content="LangChain helps build LLM applications.")
]

# 2. Display original history
print("Total messages before trimming:", len(chat_history))

# 3. Set maximum history size
MAX_MESSAGES = 6

# 4. Keep only the latest 6 messages
trimmed_history = chat_history[-MAX_MESSAGES:]

# 5. Display trimmed history
print("\nTotal messages after trimming:", len(trimmed_history))

print("\nLatest conversation history:")

for message in trimmed_history:
    if isinstance(message, HumanMessage):
        print("User:", message.content)
    elif isinstance(message, AIMessage):
        print("AI:", message.content)
