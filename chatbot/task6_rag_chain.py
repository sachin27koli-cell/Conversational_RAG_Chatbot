
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. Load environment variables
load_dotenv()

# 2. Load documents
loader = TextLoader("data/genai_guide.txt", encoding="utf-8")
raw_docs = loader.load()

# 3. Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(raw_docs)

# 4. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Create FAISS vector database
vectorstore = FAISS.from_documents(chunks, embeddings)

# 6. Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# 7. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# 8. Create conversational prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful document-based AI assistant.

        Answer the user's question using ONLY the provided context.

        Rules:
        1. Do not make up information.
        2. If the answer is not available in the context,
           say: "I don't know based on the provided documents."
        3. Use conversation history to understand follow-up questions.
        4. Give clear and simple answers.

        Retrieved Context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# 9. Create RAG function
def ask_question(question, history):
    """Answer a question using the retrieved document context and chat history."""
    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    formatted_prompt = prompt.invoke({
        "context": context,
        "chat_history": history,
        "question": question
    })

    response = llm.invoke(formatted_prompt)

    return response.content


# 10. Test the RAG chain
if __name__ == "__main__":
    chat_history = []

    test_question = "What is Retrieval-Augmented Generation?"

    answer = ask_question(test_question, chat_history)

    print("\nQuestion:", test_question)
    print("\nAnswer:", answer)
