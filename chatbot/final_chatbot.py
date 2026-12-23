
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from groq import APIError

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. Load environment variables
load_dotenv()

# 2. Load documents
print("Loading documents...")

loader = TextLoader("data/genai_guide.txt", encoding="utf-8")
raw_docs = loader.load()

# 3. Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(raw_docs)

print("Total chunks:", len(chunks))

# 4. Create embeddings
print("Creating embeddings...")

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

# 8. Create question rewriting prompt
rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Rewrite the latest question as a standalone question
        using the conversation history.

        If it is already clear, keep the original question.
        Do not answer the question.
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# 9. Create answer prompt
answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful document-based AI assistant.

        Answer using ONLY the provided context.

        Rules:
        1. Do not make up information.
        2. If the answer is unavailable, say:
           I don't know based on the provided documents.
        3. Give clear and simple answers.

        Retrieved Context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# 10. Store conversation history
chat_history = []

MAX_MESSAGES = 6

# 11. Create chatbot function
def ask_question(question):

    # Rewrite follow-up question
    rewrite_messages = rewrite_prompt.invoke({
        "chat_history": chat_history,
        "question": question
    })

    standalone_question = llm.invoke(rewrite_messages).content

    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(standalone_question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Generate answer
    formatted_prompt = answer_prompt.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question
    })

    response = llm.invoke(formatted_prompt)

    # Store conversation
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response.content))

    # Trim old messages
    if len(chat_history) > MAX_MESSAGES:
        chat_history[:] = chat_history[-MAX_MESSAGES:]

    return response.content


# 12. Start chatbot
if __name__ == "__main__":

    print("\n====================================")
    print("   CONVERSATIONAL RAG CHATBOT")
    print("====================================")
    print("Ask questions about your documents.")
    print("Type 'exit' to stop the chatbot.\n")

    while True:

        user_question = input("You: ").strip()

        if user_question.lower() in ["exit", "quit"]:
            print("\nChatbot: Goodbye!")
            break

        if not user_question:
            continue

        try:
            answer = ask_question(user_question)
            print("\nChatbot:", answer, "\n")

        except (APIError, OSError, RuntimeError, ValueError) as e:
            print("\nError:", e, "\n")
