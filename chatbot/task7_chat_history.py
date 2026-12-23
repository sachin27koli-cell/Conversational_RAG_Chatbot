
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

# 1. Load environment variables
load_dotenv()

# 2. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# 3. Create conversational prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful AI assistant.

        Answer using the provided context only.
        Use conversation history to understand follow-up questions.

        Context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# 4. Create chat history
chat_history = []

# 5. Create chatbot function
def chat(question, context):
    """Answer a question using the provided context and conversation history."""

    formatted_prompt = prompt.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question
    })

    response = llm.invoke(formatted_prompt)

    # Save user question
    chat_history.append(HumanMessage(content=question))

    # Save AI response
    chat_history.append(AIMessage(content=response.content))

    return response.content


# 6. Test conversation
if __name__ == "__main__":

    rag_context = """
    RAG combines information retrieval with language generation.
    Embeddings convert text into numerical vectors.
    FAISS is a vector database used for similarity search.
    """

    question1 = "What is RAG?"
    answer1 = chat(question1, rag_context)

    print("\nQuestion 1:", question1)
    print("Answer 1:", answer1)

    question2 = "What are its benefits?"
    answer2 = chat(question2, rag_context)

    print("\nQuestion 2:", question2)
    print("Answer 2:", answer2)

    print("\nTotal messages stored:", len(chat_history))
