
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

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

        Answer questions using ONLY the provided context.
        Use conversation history to understand follow-up questions.

        If the answer is not available in the context,
        say: I don't know based on the provided documents.

        Context:
        {context}
        """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# 4. Create conversation history
chat_history = []

# 5. Create chatbot function
def ask_question(question, context):

    formatted_prompt = prompt.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question
    })

    response = llm.invoke(formatted_prompt)

    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response.content))

    return response.content


# 6. Test follow-up questions
if __name__ == "__main__":

    rag_context = """
    RAG combines information retrieval with language generation.

    Benefits of RAG include improved answer relevance,
    access to external knowledge, and reduced hallucinations.

    Embeddings convert text into numerical vectors.
    FAISS is a library for efficient vector similarity search.
    """

    question1 = "What is RAG?"
    answer1 = ask_question(question1, rag_context)

    print("\nQuestion 1:", question1)
    print("Answer 1:", answer1)

    question2 = "What are its benefits?"
    answer2 = ask_question(question2, rag_context)

    print("\nQuestion 2:", question2)
    print("Answer 2:", answer2)

    question3 = "What are embeddings?"
    answer3 = ask_question(question3, rag_context)

    print("\nQuestion 3:", question3)
    print("Answer 3:", answer3)

    print("\nTotal messages stored:", len(chat_history))
