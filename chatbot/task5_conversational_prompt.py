
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. Create conversational RAG prompt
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

    # 2. Add conversation history
    MessagesPlaceholder(variable_name="chat_history"),

    # 3. Add current user question
    ("human", "{question}")
])

# 4. Test the prompt
formatted_prompt = prompt.invoke({
    "context": "RAG combines information retrieval with language generation.",
    "chat_history": [],
    "question": "What is RAG?"
})

# 5. Display prompt
print(formatted_prompt)
