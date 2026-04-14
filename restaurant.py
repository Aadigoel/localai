from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions abouta pizza restaurant 

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}

"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

# Loop to keep asking questions until user types "exit"
while True:
    user_question = input("Ask a question about the restaurant (or type 'exit' to quit): ")
    
    if user_question.lower() == "exit":
        print("Goodbye!")
        break
    
    # Retrieve relevant reviews from vector database
    relevant_docs = retriever.invoke(user_question)
    formatted_reviews = "\n".join(
        [f"Rating: {doc.metadata['rating']}/5 - {doc.page_content}" for doc in relevant_docs]
    )
    
    result = chain.invoke({"reviews": formatted_reviews, "question": user_question})
    print(result)
    print()