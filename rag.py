from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from secret_key import GROQ_API_KEY
from config import MODEL_NAME
from vectorstore import search_documents


llm = ChatGroq(
    model=MODEL_NAME,
    api_key=GROQ_API_KEY,
    temperature=0
)


prompt = ChatPromptTemplate.from_template("""
You are an AI Document Assistant.

Answer the question using only the provided document context.

If the answer is not available in the context, say:
"I could not find this information in your uploaded documents."

Document Context:
{context}

User Question:
{question}

Answer:
""")


chain = prompt | llm | StrOutputParser()


def format_context(documents):

    context = ""

    for document in documents:

        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        context += f"""
Source: {source}
Page: {page}

Content:
{document.page_content}

"""

    return context


def ask_question(question):

    documents = search_documents(question)

    if not documents:
        return "No relevant information found."

    context = format_context(documents)

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response