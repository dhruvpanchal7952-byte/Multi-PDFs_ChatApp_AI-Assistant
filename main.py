import os
from dotenv import load_dotenv 
load_dotenv()
from langchain_core.documents import Document
from pathlib import Path
from pypdfium2 import PdfDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import ChatMistralAI
from mistralai.client import Mistral
import sentence_transformers
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore


def load_pdfs(pdf_folder: str):

    documents = []
    pdf_files = Path(pdf_folder).glob("*.pdf")

    for pdf_file in pdf_files:
        pdf = PdfDocument(str(pdf_file))

        for page_number in range(len(pdf)):
            page = pdf[page_number]
            text_page = page.get_textpage()
            text = text_page.get_text_range()

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file.name,
                        "page": page_number + 1
                    }))

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )
    return splitter.split_documents(documents)


embeddings = HuggingFaceEmbeddings(model_name = "Surpem/Supertron-embedding-190M")


def create_vector_store(chunks):
    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(chunks)
    
    return vector_store


llm = ChatMistralAI(model="mistral-small-2506",
                    temperature=0)


def retrieve_context(vectorstore, query):
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )
    docs = retriever.invoke(query)

    return docs


def build_prompt(question, context):

    context_text = "\n\n".join(
        doc.page_content
        for doc in context
    )

    prompt = f"""You are a helpful PDF assistant.

Answer the question using ONLY the provided context. If the answer is not in the context, say "I couldn't find this information in the provided documents."

Context:{context_text}

Question:{question}

Answer:
"""
    return prompt

def ask_question(question, vectorstore):

    docs = retrieve_context(
        vectorstore,
        question
    )

    prompt = build_prompt(
        question,
        docs
    )

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    print("\nSources:")

    sources = set()

    for doc in docs:

        source = (
            f"{doc.metadata['source']} "
            f"(Page {doc.metadata['page']})"
        )

        sources.add(source)

    for source in sources:
        print("-", source)
        
def main():
    
    fpath = input("Enter your Folder path")
    print("Loading PDFs...")
    
    docs = load_pdfs(fpath)

    print(f"Loaded {len(docs)} pages")

    chunks = split_documents(docs)

    print(f"Created {len(chunks)} chunks")

    vectorstore = create_vector_store(chunks)

    print("\nMulti PDF Chat Agent Ready")
    print("Type 'pdffolder' to change pdf folder")
    print("Type 'exit' to quit")
    
    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break
        if question.lower() == 'pdffolder':
            main()
        ask_question(
            question,
            vectorstore
        )


if __name__ == "__main__":
    main()
