from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

import chromadb
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv('keys.env')

#langsmith.py
#chatbot_rag.py

# 1. Initialize the embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Ensure variables are loaded
os.environ["LANGSMITH_TRACING"] = os.getenv('LANGSMITH_TRACING', 'true')

# Initialize Ollama model
llm = ChatOllama(model="llama3.2:1b", temperature=0.7)

# 1. Load the PDF file

loader = PyPDFLoader("margin-tnc-trading.pdf")  # Replace with your file path
pdf_document = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Maximum number of characters per chunk
    chunk_overlap=200,  # Overlap between consecutive chunks to preserve context
    separators=["\n\n", "\n", " ", ""],
)

# Split the loaded PDF documents into chunks
chunks = text_splitter.split_documents(pdf_document)

chroma_client = chromadb.Client()

# 1. Create and automatically save to disk
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  # Directory path where SQLite files are saved
)


# switch \`create_collection\` to \`get_or_create_collection\` to avoid creating a new collection every time
collection = chroma_client.get_or_create_collection(name="my_collection")

# switch \`add\` to \`upsert\` to avoid adding the same documents every time
collection.upsert(
    documents=[chunk.page_content for chunk in chunks],
    ids=[f"id{i}" for i, chunk in enumerate(chunks, start=1)]
)




def chat(user_input):

    results = collection.query(
        query_texts=[user_input],  # Chroma will embed this for you
        n_results=3,  # how many results to return
        # where=metadata_filter
    )

    data = str(results['documents'][0])

    user_prompt = f"Context:\n{data}\n\nQuestion: {user_input}"


    try:
        res1 = llm.invoke(user_prompt)
    except Exception as e:
        print(e)
    return res1.content


