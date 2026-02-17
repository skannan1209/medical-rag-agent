import os
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# 1. Setup Local Librarian (Embeddings)
# Make sure you ran 'ollama pull mxbai-embed-large' in terminal
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# 2. Initialize Vector Store (The 'medical_db' folder)
vectorstore = Chroma(
    collection_name="medical_docs",
    embedding_function=embeddings,
    persist_directory="./medical_db"
)

# 3. Sample medical data
medical_data = [
    "Aspirin (acetylsalicylic acid) is commonly used to reduce pain and fever. Common side effects include upset stomach, heartburn, and easy bruising.",
    "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID). Side effects include nausea, bloating, and dizziness.",
    "Patients taking blood thinners should consult a doctor before using Aspirin as it can increase the risk of bleeding."
]

docs = [Document(page_content=text) for text in medical_data]

# 4. Save to disk
vectorstore.add_documents(docs)
print("✅ Sample medical data loaded into ./medical_db")