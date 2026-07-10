from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from qdrant_client import QdrantClient

# 1. Initialize the same embedding model we used during ingestion
embeddings = SentenceTransformerEmbeddings(model_name="NeuML/pubmedbert-base-embeddings")

# 2. Connect to the local Qdrant database we created earlier
client = QdrantClient(path="local_qdrant")

# 3. Load the vector store from the existing collection
qdrant = QdrantVectorStore(
    client=client,
    collection_name="med_rag",
    embedding=embeddings,
)

# 4. Create the retriever mechanism
retriever = qdrant.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 2} # Retrieve the top 2 most relevant chunks
)

# 5. Quick test to see if it works!
if __name__ == "__main__": 
    query = "How to prevent cancer?"
    print(f"Searching for: '{query}'\n")
    
    docs = retriever.invoke(query)
    
    for i, doc in enumerate(docs):
        print(f"--- Top Result {i+1} ---")
        print(doc.page_content)
        print("\n")
