from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings
from qdrant_client import QdrantClient

embeddings = SentenceTransformerEmbeddings(model_name="NeuML/pubmedbert-base-embeddings")
client = QdrantClient(path="local_qdrant")
qdrant = QdrantVectorStore(
    client=client,
    collection_name="med_rag",
    embedding=embeddings,
)
docs = qdrant.similarity_search("cancer", k=1)
print(docs[0].page_content)
