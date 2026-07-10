from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_qdrant import QdrantVectorStore
from langchain_community.embeddings import SentenceTransformerEmbeddings

print("Initializing Embeddings...")
embeddings = SentenceTransformerEmbeddings(model_name="NeuML/pubmedbert-base-embeddings")

print("Loading PDFs from data folder...")
loader = PyPDFDirectoryLoader("data/")
documents = loader.load()

print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200
)
texts = text_splitter.split_documents(documents)

print(f"Created {len(texts)} chunks. Ingesting into Qdrant Vector Store...")
qdrant = QdrantVectorStore.from_documents(
    texts,
    embeddings,
    path="local_qdrant",
    collection_name="med_rag"
)

print("Ingestion Complete!")
