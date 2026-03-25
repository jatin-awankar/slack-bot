import os
import urllib.parse
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.supabase import SupabaseVectorStore
# Import the OpenAI embedding component
from llama_index.embeddings.openai import OpenAIEmbedding 

# 1. Load environment variables
load_dotenv()

# 2. Configuration - MUST include OPENAI_API_KEY in your .env now
DB_PASSWORD = os.getenv("DB_PASSWORD")
PROJECT_ID = "jgpgarwfukealvhwwesx"
REGION = "ap-northeast-1"

# 3. Explicitly set OpenAI for 1536-dimension embeddings
# This will automatically look for os.environ["OPENAI_API_KEY"]
Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002") 

# 4. Construct Connection String
encoded_pw = urllib.parse.quote_plus(DB_PASSWORD) if DB_PASSWORD else ""
user = f"postgres.{PROJECT_ID}"
host = f"aws-1-{REGION}.pooler.supabase.com"
db_url = f"postgresql://{user}:{encoded_pw}@{host}:6543/postgres"

try:
    print("Connecting to Supabase for OpenAI-dimensioned vectors (1536)...")
    
    vector_store = SupabaseVectorStore(
        postgres_connection_string=db_url,
        collection_name="documents"
    )
    
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    docs = SimpleDirectoryReader("./docs").load_data()
    
    print("Indexing with OpenAI...")
    index = VectorStoreIndex.from_documents(
        docs, 
        storage_context=storage_context,
        show_progress=True
    )
    
    print("✅ Ingestion complete using OpenAI vectors!")

except Exception as e:
    print(f"❌ Ingestion failed: {e}")
