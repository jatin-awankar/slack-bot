import os
import urllib.parse
from dotenv import load_dotenv
import anthropic
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.supabase import SupabaseVectorStore

load_dotenv()

DB_PASSWORD = os.getenv("DB_PASSWORD")
PROJECT_ID = "jgpgarwfukealvhwwesx"
REGION = "ap-northeast-1"

encoded_pw = urllib.parse.quote_plus(DB_PASSWORD) if DB_PASSWORD else ""
user = f"postgres.{PROJECT_ID}"
host = f"aws-1-{REGION}.pooler.supabase.com"
db_url = f"postgresql://{user}:{encoded_pw}@{host}:6543/postgres"

# ── Step 1: Connect to your Supabase vector store ──────────────────────────
# This is the same database where ingest.py stored your PDF chunks
vector_store = SupabaseVectorStore(
    postgres_connection_string=db_url,
    collection_name="documents"
)

# ── Step 2: Build a retriever on top of that store ─────────────────────────
# similarity_top_k=3 means "fetch the 3 most relevant chunks for any question"
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_vector_store(vector_store)
retriever = index.as_retriever(similarity_top_k=3)

# ── Step 3: Define a function that fetches relevant context ────────────────
# When called with a question, it returns the matching text from your PDF
def get_context(query):
    nodes = retriever.retrieve(query)
    return "\n\n".join([n.text for n in nodes])

# ── Step 4: Set up Slack and Anthropic ────────────────────────────────────
app = App(token=os.environ["SLACK_BOT_TOKEN"])
client = anthropic.Anthropic()

def clean_for_slack(text):
    import re
    text = re.sub(r'\*\*(.*?)\*\*', r'*\1*', text)
    text = re.sub(r'#{1,6}\s', '', text)
    return text.strip()

# ── Step 5: The main handler ───────────────────────────────────────────────
@app.event("app_mention")
def handle_mention(event, say):
    user_msg = event["text"]

    # First: find relevant chunks from your PDF
    context = get_context(user_msg)

    # Second: pass those chunks to Claude as the system prompt
    # Claude now reads your doc before answering — not guessing
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system=f"You are a helpful assistant. Answer ONLY using the context below. "
               f"If the answer is not in the context, reply with exactly: UNSURE\n\n"
               f"Context:\n{context}",
        messages=[{"role": "user", "content": user_msg}]
    )

    reply = response.content[0].text

    # Handle fallback
    if "UNSURE" in reply:
        say("I'm not confident I have the answer for that. "
            "You may want to check the docs directly or ask your team lead.")
        return

    say(clean_for_slack(reply))

# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()