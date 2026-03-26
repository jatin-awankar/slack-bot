import os
import re
import time
import json
import urllib.parse
from collections import defaultdict
from dotenv import load_dotenv

import psycopg2
from google import genai
from google.genai import types
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

load_dotenv()

# ── Database connection ────────────────────────────────────────────────────
DB_PASSWORD = os.getenv("DB_PASSWORD")
PROJECT_ID  = "jgpgarwfukealvhwwesx"
REGION      = "ap-northeast-1"

encoded_pw = urllib.parse.quote_plus(DB_PASSWORD) if DB_PASSWORD else ""
user   = f"postgres.{PROJECT_ID}"
host   = f"aws-1-{REGION}.pooler.supabase.com"
db_url = f"postgresql://{user}:{encoded_pw}@{host}:6543/postgres"

# ── Gemini client (used for both embeddings and chat) ─────────────────────
gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

SYSTEM_INSTRUCTION = (
    "You are a helpful AI assistant for a SaaS team. "
    "Answer questions using ONLY the context provided in each message. "
    "If the answer is not in the context, reply with exactly one word: UNSURE"
)

# ── Rate limiter ───────────────────────────────────────────────────────────
user_last_call     = defaultdict(float)
RATE_LIMIT_SECONDS = 10

def is_rate_limited(user_id):
    now = time.time()
    if now - user_last_call[user_id] < RATE_LIMIT_SECONDS:
        return True
    user_last_call[user_id] = now
    return False

# ── Step 1: Embed the user's question ─────────────────────────────────────
def embed_query(text: str) -> list[float]:
    response = gemini.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",   # QUERY at retrieval time
            output_dimensionality=768,
        )
    )
    return response.embeddings[0].values

# ── Step 2: Query public.documents directly — no vecs library ─────────────
def get_context(query: str, top_k: int = 3):
    query_vector = embed_query(query)
    vector_str   = "[" + ",".join(str(x) for x in query_vector) + "]"

    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, metadata
                FROM   public.documents
                ORDER  BY embedding <=> %s::vector
                LIMIT  %s
                """,
                (vector_str, top_k)
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    chunks  = []
    sources = set()
    for content, metadata in rows:
        chunks.append(content)
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        fname = metadata.get("file_name", "Unknown doc")
        sources.add(fname)

    context    = "\n\n".join(chunks)
    source_str = ", ".join(sources)
    return context, source_str

# ── Slack formatting helper ────────────────────────────────────────────────
def clean_for_slack(text: str) -> str:
    text = re.sub(r'\*\*(.*?)\*\*', r'*\1*', text)
    text = re.sub(r'#{1,6}\s', '', text)
    return text.strip()

# ── Slack app setup ────────────────────────────────────────────────────────
app = App(token=os.environ["SLACK_BOT_TOKEN"])

# ── Main event handler ─────────────────────────────────────────────────────
@app.event("app_mention")
def handle_mention(event, say, client):

    user_msg = event["text"]

    if is_rate_limited(event["user"]):
        say("Please wait a moment before asking again.")
        return

    if len(user_msg.strip()) < 5:
        say("Please ask me a question!")
        return

    # Thread memory — last 4 messages for context
    thread_ts    = event.get("thread_ts", event["ts"])
    history      = client.conversations_replies(
        channel=event["channel"],
        ts=thread_ts
    )
    thread_lines = []
    for msg in history["messages"][-4:]:
        speaker = "Assistant" if msg.get("bot_id") else "User"
        thread_lines.append(f"{speaker}: {msg['text']}")
    thread_context = "\n".join(thread_lines)

    # Retrieve relevant chunks from public.documents
    try:
        context, sources = get_context(user_msg)
    except Exception as e:
        say(f"Sorry, I had trouble searching the docs. Error: {e}")
        return

    # Build prompt
    prompt = (
        f"Document context:\n{context}\n\n"
        f"Recent conversation:\n{thread_context}\n\n"
        f"Question: {user_msg}"
    )

    # Generate answer
# Generate answer — with retry and fallback model on 429
    reply = None
    models_to_try = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2-flash", "gemini-2-flash-lite", "gemini-2.5-flash-tts", "gemini-2.5-pro-tts", "gemini-3-1b", "gemini-3-4b", "gemini-3-12b", "gemini-3-27b"]

    for model_name in models_to_try:
        for attempt in range(1, 4):   # up to 3 attempts per model
            try:
                response = gemini.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        max_output_tokens=500,
                        temperature=0.2,
                    )
                )
                reply = response.text
                break   # success — exit retry loop

            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err:
                    # Read the wait time Google suggests from the error message
                    import re as _re
                    match = _re.search(r'retryDelay.*?(\d+)s', err)
                    wait  = int(match.group(1)) if match else 20 * attempt
                    print(f"  [{model_name}] Rate limited, waiting {wait}s (attempt {attempt}/3)...")
                    time.sleep(wait)
                else:
                    raise   # not a rate limit — crash immediately

        if reply:
            break   # got an answer — no need to try next model

    if not reply:
        say("I'm currently rate limited by Google's free tier. Please try again in a few minutes.")
        return

    reply = response.text

    # Check UNSURE before appending source
    if "UNSURE" in reply:
        say(
            "I'm not confident I have the answer for that. "
            "You may want to check the docs directly or ask your team lead."
        )
        return

    reply += f"\n\n_Source: {sources}_"
    say(clean_for_slack(reply))


# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()