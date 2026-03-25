import os
import anthropic
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from dotenv import load_dotenv

load_dotenv()
# 1. Properly initialize the Slack App with your token
app = App(token=os.environ.get("SLACK_BOT_TOKEN"))
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

@app.event("app_mention")
def handle_mention(event, say):
    user_msg = event["text"]
    
    # 2. Call the Claude API
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system="You are a helpful AI assistant for a SaaS team. Be concise and practical.",
        messages=[{"role": "user", "content": user_msg}]
    )
    
    reply = response.content[0].text
    say(clean_for_slack(reply))
    # say(reply)

def clean_for_slack(text):
    import re
    text = re.sub(r'\*\*(.*?)\*\*', r'*\1*', text)  # bold
    text = re.sub(r'#{1,6}\s', '', text)  # remove headings
    return text.strip()

# 3. Start the app (using Socket Mode as an example)
if __name__ == "__main__":
    handler = SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"])
    handler.start()

