# ============================================================
#  My First AI Chatbot  (Gemini version — free tier)
#  Run it with:  python chatbot.py
#  Type "quit" to exit.
# ============================================================

# --- 1. Bring in the tools (libraries) we need ---------------
from google import genai             # talks to Google's Gemini API
from google.genai import types       # helper for settings
from dotenv import load_dotenv       # reads your secret key from the .env file

# --- 2. Load the API key from the .env file ------------------
load_dotenv()

# --- 3. Create a "client" — our connection to Gemini ---------
# It automatically finds GEMINI_API_KEY that we just loaded.
client = genai.Client(
    http_options=types.HttpOptions(timeout=30000)  # give up after 30 seconds
)

# --- 4. Settings you can play with ---------------------------
MODEL = "gemini-3.5-flash-lite"   # a fast model that's on the free tier
SYSTEM_PROMPT = "You are a friendly helper. Keep answers short and simple."

# --- 5. The conversation memory -------------------------------
# A list that stores every message, so the bot remembers the chat.
history = []

print("Chatbot ready! Type 'quit' to stop.\n")

# --- 6. The chat loop: repeats forever until you quit ---------
while True:
    # 6a. Ask the user for input
    user_text = input("You: ")

    # 6b. Stop if the user types quit
    if user_text.lower() in ("quit", "exit"):
        print("Bot: Bye!")
        break

    # 6c. Add the user's message to memory
    history.append({"role": "user", "parts": [{"text": user_text}]})

    # 6d. Send the WHOLE conversation to Gemini and wait for a reply
    print("Bot is thinking...")
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=history,                      # the full chat history
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,  # the bot's personality
            ),
        )
    except Exception as error:
        print("Something went wrong:", error)
        history.pop()  # remove the message that failed, so you can retry
        continue

    # 6e. Pull the text out of the response and print it
    bot_text = response.text
    print("Bot:", bot_text, "\n")

    # 6f. Add the bot's reply to memory too
    # (Gemini calls the bot's role "model" instead of "assistant")
    history.append({"role": "model", "parts": [{"text": bot_text}]})