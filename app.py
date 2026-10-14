# ============================================================
#  My AI Chatbot — Web version (Streamlit + Gemini)
#  Voice input: Gemini  |  Voice replies: gTTS  |  Web search: Google
#  File uploads: images, PDFs, Word docs, text, audio, video
#  Knowledge base (RAG): answers from your own documents — see rag.py
#  Agentic RAG: Gemini searches your documents itself, as a tool — see tools.py
#  Run it with:  streamlit run app.py
#  Stop it with: Ctrl+C in the terminal
# ============================================================

import io                            # lets us keep audio/files in memory
import re                            # for cleaning text before speaking
import json                          # NEW: safely puts text inside the copy button's code
import time                          # NEW: tiny pauses for the typing effect
import os                            # NEW: work with the chats folder
import base64                        # NEW: lets us save files/images inside JSON
import hmac                          # NEW: safe password comparison
from datetime import date, datetime  # today's date, and timestamps for chats
import streamlit as st               # builds the web page
from google import genai             # talks to Gemini
from google.genai import types
from gtts import gTTS                # text -> speech
from docx import Document            # NEW: reads Word (.docx) files
from dotenv import load_dotenv       # reads your key from .env
import rag                           # NEW: our knowledge base code (rag.py)
import tools                         # NEW: your own tools, like the calculator (tools.py)

load_dotenv()

# --- Settings you can play with ------------------------------
MODEL = "gemini-3.5-flash-lite"
SYSTEM_PROMPT = (
    "You are a friendly helper. Keep answers short and simple. "
    "The user may speak to you through a microphone; their voice is "
    "converted to text before you see it. So if they ask whether you "
    "can hear them, say yes. Small transcription mistakes may happen, "
    "so understand what they meant. "
    "The user can also attach files such as images, PDFs and documents; "
    "use them to answer. "
    "When a calculator tool is available, use it for any arithmetic instead "
    "of calculating in your head. "
    "Your replies may also be read aloud, so write in plain sentences: "
    "no bullet points, symbols, or emojis."
)
VOICE_LANGUAGE = "en"     # try "hi" for Hindi
VOICE_ACCENT = "co.in"    # Indian English accent; try "com" for US, "co.uk" for UK

# NEW: which file types the 📎 button accepts
FILE_TYPES = [
    "png", "jpg", "jpeg", "webp",          # images
    "pdf",                                  # PDFs
    "docx",                                 # Word documents
    "txt", "md", "csv", "json", "py",       # plain text files
    "mp3", "wav", "mp4",                    # audio / video
]
TEXT_TYPES = (".txt", ".md", ".csv", ".json", ".py")
MAX_UPLOAD_MB = 18   # Gemini accepts about 20 MB per request when files are sent directly


# --- Connect to Gemini (only once) ---------------------------
@st.cache_resource
def get_client():
    return genai.Client(http_options=types.HttpOptions(timeout=60000))

client = get_client()


# --- NEW: open a user's knowledge base (once per user) -------
# Each user has their OWN collection, so nobody can search
# anyone else's documents. It's opened after login (see below).
@st.cache_resource
def get_knowledge_base(collection_name):
    return rag.get_collection(collection_name)


# --- Voice to text: send the recording to Gemini -------------
def transcribe(audio_bytes):
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
            "Transcribe this audio exactly. Reply with only the spoken words, nothing else.",
        ],
    )
    return (response.text or "").strip()


# --- Text to voice with gTTS ---------------------------------
def speak(text):
    clean = re.sub(r"[*#_`>]", "", text)
    mp3 = io.BytesIO()
    gTTS(clean, lang=VOICE_LANGUAGE, tld=VOICE_ACCENT).write_to_fp(mp3)
    return mp3.getvalue()


# --- NEW: turn an uploaded file into something Gemini can read ---
def file_to_part(uploaded):
    """Return a Gemini 'part' for one uploaded file."""
    name = uploaded.name
    data = uploaded.getvalue()
    lower = name.lower()

    # Word files: Gemini can't open .docx directly, so pull out the text
    if lower.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        text = "\n".join(p.text for p in doc.paragraphs)
        return {"text": f"[Contents of the file {name}]\n{text}"}

    # Plain text files: just read the text
    if lower.endswith(TEXT_TYPES):
        text = data.decode("utf-8", errors="ignore")
        return {"text": f"[Contents of the file {name}]\n{text}"}

    # Images, PDFs, audio and video: Gemini reads these directly
    return {"inline_data": {"mime_type": uploaded.type, "data": data}}


# --- NEW: a small "Copy" button for a reply ------------------
def copy_button(text):
    """Show a button that copies `text` to the clipboard."""
    safe_text = json.dumps(text).replace("</", "<\\/")   # make text safe for JavaScript
    st.iframe(
        f"""
        <button id="btn" style="
            font-size:13px; padding:3px 10px; cursor:pointer;
            border:1px solid #ccc; border-radius:6px; background:white;">
            📋 Copy
        </button>
        <script>
        const text = {safe_text};
        const btn = document.getElementById("btn");
        btn.onclick = async () => {{
            try {{
                await navigator.clipboard.writeText(text);       // modern way
            }} catch (e) {{
                const box = document.createElement("textarea");  // fallback way
                box.value = text;
                document.body.appendChild(box);
                box.select();
                document.execCommand("copy");
                box.remove();
            }}
            btn.innerText = "✅ Copied";
            setTimeout(() => btn.innerText = "📋 Copy", 1500);
        }};
        </script>
        """,
        height=40,
    )


# --- NEW: pass the streamed pieces of text to the page -------
TYPING_DELAY = 0.03   # seconds between words; make it smaller for faster typing

def text_pieces(stream, chunks):
    """Yield the reply word by word as Gemini sends it, and keep every chunk."""
    for chunk in stream:
        chunks.append(chunk)      # kept so we can find web-search sources later
        if chunk.text:
            # Gemini sends big chunks (often a whole sentence), so we split
            # each chunk into words and show them one at a time.
            for word in re.split(r"(\s+)", chunk.text):   # keeps the spaces
                yield word
                time.sleep(TYPING_DELAY)


# ============================================================
#  NEW: SAVING AND LOADING CHATS
#  Every chat is saved as its own file in the user's own folder,
#  e.g. chats/oshi/20261012-183700.json
#  (CHATS_DIR is set after login, further down.)
# ============================================================


def to_saveable(obj):
    """JSON can't store raw bytes (images, PDFs), so turn them into text."""
    if isinstance(obj, bytes):
        return {"__bytes__": base64.b64encode(obj).decode("ascii")}
    if isinstance(obj, list):
        return [to_saveable(item) for item in obj]
    if isinstance(obj, dict):
        return {key: to_saveable(value) for key, value in obj.items()}
    return obj


def from_saved(obj):
    """Undo to_saveable: turn the text back into bytes."""
    if isinstance(obj, dict) and set(obj) == {"__bytes__"}:
        return base64.b64decode(obj["__bytes__"])
    if isinstance(obj, list):
        return [from_saved(item) for item in obj]
    if isinstance(obj, dict):
        return {key: from_saved(value) for key, value in obj.items()}
    return obj


def chat_path(chat_id):
    return os.path.join(CHATS_DIR, f"{chat_id}.json")


def save_chat(chat_id, title, messages):
    data = {
        "id": chat_id,
        "title": title,
        "updated": datetime.now().isoformat(),
        "messages": to_saveable(messages),
    }
    with open(chat_path(chat_id), "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_chat(chat_id):
    with open(chat_path(chat_id), encoding="utf-8") as f:
        data = json.load(f)
    return data["title"], from_saved(data["messages"])


def list_chats():
    """Return [{"id", "title", "updated"}, ...], newest first."""
    chats = []
    for filename in os.listdir(CHATS_DIR):
        if not filename.endswith(".json"):
            continue
        try:
            with open(os.path.join(CHATS_DIR, filename), encoding="utf-8") as f:
                data = json.load(f)
            chats.append({"id": data["id"], "title": data["title"], "updated": data["updated"]})
        except Exception:
            pass   # skip broken files
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def delete_chat(chat_id):
    if os.path.exists(chat_path(chat_id)):
        os.remove(chat_path(chat_id))


def make_title(text):
    """Use the start of the first message as the chat's name."""
    first_line = text.strip().split("\n")[-1]
    return first_line[:40] + ("..." if len(first_line) > 40 else "")


def start_new_chat():
    st.session_state.chat_id = None      # a file is created when the first reply arrives
    st.session_state.chat_title = ""
    st.session_state.history = []
    st.session_state.reply_audio = None


# ============================================================
#  NEW: LOGIN — every person gets their own private space
#
#  In Streamlit Secrets, list one line per person:
#      [users]
#      oshi = "oshi-password"
#      rahul = "rahul-password"
#
#  - Each user only sees THEIR chats and THEIR documents.
#  - Older setup: if only APP_PASSWORD is set, everyone shares one
#    account called "me" (not private between people!).
#  - Nothing set (e.g. on your laptop): no login, user "local".
# ============================================================
def load_accounts():
    """Return ({username: password}, shared_password) from Secrets/.env."""
    accounts, shared_password = {}, None
    try:
        if "users" in st.secrets:
            accounts = {
                str(name).strip().lower(): str(pw)
                for name, pw in st.secrets["users"].items()
            }
        shared_password = st.secrets.get("APP_PASSWORD")
    except Exception:
        pass                                        # no secrets file (on your laptop)
    shared_password = shared_password or os.environ.get("APP_PASSWORD")
    return accounts, shared_password


def require_login():
    """Show the login screen until someone logs in. Returns the username."""
    if st.session_state.get("user"):
        return st.session_state.user                # already logged in

    accounts, shared_password = load_accounts()
    if not accounts and not shared_password:
        st.session_state.user = "local"             # no login set up -> open app
        return "local"

    st.title("🔒 My Chatbot")
    with st.form("login"):
        username = st.text_input("Username") if accounts else ""
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")

    if submitted:
        if accounts:
            name = username.strip().lower()
            expected = accounts.get(name)
            # compare_digest compares safely (doesn't leak hints through timing)
            ok = expected is not None and hmac.compare_digest(
                password.encode(), expected.encode()
            )
        else:
            name = "me"
            ok = hmac.compare_digest(password.encode(), str(shared_password).encode())

        if ok:
            st.session_state.user = name
            st.rerun()
        else:
            st.error("Wrong username or password.")
    st.stop()                                       # don't show the chatbot yet


USER = require_login()

# --- NEW: this user's private folders and knowledge base ------
if USER == "local":
    # On your laptop: keep using the original folders, so your
    # existing chats and documents are still there
    CHATS_DIR, KNOWLEDGE_DIR = "chats", rag.KNOWLEDGE_DIR
    COLLECTION = rag.COLLECTION_NAME
else:
    safe_name = re.sub(r"[^a-z0-9_-]", "_", USER)   # safe to use as a folder name
    CHATS_DIR = os.path.join("chats", safe_name)               # chats/oshi/
    KNOWLEDGE_DIR = os.path.join(rag.KNOWLEDGE_DIR, safe_name)  # knowledge/oshi/
    COLLECTION = f"user-{safe_name}-docs"                      # ChromaDB collection
os.makedirs(CHATS_DIR, exist_ok=True)
os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
kb = get_knowledge_base(COLLECTION)


# --- Page title ----------------------------------------------
st.title("🤖 My Chatbot")


# --- Memory (survives Streamlit's re-runs) -------------------
# Each message is stored as:
#   "role"   -> "user" or "model"
#   "parts"  -> what Gemini receives (text and files)
#   "shown"  -> the text we display in the chat bubble
#   "images" -> pictures to show in the bubble (optional)
if "history" not in st.session_state:
    start_new_chat()
if "kb_uploader" not in st.session_state:
    st.session_state.kb_uploader = 0     # NEW: changing this empties the uploader


# --- Sidebar: chat list + settings ---------------------------
with st.sidebar:
    # NEW: who is logged in, and a way to log out
    if USER != "local":
        who_col, out_col = st.columns([3, 2], vertical_alignment="center")
        who_col.caption(f"👤 Logged in as **{USER}**")
        if out_col.button("Log out", width="stretch"):
            st.session_state.clear()     # forget everything about this session
            st.rerun()

    # NEW: start a fresh conversation
    if st.button("➕ New chat", width="stretch"):
        start_new_chat()
        st.rerun()

    # NEW: one button per saved chat
    st.subheader("Previous chats")
    saved_chats = list_chats()
    if not saved_chats:
        st.caption("No chats yet. Say hi!")
    for chat in saved_chats:
        is_open = chat["id"] == st.session_state.chat_id

        # Each row: [ chat name button ][ ⋮ menu ]
        name_col, menu_col = st.columns([5, 1], vertical_alignment="center")

        if name_col.button(
            f"💬 {chat['title']}",
            key=f"chat_{chat['id']}",
            width="stretch",
            type="primary" if is_open else "secondary",   # highlight the open chat
        ):
            st.session_state.chat_id = chat["id"]
            st.session_state.chat_title, st.session_state.history = load_chat(chat["id"])
            st.session_state.reply_audio = None
            st.rerun()

        # NEW: a small "⋮" menu next to each chat, with its own delete option.
        # The popover acts as the "are you sure?" step.
        with menu_col.popover("⋮", help="Chat options"):
            st.caption(f"Delete “{chat['title']}”?")
            if st.button("🗑️ Delete", key=f"del_{chat['id']}", type="primary"):
                delete_chat(chat["id"])
                if is_open:              # deleted the chat you were in -> start fresh
                    start_new_chat()
                st.rerun()

    # ---------------- NEW: Knowledge base (RAG) ----------------
    st.divider()
    st.subheader("📚 Knowledge base")
    # NEW: choose HOW the bot uses your documents
    #   Classic RAG -> the app always searches before every question
    #   Agentic RAG -> Gemini decides if, what and how often to search
    kb_mode = st.radio(
        "Use my documents",
        ["Agentic RAG (AI decides)", "Classic RAG (always search)", "Off"],
        help=(
            "Agentic: Gemini searches only when needed, writes its own search "
            "words and can search several times (uses more requests). "
            "Classic: every question is searched first, exactly as typed."
        ),
    )
    kb_on = kb_mode.startswith("Classic")       # classic RAG (the original way)
    agentic_on = kb_mode.startswith("Agentic")  # agentic RAG

    # Add documents: they're saved to the "knowledge" folder AND indexed
    new_docs = st.file_uploader(
        "Add documents",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key=f"kb_upload_{st.session_state.kb_uploader}",
    )
    if new_docs and st.button("➕ Add to knowledge base", width="stretch"):
        for doc in new_docs:
            with st.spinner(f"Reading and indexing {doc.name}..."):
                try:
                    with open(os.path.join(KNOWLEDGE_DIR, doc.name), "wb") as f:
                        f.write(doc.getvalue())
                    count = rag.add_document(kb, doc.name, doc.getvalue())
                    st.toast(f"✅ {doc.name}: {count} chunks added")
                except Exception as error:
                    st.error(f"Couldn't add {doc.name}: {error}")
        st.session_state.kb_uploader += 1      # empty the uploader
        st.rerun()

    # Re-index everything in the knowledge folder (e.g. files you copied there)
    if st.button("🔄 Index 'knowledge' folder", width="stretch"):
        with st.spinner("Indexing all files in the knowledge folder..."):
            try:
                done = rag.index_folder(kb, KNOWLEDGE_DIR)
                st.toast(f"✅ Indexed {len(done)} file(s)")
            except Exception as error:
                st.error(f"Indexing failed: {error}")
        st.rerun()

    # Show what's in the knowledge base, with a remove button for each
    indexed = rag.list_documents(kb)
    if not indexed:
        st.caption("No documents yet. Add a PDF or Word file above.")
    for name, n_chunks in indexed.items():
        left, right = st.columns([5, 1])
        left.caption(f"📄 {name} ({n_chunks} chunks)")
        if right.button("✖", key=f"rm_{name}", help=f"Remove {name}"):
            rag.remove_document(kb, name)
            path = os.path.join(KNOWLEDGE_DIR, name)
            if os.path.exists(path):
                os.remove(path)
            st.rerun()

    st.divider()
    st.subheader("Settings")
    st.write("**Model:**", MODEL)
    voice_on = st.toggle("🔊 Speak replies", value=True)
    search_on = st.toggle("🌐 Search the web", value=False)
    tools_on = st.toggle("🧮 Calculator tool", value=True)   # NEW


# --- Show all previous messages ------------------------------
for msg in st.session_state.history:
    role = "assistant" if msg["role"] == "model" else "user"
    with st.chat_message(role):
        for picture in msg.get("images", []):
            st.image(picture, width=250)
        st.markdown(msg["shown"])
        if role == "assistant":
            copy_button(msg["parts"][0]["text"])   # NEW: copy button under each reply
            if msg.get("retrieved"):                # NEW: what RAG found for this answer
                with st.expander("🔍 Document excerpts used"):
                    for hit in msg["retrieved"]:
                        st.markdown(f"**{rag.label(hit)}** · distance {hit['distance']}")
                        st.caption(hit["text"])


# --- Play the latest reply out loud --------------------------
if st.session_state.reply_audio:
    st.audio(st.session_state.reply_audio, format="audio/mp3", autoplay=True)
    st.session_state.reply_audio = None


# --- One chat box: type, 🎤 record, or 📎 attach files ---------
prompt = st.chat_input(
    "Type, record, or attach files...",
    accept_audio=True,              # 🎤 microphone button
    accept_file="multiple",         # 📎 attach button (several files allowed)
    file_type=FILE_TYPES,
)

user_parts = []    # what Gemini will receive
shown = ""         # what we show in the chat
images = []        # pictures to show in the chat

if prompt:
    text = prompt.text or ""

    # 1. Voice recording -> text
    if prompt.audio:
        with st.spinner("Listening..."):
            try:
                text = (text + " " + transcribe(prompt.audio.getvalue())).strip()
            except Exception as error:
                st.error(f"Couldn't understand the audio: {error}")

    # 2. Attached files -> Gemini parts
    files = prompt.files or []
    total_mb = sum(f.size for f in files) / (1024 * 1024)
    if total_mb > MAX_UPLOAD_MB:
        st.error(f"Files are too big ({total_mb:.1f} MB). Please keep them under {MAX_UPLOAD_MB} MB in total.")
        files = []

    file_labels = []
    for f in files:
        try:
            user_parts.append(file_to_part(f))
            file_labels.append(f"📎 {f.name}")
            if f.type and f.type.startswith("image/"):
                images.append(f.getvalue())
        except Exception as error:
            st.error(f"Couldn't read {f.name}: {error}")

    # If only files were sent, ask about them by default
    if file_labels and not text:
        text = "Please look at the attached file(s) and tell me what they contain."

    if text:
        user_parts.append({"text": text})
    shown = "  \n".join(file_labels + ([text] if text else []))


# --- Chat flow -----------------------------------------------
if user_parts:
    with st.chat_message("user"):
        for picture in images:
            st.image(picture, width=250)
        st.markdown(shown)
    st.session_state.history.append(
        {"role": "user", "parts": user_parts, "shown": shown, "images": images}
    )

    # Tell the bot today's date, and give it Google Search if switched on
    today = date.today().strftime("%A, %d %B %Y")
    instructions = SYSTEM_PROMPT + f" Today's date is {today}."
    if agentic_on:
        # NEW: tell Gemini about its document tools (agentic RAG)
        instructions += (
            " You can search the user's personal documents with the "
            "search_documents tool and see which documents exist with "
            "list_documents. Whenever a question could be answered from their "
            "documents, search first instead of guessing. Use the chat so far to "
            "write a complete search phrase (for follow-ups like 'what about "
            "interns?', include the topic being discussed). If the results don't "
            "contain the answer, you may try once more with different words. "
            "The search always returns the closest excerpts even when they are "
            "unrelated, so judge for yourself whether they actually answer the "
            "question. If they do, answer from them and mention which document "
            "the answer came from. If they don't, do NOT stop at 'not found': "
            "answer the question yourself from your own general knowledge, and "
            "briefly mention that it isn't from their documents. For general "
            "questions that clearly have nothing to do with their documents, "
            "answer directly without searching."
        )

    # NEW: the list of tools Gemini may use for this question.
    # Python functions (from tools.py) are run automatically by the library:
    # Gemini asks for a tool -> the library runs your function -> sends the
    # result back -> Gemini continues writing the answer.
    #
    # NEW (multi-user): a FRESH set of tools for this request, connected to
    # THIS user's knowledge base, with its own call log. Nothing is shared
    # between people using the app at the same time.
    call_log = []
    tool_list = tools.build_tools(
        call_log,
        knowledge_base=kb,
        calculator_on=tools_on,
        documents_on=agentic_on,   # agentic RAG
    )
    if search_on:
        tool_list.append(types.Tool(google_search=types.GoogleSearch()))

    # Gemini only needs "role" and "parts" from each message
    contents = [
        {"role": m["role"], "parts": m["parts"]} for m in st.session_state.history
    ]

    # NEW: RAG — find relevant excerpts from your documents and add them
    # to THIS question only (they aren't saved in the history, which keeps
    # later requests small and saves quota)
    retrieved = []
    question = user_parts[-1].get("text", "")
    if kb_on and question:
        try:
            retrieved = rag.search(kb, question)
        except Exception as error:
            st.warning(f"Knowledge base search failed: {error}")
    if retrieved:
        contents[-1] = {
            "role": "user",
            "parts": [{"text": rag.build_context(retrieved)}] + user_parts,
        }

    with st.chat_message("assistant"):
        chunks = []
        try:
            # NEW: generate_content_stream sends the reply piece by piece
            stream = client.models.generate_content_stream(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=instructions,
                    tools=tool_list or None,
                    # NEW: at most 5 tool rounds per answer, so an agent can't
                    # loop forever and burn through your free quota
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        maximum_remote_calls=5
                    ),
                ),
            )
            # st.write_stream shows each piece as it arrives (typing effect)
            # and gives back the full text at the end
            reply_text = st.write_stream(text_pieces(stream, chunks))
        except Exception as error:
            st.error(f"Something went wrong: {error}")
            st.session_state.history.pop()
            st.stop()

        if not isinstance(reply_text, str) or not reply_text.strip():
            if len(call_log) >= 5:
                # NEW: the agent used all its tool steps without finishing
                reply_text = (
                    "I used all my search steps without finding a clear answer. "
                    "Try asking a more specific question."
                )
            else:
                reply_text = "Sorry, I couldn't come up with an answer."
            st.markdown(reply_text)

        # If Gemini searched the web, collect the source links
        sources = []
        for chunk in chunks:
            try:
                web_chunks = chunk.candidates[0].grounding_metadata.grounding_chunks or []
            except (AttributeError, IndexError, TypeError):
                continue   # this chunk has no search info
            for web_chunk in web_chunks:
                if web_chunk.web and web_chunk.web.uri:
                    link = f"[{web_chunk.web.title}]({web_chunk.web.uri})"
                    if link not in sources:
                        sources.append(link)

        # The reply text is already on screen (streamed), so only add the sources
        shown_reply = reply_text
        if sources:
            sources_line = "**Sources:** " + " · ".join(sources[:5])
            st.markdown(sources_line)
            shown_reply += "\n\n" + sources_line

        # NEW: show which of your tools were used, and with what
        tool_lines = []
        for call in call_log:
            if call["tool"] == "calculator":
                tool_lines.append(f"🧮 **Calculator:** `{call['input']}` = {call['output']}")
            elif call["tool"] == "search_documents":
                found = len(call.get("hits", []))
                tool_lines.append(f"🔎 **Searched documents for:** “{call['input']}” → {found} excerpt(s)")
                retrieved += call.get("hits", [])   # show them in the excerpts panel too
            elif call["tool"] == "list_documents":
                tool_lines.append("🗂️ **Checked which documents exist**")
        if tool_lines:
            tools_text = "  \n".join(tool_lines)
            st.markdown(tools_text)
            shown_reply += "\n\n" + tools_text

        # NEW: list the documents the excerpts came from
        if retrieved:
            # remove duplicate excerpts (agentic RAG may find the same one twice)
            unique = {}
            for hit in retrieved:
                unique.setdefault((hit["source"], hit["page"], hit["text"]), hit)
            retrieved = list(unique.values())
            doc_names = list(dict.fromkeys(rag.label(h) for h in retrieved))   # no duplicates
            # "Searched" (not "used"): in agentic mode Gemini may decide the
            # excerpts weren't relevant and answer from its own knowledge
            docs_line = "📚 **Documents searched:** " + " · ".join(doc_names)
            st.markdown(docs_line)
            shown_reply += "\n\n" + docs_line

    st.session_state.history.append(
        {
            "role": "model",
            "parts": [{"text": reply_text}],
            "shown": shown_reply,
            "retrieved": retrieved,   # NEW: kept so you can inspect them later
        }
    )

    # NEW: save the conversation to its file (create the file for a new chat)
    if st.session_state.chat_id is None:
        st.session_state.chat_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        first_user_msg = st.session_state.history[0]["shown"]
        st.session_state.chat_title = make_title(first_user_msg)
    save_chat(
        st.session_state.chat_id,
        st.session_state.chat_title,
        st.session_state.history,
    )

    if voice_on:
        try:
            st.session_state.reply_audio = speak(reply_text)   # speak without the links
        except Exception as error:
            st.warning(f"Couldn't create voice reply: {error}")

    st.rerun()