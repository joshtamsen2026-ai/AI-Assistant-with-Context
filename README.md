# Strata: an AI assistant with context

A Streamlit chat app that answers with Google Gemini. You choose the assistant's personality and the context areas it should know about, and both go to the model with every question.

## Run it

You need Python 3.13 or newer. Open a terminal in this folder:

```
python -m pip install -r requirements.txt
python -m streamlit run ai_assistant.py
```

The app opens at http://localhost:8501.

## Add a Gemini key

1. Get a free key at https://aistudio.google.com/apikey.
2. Paste it into the box on the first page and press Enter.

The key is kept only while the page is open. To save it for next time, create the file `.streamlit/secrets.toml` in your user folder with this line:

```
GEMINI_API_KEY = "your key"
```

## Where each requirement is

| Requirement | In the app | In `ai_assistant.py` |
|---|---|---|
| Chat interface | Main page | `main()`, `render_message()` |
| Chat history | Stays on screen after every action | `st.session_state["messages"]`, `render_chat()` |
| System prompt | Sidebar, **Context** tab | `sidebar_context()` |
| Context checkboxes | Sidebar, **Context** tab | `sidebar_context()`, `add_areas()` |
| Clear Chat button | Top of the sidebar | `clear_chat()` |
| Loading indicator | "Thinking..." while it answers | `generate_answer()` |
| Response generation | Live, streamed answers from Gemini | `stream_gemini()` |
| Copy Conversation (enrichment) | Sidebar | `sidebar_copy()`, `chat_as_text()` |
| Download as .txt (bonus) | Sidebar, inside Copy Conversation | `sidebar_copy()` |

To see the context at work, choose **More**, then **Inspect the prompt**. It shows the exact text that goes to the model.

## Extra features

There are 30, and **Guide** in the app describes each one. Good ones to try first:

- Ask "Use Python to plot sin(x) from 0 to 10". Gemini writes the code, runs it, and shows the chart.
- Choose **Study** to turn a chat into a quiz, flashcards, or a concept map.
- Choose **Charts**, then **Sample data**, and say what you want to see.
- Add a PDF in the **Knowledge** tab and ask about it. The answer lists its sources.
