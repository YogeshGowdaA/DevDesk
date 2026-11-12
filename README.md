# Developer Helpdesk Assistant

A LangGraph multi-agent helpdesk powered by Gemini, with human-in-the-loop review and a Streamlit UI.

## Features
- A classifier routes each question to a RAG, coding or general agent
- If confidence is below 0.7, you pick the agent
- Code answers wait for you to approve, edit or reject them
- Upload your own .txt, .md or .pdf files

## Run it
Needs Python 3.10+ and a key from Google AI Studio.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # then add your key
streamlit run app.py
```

## Try
- "What is the API rate limit?" (RAG)
- "Write a Python retry decorator" (coding, then review)
- "Help me with the keys" (ambiguous, may ask you to pick)

## Limitations
Memory and the document index are lost on restart. There is no login, and the reviewer is the same person as the user.
