
import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.types import Command

from helpdesk.graph import AGENTS, build_graph
from helpdesk.rag import add_document, load_folder

load_dotenv()
st.set_page_config(page_title="Developer Helpdesk", page_icon="🛠️")
st.title("Developer Helpdesk")

if not os.getenv("GOOGLE_API_KEY"):
    st.error("Set GOOGLE_API_KEY in your .env file, then restart the app.")
    st.stop()

ss = st.session_state
if "graph" not in ss:
    llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), max_retries=3)
    store = InMemoryVectorStore(GoogleGenerativeAIEmbeddings(
        model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")))
    load_folder(store, "sample_docs")
    ss.store, ss.graph = store, build_graph(llm, store)
    ss.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    ss.indexed = set()


def run(payload):
    try:
        with st.spinner("Working..."):
            ss.graph.invoke(payload, ss.config)
    except Exception as error:
        st.error(f"The request failed: {error}")
        st.stop()
    st.rerun()


with st.sidebar:
    if st.button("New chat"):
        ss.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        st.rerun()
    st.header("Your documents")
    files = st.file_uploader("Add .txt, .md or .pdf", type=["txt", "md", "pdf"],
                             accept_multiple_files=True)
    for f in files or []:
        if f.file_id not in ss.indexed:
            try:
                count = add_document(ss.store, f.name, f.getvalue())
            except Exception as error:
                st.error(f"Could not index {f.name}: {error}")
                continue
            ss.indexed.add(f.file_id)
            if count:
                st.success(f"{f.name}: {count} chunks added")
            else:
                st.warning(f"{f.name} has no readable text.")

snapshot = ss.graph.get_state(ss.config)
state = snapshot.values
pending = [i.value for task in snapshot.tasks for i in task.interrupts]

for role, text in state.get("history", []):
    st.chat_message(role).markdown(text)

if pending:
    request = pending[0]
    st.chat_message("human").markdown(state["question"])
    if request["type"] == "pick":
        st.info("I'm not sure who should handle this. Choose an agent.")
        choice = st.radio("Agent", AGENTS, index=AGENTS.index(request["suggested"]))
        if st.button("Send to agent"):
            run(Command(resume=choice))
    else:
        st.warning("Review this code answer before it is released.")
        st.markdown(request["draft"])
        text = st.text_area("Edit if needed", request["draft"], height=250)
        approve, edit, reject = st.columns(3)
        if approve.button("Approve original"):
            run(Command(resume={"action": "approve"}))
        if edit.button("Send edited"):
            run(Command(resume={"action": "edit", "text": text}))
        if reject.button("Reject"):
            run(Command(resume={"action": "reject"}))
elif state.get("route"):
    st.caption(f"Last handled by the {state['route']} agent")

if question := st.chat_input("Ask a question", disabled=bool(pending)):
    run({"question": question})
