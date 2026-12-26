import streamlit as st

from agent import research
from papers import load_papers

st.set_page_config(page_title="Research Assistant", page_icon="🔎")
st.title("🔎 Research Assistant")

if "chat" not in st.session_state:
    st.session_state.chat = []

with st.sidebar:
    files = st.file_uploader("Upload papers (PDF)", type="pdf", accept_multiple_files=True)
    try:
        papers = load_papers(files or [])
    except Exception as error:
        papers = []
        st.error(f"Could not read a PDF: {error}")
    if files and not papers:
        st.warning("No text found. Scanned PDFs are not supported.")
    if st.button("New chat"):
        st.session_state.chat = []


def show(turn):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        for problem in turn.get("problems", []):
            st.warning(problem)
        if turn.get("sources"):
            with st.expander("Sources searched"):
                for number, source in enumerate(turn["sources"], start=1):
                    title, url = source["title"], source["url"]
                    st.markdown(f"[{number}] [{title}]({url})" if url else f"[{number}] {title}")


for turn in st.session_state.chat:
    show(turn)

question = st.chat_input("Ask a research question")
if question:
    # Only the last 3 exchanges are sent, to stay within free token limits
    history = [{"role": t["role"], "content": t["content"]}
               for t in st.session_state.chat[-6:]]
    show({"role": "user", "content": question})
    with st.status("Researching...") as status:
        try:
            answer, sources, problems = research(question, log=st.write, history=history, papers=papers)
        except Exception as error:
            st.error(f"Something went wrong: {error}")
            st.stop()
        status.update(label="Done", state="complete")
    reply = {"role": "assistant", "content": answer, "sources": sources, "problems": problems}
    show(reply)
    st.session_state.chat += [{"role": "user", "content": question}, reply]
