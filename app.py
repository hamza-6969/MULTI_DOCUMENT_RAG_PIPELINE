import streamlit as st
from main import build_vectorstore, build_app, ask_question


st.title("Multi-Document RAG Pipeline")


with st.container(border=True):
    st.header("Upload files to build your knowledge base")
    uploaded_files = st.file_uploader("Choose files", accept_multiple_files=True, type=["pdf", "txt", "csv"])
    st.header("Upload any URL to build your knowledge base")
    urls = st.text_area("Enter URLs (one per line):")
    if st.button("Build Knowledge Base", type="primary"):
        if not uploaded_files and not urls:
            st.warning("Please upload at least one file or enter at least one URL to build the knowledge base.")
        else :
            with st.spinner("Building the knowledge base..."):
                st.session_state["retriever"] = build_vectorstore(uploaded_files, urls)
                st.session_state["app"] = build_app(st.session_state["retriever"])
                st.success("Knowledge base built successfully!")


st.subheader("Ask questions about your documents")    
question = st.text_input("Ask a question about your documents:")
if st.button("Get Answer", type="primary"):
    if "app" not in st.session_state:
        st.warning("Please build the knowledge base first by uploading files.")
    elif not question.strip():
        st.warning("Please enter a question to get an answer.")
    else :
        with st.spinner("Getting the answer..."):
            answer = ask_question(question, st.session_state["app"])
            st.markdown(f"**Answer:** {answer}")