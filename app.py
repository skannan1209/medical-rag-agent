import streamlit as st
import re
from graph import app 
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="Local Medical Agent", page_icon="🩺")

def extract_thinking(text):
    think_pattern = r"<think>(.*?)</think>"
    match = re.search(think_pattern, text, re.DOTALL)
    thinking_content = match.group(1).strip() if match else ""
    final_answer = re.sub(think_pattern, "", text, flags=re.DOTALL).strip()
    return thinking_content, final_answer

st.title("🩺 Patient Advocate")
st.caption("Running 100% Locally on MacBook Pro")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    show_thinking = st.toggle("Show AI Thinking", value=True)
    if st.button("Reset Chat"):
        st.session_state.chat_history = []
        st.rerun()

for message in st.session_state.chat_history:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

if prompt := st.chat_input("Type your question here..."):
    st.session_state.chat_history.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            inputs = {"messages": [HumanMessage(content=prompt)]}
            raw_res = ""
            for output in app.stream(inputs, config={"recursion_limit": 10}):
                for node, data in output.items():
                    if node == "generate":
                        raw_res = data["messages"][-1].content

            thinking, answer = extract_thinking(raw_res)
            if show_thinking and thinking:
                with st.expander("🧠 Internal Reasoning"):
                    st.info(thinking)
            st.markdown(answer)
            st.session_state.chat_history.append(AIMessage(content=answer))