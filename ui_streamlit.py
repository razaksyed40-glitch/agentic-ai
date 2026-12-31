import requests
import streamlit as st

st.title("Autonomous AI Personal Assistant")
st.session_state.setdefault("msgs", [])

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask something...")
if prompt:
    st.session_state.msgs.append({"role": "user", "content": prompt})
    resp = requests.post(
        "http://127.0.0.1:8001/chat",
        json={"message": prompt, "history": st.session_state.msgs[:-1]},
        timeout=60,
    )
    if resp.ok:
        data = resp.json()
        reply = f"{data['reply']} ({data['latency_sec']}s)"
    else:
        reply = resp.text
    st.session_state.msgs.append({"role": "assistant", "content": reply})
    st.rerun()