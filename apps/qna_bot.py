from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
import streamlit as st

llm=ChatMistralAI(
    model="mistral-small-latest"
)

st.title("AI QnA Bot")
st.markdown("My QnA bot with Langchain and MistralAI !")

if "messages" not in st.session_state:
    st.session_state.messages=[]

for msg in st.session_state.messages:
    role=msg["role"]
    content=msg["content"]
    st.chat_message(role).markdown(content)

query=st.chat_input("Ask me anything !")

if query:
    st.session_state.messages.append({"role":"user","content":query})
    st.chat_message("user").markdown(query)
    res=llm.invoke(query)
    st.chat_message("ai").write(res.content)
    st.session_state.messages.append({"role":"ai","content":res.content})







