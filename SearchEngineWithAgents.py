import streamlit as st
import os
import uuid
from dotenv import load_dotenv
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_groq import ChatGroq
from langchain.agents import initialize_agent, AgentType
from langchain.callbacks import StreamlitCallbackHandler

api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=250)
arxiv=ArxivQueryRun(api_wrapper=api_wrapper_arxiv)

api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=250)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper_wiki)

search = DuckDuckGoSearchRun(name="Search")


st.title("Search🔎 Engine with Agents")

"""
In this example we're using 'StreamlitCallbackHandler to display the thoughts and actions of an agent in an interactive streamlit app
"""

st.sidebar.title("Settings")

api_key=st.sidebar.text_input("Enter your Groq API Key: ", type="password")

if 'sessions' not in st.session_state:
    st.session_state['sessions'] = {"default": [{
        "role": "assistant",
        "content": "Hi, I'm a conversational agentic chatbot. How can I help you?"
    }]}
if 'current_session' not in st.session_state:
    st.session_state['current_session'] = "default"

st.sidebar.title("Sessions")
session_names = list(st.session_state["sessions"].keys())
selected_session = st.sidebar.selectbox("Select session", session_names, index=session_names.index(st.session_state['current_session']))

if st.sidebar.button("New Session"):
    new_session = f"session_{uuid.uuid4().hex[:6]}"
    st.session_state['sessions'][new_session] = [{"role": "assistant", "content": "Hi, I'm a conversational agentic chatbot. How can I help you?"}]
    st.session_state['current_session'] = new_session
    st.rerun()

if selected_session != st.session_state['current_session']:
    st.session_state['current_session'] = selected_session
    st.rerun()

messages = st.session_state["sessions"][st.session_state["current_session"]]


# if 'messages' not in st.session_state:
#     st.session_state["messages"] = [
#         {"role": "assistant", "content": "Hi, I'm a conversational agentic chatbot. How can I help you?"}
#     ]

for msg in messages:
    st.chat_message(msg["role"]).write(msg['content'])

if api_key:
    if prompt := st.chat_input(placeholder="Ask away!"):
        messages.append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        llm = ChatGroq(groq_api_key=api_key, model_name="gemma2-9b-it", streaming=True)
        tools = [search, wiki, arxiv]

        search_agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, handle_parsing_errors=True)

        with st.chat_message("assistant"):
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            response = search_agent.run(messages, callbacks = [st_cb])
            messages.append({'role': 'assistant', "content": response})
            st.session_state['sessions'][st.session_state["current_session"]] = messages
            st.write(response)
        
