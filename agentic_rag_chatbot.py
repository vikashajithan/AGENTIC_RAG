import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os
from typing import List
import time

# Load environment variables
load_dotenv()

# Get API keys from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

# Page config with modern theme
st.set_page_config(
    page_title="🤖 Agentic RAG Chatbot",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern and funky design
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        display: flex;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        animation: slideIn 0.3s ease-out;
    }
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    .user-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    .bot-message {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    .stTextInput > div > div > input {
        border-radius: 20px;
        border: 2px solid #667eea;
        padding: 10px 20px;
    }
    .stButton > button {
        border-radius: 20px;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border: none;
        padding: 10px 30px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    h1, h2, h3 {
        color: white;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    .stFileUploader {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 20px;
    }
    .info-box {
        background: rgba(255, 255, 255, 0.2);
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        color: white;
    }
    .status-badge {
        display: inline-block;
        padding: 5px 15px;
        border-radius: 20px;
        margin: 5px;
        font-weight: bold;
    }
    .status-success {
        background: #10b981;
        color: white;
    }
    .status-error {
        background: #ef4444;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'llm' not in st.session_state:
    st.session_state.llm = None
if 'search' not in st.session_state:
    st.session_state.search = None
if 'initialized' not in st.session_state:
    st.session_state.initialized = False

def initialize_system():
    """Initialize LLM and Search with API keys from .env"""
    try:
        if not GROQ_API_KEY or not SERPAPI_KEY:
            return False, "API keys not found in .env file!"
        
        st.session_state.llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="llama-3.1-8b-instant",
            temperature=0.7
        )
        st.session_state.search = SerpAPIWrapper(serpapi_api_key=SERPAPI_KEY)
        st.session_state.initialized = True
        return True, "System initialized successfully!"
    except Exception as e:
        return False, f"Error initializing: {str(e)}"

def create_vectorstore(documents: List[str]) -> FAISS:
    """Create FAISS vectorstore from documents"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    docs = [Document(page_content=doc) for doc in documents]
    splits = text_splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore

def search_knowledge_base(query: str, vectorstore) -> str:
    """Search the knowledge base"""
    if vectorstore is None:
        return None
    
    try:
        docs = vectorstore.similarity_search(query, k=3)
        if docs:
            context = "\n\n".join([doc.page_content for doc in docs])
            return context
    except Exception as e:
        return None
    return None

def search_web(query: str, search_tool) -> str:
    """Search the web"""
    if search_tool is None:
        return None
    
    try:
        result = search_tool.run(query)
        return result
    except Exception as e:
        return f"Web search error: {str(e)}"

def get_agentic_response(query: str, llm, vectorstore, search_tool):
    """
    Agentic RAG: First tries knowledge base, then falls back to web search
    """
    response_parts = []
    
    # Step 1: Try knowledge base first
    kb_result = search_knowledge_base(query, vectorstore)
    
    if kb_result:
        # We found something in knowledge base
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant. Use the provided context from the knowledge base to answer the question. 
            If the context doesn't contain enough information, say so and mention that you'll search the web for additional information.
            
            Context from Knowledge Base:
            {context}
            """),
            ("human", "{question}")
        ])
        
        chain = prompt | llm | StrOutputParser()
        kb_answer = chain.invoke({
            "context": kb_result,
            "question": query
        })
        
        response_parts.append(f"📚 **From Knowledge Base:**\n{kb_answer}")
        
        # Check if we need web search as well
        if "don't have" in kb_answer.lower() or "not sure" in kb_answer.lower() or "cannot find" in kb_answer.lower():
            web_result = search_web(query, search_tool)
            if web_result:
                web_prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful AI assistant. Use the web search results to provide additional information."),
                    ("human", "Question: {question}\n\nWeb Search Results: {web_results}\n\nProvide a clear answer based on these results.")
                ])
                web_chain = web_prompt | llm | StrOutputParser()
                web_answer = web_chain.invoke({
                    "question": query,
                    "web_results": web_result
                })
                response_parts.append(f"\n\n🌐 **Additional Info from Web:**\n{web_answer}")
    else:
        # No knowledge base or no relevant results, use web search
        web_result = search_web(query, search_tool)
        if web_result:
            web_prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful AI assistant. Answer the question based on the web search results provided."),
                ("human", "Question: {question}\n\nWeb Search Results: {web_results}\n\nProvide a clear and informative answer.")
            ])
            web_chain = web_prompt | llm | StrOutputParser()
            web_answer = web_chain.invoke({
                "question": query,
                "web_results": web_result
            })
            response_parts.append(f"🌐 **From Web Search:**\n{web_answer}")
        else:
            # Fallback to LLM's knowledge
            fallback_prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful AI assistant. Answer the question to the best of your ability."),
                ("human", "{question}")
            ])
            fallback_chain = fallback_prompt | llm | StrOutputParser()
            fallback_answer = fallback_chain.invoke({"question": query})
            response_parts.append(f"🤖 **From AI Knowledge:**\n{fallback_answer}")
    
    return "\n".join(response_parts)

# Auto-initialize on startup
if not st.session_state.initialized:
    success, message = initialize_system()
    if not success:
        st.error(f"⚠️ {message}")
        st.info("💡 Make sure you have a .env file with GROQ_API_KEY and SERPAPI_KEY")
        st.stop()

# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration")
    
    # API Status Display
    st.markdown("### 🔑 API Status")
    if GROQ_API_KEY:
        st.markdown('<span class="status-badge status-success">✓ Groq API</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">✗ Groq API</span>', unsafe_allow_html=True)
    
    if SERPAPI_KEY:
        st.markdown('<span class="status-badge status-success">✓ SerpAPI</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-error">✗ SerpAPI</span>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("📚 Upload Knowledge Base")
    
    uploaded_file = st.file_uploader(
        "Upload text file",
        type=['txt'],
        help="Upload a text file to create your knowledge base"
    )
    
    if uploaded_file:
        if st.button("🚀 Process Document", use_container_width=True):
            with st.spinner("Processing documents..."):
                try:
                    content = uploaded_file.read().decode('utf-8')
                    documents = [content]
                    
                    st.session_state.vectorstore = create_vectorstore(documents)
                    st.success("✅ Knowledge base created!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    if st.button("🔄 Reset Knowledge Base", use_container_width=True):
        st.session_state.vectorstore = None
        st.success("Knowledge base reset!")
        st.rerun()
    
    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <strong>💡 How it works:</strong><br><br>
    1️⃣ <strong>Upload</strong> your documents (optional)<br>
    2️⃣ <strong>Ask</strong> questions in the chat<br>
    3️⃣ Agent <strong>searches</strong> docs first<br>
    4️⃣ <strong>Falls back</strong> to web if needed<br>
    5️⃣ Get <strong>intelligent</strong> responses!
    </div>
    """, unsafe_allow_html=True)
    
    # Show system status
    st.markdown("---")
    st.markdown("### 📊 System Status")
    if st.session_state.llm:
        st.success("✅ LLM Ready")
    else:
        st.error("❌ LLM Not Ready")
    
    if st.session_state.vectorstore:
        st.success("✅ Knowledge Base Loaded")
    else:
        st.info("ℹ️ No Knowledge Base")
    
    if st.session_state.search:
        st.success("✅ Web Search Ready")
    else:
        st.error("❌ Web Search Not Ready")

# Main content
st.title("🤖 Agentic RAG Chatbot")
st.markdown("### *Intelligent responses from your docs + the web* 🌐")

# Display chat messages
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f"""
        <div class="chat-message user-message">
            <div style="margin-right: 10px;">👤</div>
            <div>{message["content"]}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="chat-message bot-message">
            <div style="margin-right: 10px;">🤖</div>
            <div>{message["content"]}</div>
        </div>
        """, unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    if not st.session_state.initialized:
        st.error("⚠️ System not initialized. Please check your .env file!")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        st.markdown(f"""
        <div class="chat-message user-message">
            <div style="margin-right: 10px;">👤</div>
            <div>{prompt}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Get bot response
        with st.spinner("🤔 Thinking..."):
            try:
                bot_response = get_agentic_response(
                    prompt,
                    st.session_state.llm,
                    st.session_state.vectorstore,
                    st.session_state.search
                )
            except Exception as e:
                bot_response = f"❌ Error: {str(e)}\n\nPlease check your API keys and try again."
        
        # Add and display bot message
        st.session_state.messages.append({"role": "assistant", "content": bot_response})
        
        st.markdown(f"""
        <div class="chat-message bot-message">
            <div style="margin-right: 10px;">🤖</div>
            <div>{bot_response}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: white; padding: 20px;'>
    <p>🚀 Powered by Groq + LangChain + SerpAPI 🔥</p>
    <p style='font-size: 12px;'>Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)