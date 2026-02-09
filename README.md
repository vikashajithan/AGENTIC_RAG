# 🤖 Agentic RAG Chatbot

A modern, intelligent chatbot that combines Retrieval-Augmented Generation (RAG) with web search capabilities. Built with LangChain, Streamlit, Groq, and SerpAPI.

## ✨ Features

- 🎯 **Agentic Architecture**: Intelligent decision-making between knowledge base and web search
- 📚 **RAG-Powered**: Search your uploaded documents first
- 🌐 **Web Search Fallback**: Automatically searches the web when information isn't in your knowledge base
- 🎨 **Modern UI**: Funky gradient design with smooth animations
- ⚡ **Fast Responses**: Powered by Groq's lightning-fast LLM inference
- 💬 **Conversational**: Natural chat interface with message history

## 🚀 How It Works

1. **Knowledge Base First**: When you ask a question, the agent first searches your uploaded documents
2. **Web Search Fallback**: If the answer isn't found in your documents, it automatically searches the web
3. **Intelligent Responses**: Combines information from both sources to give you comprehensive answers

## 📋 Prerequisites

- Python 3.8 or higher
- Groq API Key ([Get it here](https://console.groq.com))
- SerpAPI Key ([Get it here](https://serpapi.com))

## 🛠️ Installation

1. **Clone or download the project files**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the application:**
```bash
streamlit run agentic_rag_chatbot.py
```

## 🔑 Setup

1. **Launch the app** - The app will open in your browser
2. **Enter API Keys** - Add your Groq API Key and SerpAPI Key in the sidebar
3. **Upload Knowledge Base** (Optional) - Upload a .txt file with your custom knowledge
4. **Initialize** - Click the initialization button
5. **Start Chatting!** - Ask questions and get intelligent responses

## 💡 Usage Examples

### With Knowledge Base:
- "What is ACME Corporation?" → Answers from your documents
- "Who is the current CEO of Apple?" → Web search results
- "What are ACME's pricing plans?" → Knowledge base + web if needed

### Web Search Only Mode:
- "What's the weather in Paris today?"
- "Latest news on AI developments"
- "Who won the Super Bowl in 2024?"

## 🎨 Features Breakdown

### Intelligent Agent
- Uses ReAct (Reasoning + Acting) pattern
- Automatically chooses between knowledge base and web search
- Provides transparent reasoning about information sources

### Modern UI
- Gradient backgrounds with purple/blue theme
- Animated chat messages
- Smooth transitions and hover effects
- Responsive design

### Vector Search
- Uses FAISS for fast similarity search
- Sentence transformers for embeddings
- Semantic search capabilities

## 📁 Project Structure

```
agentic-rag-chatbot/
├── agentic_rag_chatbot.py      # Main application
├── requirements.txt             # Python dependencies
├── sample_knowledge_base.txt    # Sample knowledge base
└── README.md                    # This file
```

## 🔧 Customization

### Change LLM Model
Edit line 103 in `agentic_rag_chatbot.py`:
```python
model_name="mixtral-8x7b-32768"  # Try: llama3-70b-8192, gemma-7b-it
```

### Modify UI Colors
Update the CSS in the `st.markdown()` section (lines 20-85)

### Adjust Chunk Size
Modify the text splitter parameters (lines 100-104):
```python
chunk_size=1000,      # Increase for larger chunks
chunk_overlap=200,    # Overlap between chunks
```

## 🐛 Troubleshooting

**Error: API Key not found**
- Make sure you've entered both API keys in the sidebar
- Check that your API keys are valid

**Error: No module named 'X'**
- Run `pip install -r requirements.txt` again
- Ensure you're using Python 3.8+

**Slow responses**
- Check your internet connection
- Try a smaller model in Groq
- Reduce chunk size for faster processing

## 🌟 Advanced Features

### Multi-Document Support
To add support for multiple file types, modify the file uploader:
```python
uploaded_files = st.file_uploader(
    "Upload files",
    type=['txt', 'pdf', 'docx'],
    accept_multiple_files=True
)
```

### Add Memory
The current version doesn't maintain conversation history in the agent. To add:
```python
memory = ConversationBufferMemory(memory_key="chat_history")
```

## 📝 License

MIT License - Feel free to use and modify!

## 🤝 Contributing

Contributions welcome! Feel free to submit issues and pull requests.

## 📧 Support

For questions or issues, please open a GitHub issue.

---

**Built with ❤️ using LangChain, Streamlit, Groq, and SerpAPI**
