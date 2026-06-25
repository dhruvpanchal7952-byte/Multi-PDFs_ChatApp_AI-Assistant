import streamlit as st
import os
from dotenv import load_dotenv 
load_dotenv()
import warnings
warnings.filterwarnings("ignore")

from langchain_core.documents import Document
from pathlib import Path
from pypdfium2 import PdfDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_mistralai import ChatMistralAI

# Page configuration
st.set_page_config(
    page_title="PDF Chat Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding-top: 0rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .chat-message.user {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
    }
    .chat-message.assistant {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    .sources {
        background-color: #fff9c4;
        padding: 0.5rem;
        border-radius: 0.25rem;
        margin-top: 0.5rem;
        font-size: 0.85rem;
    }
    .stats {
        display: flex;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    .stat-card {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .stat-number {
        font-size: 2rem;
        font-weight: bold;
        color: #2196F3;
    }
    .stat-label {
        font-size: 0.85rem;
        color: #666;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'embeddings' not in st.session_state:
    st.session_state.embeddings = None
if 'llm' not in st.session_state:
    st.session_state.llm = None
if 'pdf_info' not in st.session_state:
    st.session_state.pdf_info = {"pages": 0, "chunks": 0, "folder": ""}

# Initialize embeddings and LLM
@st.cache_resource
def load_models():
    embeddings = HuggingFaceEmbeddings(model_name="Surpem/Supertron-embedding-190M")
    llm = ChatMistralAI(model="mistral-small-2506", temperature=0)
    return embeddings, llm

def load_pdfs(pdf_folder: str):
    """Load PDFs from folder"""
    documents = []
    pdf_files = Path(pdf_folder).glob("*.pdf")
    
    progress_bar = st.progress(0)
    total_files = len(list(Path(pdf_folder).glob("*.pdf")))
    current_file = 0
    
    for pdf_file in pdf_files:
        try:
            pdf = PdfDocument(str(pdf_file))
            
            for page_number in range(len(pdf)):
                page = pdf[page_number]
                text_page = page.get_textpage()
                text = text_page.get_text_range()
                
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_file.name,
                            "page": page_number + 1
                        }
                    )
                )
            
            current_file += 1
            progress_bar.progress(current_file / total_files if total_files > 0 else 1)
        except Exception as e:
            st.error(f"Error loading {pdf_file.name}: {str(e)}")
    
    return documents

def split_documents(documents):
    """Split documents into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)

def create_vector_store(chunks, embeddings):
    """Create vector store from chunks"""
    vector_store = InMemoryVectorStore(embedding=embeddings)
    
    # Add documents in batches
    batch_size = 50
    progress_bar = st.progress(0)
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        vector_store.add_documents(batch)
        progress_bar.progress(min((i + batch_size) / len(chunks), 1.0))
    
    return vector_store

def retrieve_context(vectorstore, query, k=5):
    """Retrieve relevant context from vectorstore"""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    return docs

def build_prompt(question, context):
    """Build prompt with context"""
    context_text = "\n\n".join(
        doc.page_content for doc in context
    )
    
    prompt = f"""You are a helpful PDF assistant.

Answer the question using ONLY the provided context. If the answer is not in the context, say "I couldn't find this information in the provided documents."

Context:
{context_text}

Question:
{question}

Answer:"""
    return prompt

def ask_question(question):
    """Ask a question and get answer"""
    if st.session_state.vectorstore is None:
        st.error("Please load PDFs first!")
        return
    
    # Retrieve context
    docs = retrieve_context(st.session_state.vectorstore, question)
    
    # Build prompt and get response
    prompt = build_prompt(question, docs)
    response = st.session_state.llm.invoke(prompt)
    
    # Extract sources
    sources = set()
    for doc in docs:
        source = f"{doc.metadata['source']} (Page {doc.metadata['page']})"
        sources.add(source)
    
    return response.content, list(sources)

# Main UI
st.title("📄 PDF Chat Assistant")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # PDF Loading Section
    st.subheader("📁 Load PDFs")
    folder_path = st.text_input(
        "Enter folder path containing PDFs:",
        value="",
        placeholder="e.g., /path/to/pdfs"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        load_btn = st.button("Load PDFs", use_container_width=True)
    with col2:
        clear_btn = st.button("Clear", use_container_width=True)
    
    if clear_btn:
        st.session_state.vectorstore = None
        st.session_state.chat_history = []
        st.session_state.pdf_info = {"pages": 0, "chunks": 0, "folder": ""}
        st.rerun()
    
    if load_btn:
        if not folder_path:
            st.error("Please enter a folder path")
        elif not os.path.exists(folder_path):
            st.error("Folder path does not exist")
        else:
            with st.spinner("Loading PDFs..."):
                try:
                    # Initialize models if not already done
                    if st.session_state.embeddings is None:
                        st.session_state.embeddings, st.session_state.llm = load_models()
                    
                    # Load and process PDFs
                    docs = load_pdfs(folder_path)
                    if not docs:
                        st.error("No PDFs found in the folder")
                    else:
                        st.write(f"✓ Loaded {len(docs)} pages")
                        
                        chunks = split_documents(docs)
                        st.write(f"✓ Created {len(chunks)} chunks")
                        
                        vectorstore = create_vector_store(chunks, st.session_state.embeddings)
                        st.session_state.vectorstore = vectorstore
                        st.session_state.pdf_info = {
                            "pages": len(docs),
                            "chunks": len(chunks),
                            "folder": folder_path
                        }
                        st.session_state.chat_history = []
                        
                        st.success("✓ PDFs loaded successfully!")
                        st.rerun()
                
                except Exception as e:
                    st.error(f"Error loading PDFs: {str(e)}")
    
    # Display PDF Info
    if st.session_state.vectorstore is not None:
        st.divider()
        st.subheader("📊 PDF Information")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Pages Loaded", st.session_state.pdf_info["pages"])
        with col2:
            st.metric("Chunks Created", st.session_state.pdf_info["chunks"])
        
        st.caption(f"📂 Folder: {st.session_state.pdf_info['folder']}")
    
    st.divider()
    st.subheader("⚡ Settings")
    
    k_results = st.slider(
        "Number of context chunks to retrieve:",
        min_value=1,
        max_value=10,
        value=5,
        help="More chunks = more context but slower response"
    )
    st.session_state.k_results = k_results

# Main content area
if st.session_state.vectorstore is None:
    st.info("👈 Please load PDFs from the sidebar to get started!")
    
    # Display instructions
    with st.container():
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🚀 How to use:")
            st.write("""
            1. **Load PDFs** - Enter a folder path containing PDF files
            2. **Ask Questions** - Type questions about your documents
            3. **Get Answers** - Receive AI-powered responses with sources
            4. **View Sources** - See which pages the answer came from
            """)
        
        with col2:
            st.subheader("💡 Features:")
            st.write("""
            - 📚 Extract text from multiple PDFs
            - 🔍 Semantic search with embeddings
            - 💬 Chat with your documents
            - 📄 Source attribution
            - ⚡ Fast inference with Mistral AI
            """)

else:
    # Chat interface
    st.subheader("💬 Chat with Your PDFs")
    
    # Display chat history
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            st.markdown(f"""
            <div class="chat-message user">
                <strong>You:</strong><br>
                {message["content"]}
            </div>
            """, unsafe_allow_html=True)
        else:
            sources_html = ""
            if message.get("sources"):
                sources_list = "<br>".join([f"• {s}" for s in message["sources"]])
                sources_html = f"""
                    Sources:
                    {sources_list}
                
                """
            
            st.markdown(f"""
            <div class="chat-message assistant">
                <strong>Assistant:</strong><br>
                {message["content"]}
                {sources_html}
            </div>
            """, unsafe_allow_html=True)
    
    # Input area
    st.divider()
    col1, col2 = st.columns([0.9, 0.1])
    
    with col1:
        question = st.text_input(
            "Ask a question about your PDFs:",
            placeholder="e.g., What is the main topic of these documents?",
            label_visibility="collapsed"
        )
    
    with col2:
        submit_btn = st.button("Send", use_container_width=True)
    
    if submit_btn and question:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })
        
        # Get answer
        with st.spinner("Thinking..."):
            try:
                answer, sources = ask_question(question)
                
                # Add assistant message to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
                
                st.rerun()
            except Exception as e:
                st.error(f"Error getting answer: {str(e)}")
                # Remove the user message if there was an error
                st.session_state.chat_history.pop()

# Footer
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.caption("🔧 Made with Streamlit")
with col2:
    st.caption("🤖 Powered by Mistral AI")
with col3:
    st.caption("🧠 Embeddings by HuggingFace")
    
