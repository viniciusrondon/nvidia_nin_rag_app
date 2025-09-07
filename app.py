import streamlit as st
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

from dotenv import load_dotenv
from openai import OpenAI

from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser




############################## setup ##############################
load_dotenv()

## openai
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

## nvidia
os.environ["NVIDIA_API_KEY"] = os.getenv("NVIDIA_API_KEY")

client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = os.getenv("NVIDIA_API_KEY")
)

llm = ChatNVIDIA(model="openai/gpt-oss-20b", temperature=0)


prompt = ChatPromptTemplate.from_template(
    template="""
    You are a helpful assistant that can answer questions based on the provide context only.
    Provide the most accurate response based on the question.
    intedentify the language that the user is speaking in the question and only provide the answer in the same user language.
    Context: {context}
    Question: {input}
    Answer:
    """
)


###########################classes############################

class SimilarityVisualizer:
    """Minimalist class to visualize similarity distances between question, contexts, and answer"""
    
    def __init__(self, embeddings_model):
        """Initialize with embeddings model for text encoding"""
        self.embeddings_model = embeddings_model
    
    def _get_embedding(self, text):
        """Get embedding vector for a text"""
        return np.array(self.embeddings_model.embed_query(text))
    
    def _compute_cosine_similarities(self, question_emb, context_embs, answer_emb):
        """Compute cosine similarities between question and contexts/answer"""
        # Reshape for sklearn cosine_similarity
        question_emb = question_emb.reshape(1, -1)
        
        # Calculate similarities
        context_sims = []
        for ctx_emb in context_embs:
            ctx_emb = ctx_emb.reshape(1, -1)
            sim = cosine_similarity(question_emb, ctx_emb)[0][0]
            context_sims.append(sim)
        
        # Answer similarity
        answer_emb = answer_emb.reshape(1, -1)
        answer_sim = cosine_similarity(question_emb, answer_emb)[0][0]
        
        return context_sims, answer_sim
    
    def create_similarity_chart(self, question, contexts, answer):
        """Create and display similarity visualization chart"""
        try:
            # Get embeddings
            question_emb = self._get_embedding(question)
            context_embs = [self._get_embedding(ctx.page_content) for ctx in contexts[:5]]  # Top 5
            answer_emb = self._get_embedding(answer)
            
            # Compute similarities
            context_sims, answer_sim = self._compute_cosine_similarities(
                question_emb, context_embs, answer_emb
            )
            
            # Create visualization
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Prepare data
            labels = [f'Context {i+1}' for i in range(len(context_sims))] + ['Answer']
            similarities = context_sims + [answer_sim]
            colors = ['steelblue'] * len(context_sims) + ['forestgreen']
            
            # Create bar chart
            bars = ax.bar(labels, similarities, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Styling
            ax.set_ylim(0, 1)
            ax.set_ylabel('Cosine Similarity', fontsize=12)
            ax.set_title('Similarity: Question vs Retrieved Contexts & Answer', fontsize=14, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, sim in zip(bars, similarities):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{sim:.3f}', ha='center', va='bottom', fontsize=10)
            
            plt.xticks(rotation=45)
            plt.tight_layout()
            
            return fig
            
        except Exception as e:
            st.error(f"Error creating similarity chart: {str(e)}")
            return None

###########################functions############################

def check_pdf_files(data_folder="data/"):
    """Check data folder and return list of PDF files"""
    if not os.path.exists(data_folder):
        return []
    return [f for f in os.listdir(data_folder) if f.endswith('.pdf')]

def create_and_save_vectorstore(data_folder="data/", db_path="data/faiss_db"):
    """Load PDFs, create embeddings, and save FAISS database to disk"""
    try:
        # 1. Check data folder and list PDFs
        pdf_files = check_pdf_files(data_folder)
        if not pdf_files:
            st.error(f"No PDF files found in {data_folder}")
            return False
        
        st.info(f"Found {len(pdf_files)} PDF files: {', '.join(pdf_files)}")
        
        # 2. Load PDFs from directory
        loader = PyPDFDirectoryLoader(data_folder)
        docs = loader.load()
        
        if not docs:
            st.error("Failed to load documents")
            return False
        
        # 3. Recursive text splitting
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        
        # 4. Split documents into chunks
        final_docs = text_splitter.split_documents(docs)
        
        if not final_docs:
            st.error("No text chunks created")
            return False
        
        # 5. Create embeddings and FAISS vectorstore
        embeddings = NVIDIAEmbeddings()
        vectorstore = FAISS.from_documents(final_docs, embeddings)
        
        # 6. Save FAISS database to disk
        vectorstore.save_local(db_path)
        
        st.success(f"✅ Vectorstore created and saved!")
        st.info(f"📄 Processed {len(docs)} documents into {len(final_docs)} chunks")
        st.info(f"💾 Saved to: {db_path}")
        
        return True
        
    except Exception as e:
        st.error(f"Error creating vectorstore: {str(e)}")
        return False

def load_vectorstore(db_path="data/faiss_db"):
    """Load existing FAISS database from disk"""
    try:
        embeddings = NVIDIAEmbeddings()
        vectorstore = FAISS.load_local(
            db_path, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        st.session_state.vectorstore = vectorstore
        st.success("✅ Loaded existing vectorstore from disk")
        return True
    except Exception as e:
        st.error(f"Failed to load vectorstore: {str(e)}")
        return False



###########################streamlit############################
st.title("NVIDIA NIM Demo")

# Initialize vectorstore and similarity visualizer on app start
DB_PATH = "data/faiss_db"

# Check if vectorstore exists, if not create it
if "vectorstore" not in st.session_state:
    if os.path.exists(DB_PATH):
        # Load existing vectorstore
        st.info("🔄 Loading existing vectorstore...")
        load_vectorstore(DB_PATH)
    else:
        # Show PDF files found
        pdf_files = check_pdf_files("data/")
        if pdf_files:
            st.info(f"📄 Found {len(pdf_files)} PDF files: {', '.join(pdf_files)}")
            st.warning("⚠️ No vectorstore found. Please create embeddings first.")

# Initialize similarity visualizer
if "similarity_viz" not in st.session_state:
    st.session_state.similarity_viz = SimilarityVisualizer(NVIDIAEmbeddings())

# UI Controls
col1, col2 = st.columns([3, 1])

with col1:
    prompt_1 = st.text_input("Enter your question", placeholder="Ask something about your documents...")

with col2:
    st.write("")  # spacing
    if st.button("🔄 Rebuild DB"):
        with st.spinner("Creating new vectorstore..."):
            success = create_and_save_vectorstore("data/", DB_PATH)
            if success:
                load_vectorstore(DB_PATH)

# Query Processing
if prompt_1:
    if "vectorstore" not in st.session_state:
        st.warning("⚠️ Please create embeddings first by clicking '🔄 Rebuild DB' button.")
    else:
        with st.spinner("🤖 Generating response..."):
            # Create retrieval chain
            document_chain = create_stuff_documents_chain(llm, prompt)
            retriever = st.session_state.vectorstore.as_retriever()
            retriever_chain = create_retrieval_chain(retriever, document_chain)
            
            # Process query
            start = time.process_time()
            response = retriever_chain.invoke({"input": prompt_1})
            processing_time = time.process_time() - start
            
            # Display results
            st.write("### 🎯 Answer:")
            st.write(response["answer"])
            st.caption(f"⏱️ Processing time: {processing_time:.2f} seconds")
            
            # Create two columns for layout
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # Show source documents
                with st.expander("📚 Source Documents", expanded=False):
                    for i, doc in enumerate(response["context"]):
                        st.write(f"**📄 Document {i+1}:**")
                        st.write(doc.page_content)
                        if i < len(response["context"]) - 1:
                            st.divider()
            
            with col2:
                # Show similarity visualization
                with st.expander("📊 Similarity Analysis", expanded=False):
                    with st.spinner("Creating similarity chart..."):
                        fig = st.session_state.similarity_viz.create_similarity_chart(
                            prompt_1, 
                            response["context"], 
                            response["answer"]
                        )
                        if fig:
                            st.pyplot(fig)
                            st.caption("Higher values indicate greater similarity to the question")
