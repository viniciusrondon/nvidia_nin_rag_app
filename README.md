# NVIDIA NIM RAG Q&A System

## Overview

This project implements a sophisticated **Retrieval-Augmented Generation (RAG)** system leveraging NVIDIA's AI endpoints for intelligent document-based question answering. The application combines advanced natural language processing with efficient vector storage to provide accurate, contextually-aware responses from PDF document collections.

## Architecture Overview

The system employs a multi-stage pipeline that processes documents, creates semantic embeddings, and generates contextually relevant responses through retrieval-augmented generation.

```mermaid
flowchart TD
    A[PDF Documents] --> B[Document Loader]
    B --> C[Text Splitter]
    C --> D[NVIDIA Embeddings]
    D --> E[FAISS Vector Store]
    E --> F[Persistent Storage]
    
    G[User Query] --> H[Query Embeddings]
    H --> I[Vector Similarity Search]
    I --> J[Context Retrieval]
    J --> K[NVIDIA LLM]
    K --> L[Generated Answer]
    
    M[Similarity Visualizer] --> N[Cosine Similarity Analysis]
    N --> O[Interactive Charts]
    
    F --> I
    L --> M
    J --> M
    
    style A fill:#e1f5fe
    style E fill:#f3e5f5
    style K fill:#e8f5e8
    style L fill:#fff3e0
```

## System Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Streamlit UI
    participant VS as Vector Store
    participant NE as NVIDIA Embeddings
    participant NL as NVIDIA LLM
    participant SV as Similarity Visualizer
    
    U->>UI: Launch Application
    UI->>VS: Check for existing FAISS DB
    
    alt FAISS DB exists
        VS->>UI: Load existing vectorstore
        UI->>U: Ready for queries
    else No FAISS DB
        UI->>U: Show PDF files found
        U->>UI: Click "Rebuild DB"
        UI->>NE: Process PDF documents
        NE->>VS: Create embeddings
        VS->>VS: Save to disk
        UI->>U: Vectorstore created
    end
    
    U->>UI: Submit question
    UI->>NE: Generate query embedding
    NE->>VS: Retrieve similar contexts
    VS->>NL: Send context + question
    NL->>UI: Generate answer
    UI->>SV: Create similarity analysis
    SV->>UI: Display visualization
    UI->>U: Show answer + analysis
```

## Key Features

### 🚀 **Intelligent Document Processing**
- **Automated PDF Discovery**: Scans data directory for PDF files
- **Recursive Text Splitting**: Optimizes document chunking (1000 chars, 200 overlap)
- **Persistent Vector Storage**: FAISS database with disk persistence
- **Smart Initialization**: Auto-loads existing vectorstore on startup

### 🧠 **Advanced AI Integration**
- **NVIDIA AI Endpoints**: Leverages state-of-the-art embeddings and LLM
- **Multilingual Support**: Automatically detects and responds in user's language
- **Context-Aware Responses**: Retrieval-augmented generation for accuracy
- **Real-time Processing**: Efficient query processing with performance metrics

### 📊 **Similarity Analysis & Visualization**
- **Cosine Similarity Computation**: Measures question-context-answer relationships
- **Interactive Charts**: Visual representation of retrieval effectiveness
- **Top-5 Context Analysis**: Evaluates most relevant document segments
- **Performance Insights**: Quantitative assessment of RAG system quality

### 🎨 **User Experience**
- **Streamlit Interface**: Clean, responsive web application
- **Real-time Feedback**: Loading indicators and status messages
- **Expandable Sections**: Organized information display
- **Error Handling**: Robust exception management with user-friendly messages

## Technical Implementation

### Core Components

#### 1. **SimilarityVisualizer Class**
```python
class SimilarityVisualizer:
    """Minimalist class to visualize similarity distances between question, contexts, and answer"""
```
- Computes cosine similarities between embeddings
- Generates matplotlib visualizations
- Provides quantitative RAG performance metrics

#### 2. **Vector Store Management**
- **Creation**: `create_and_save_vectorstore()` - Processes PDFs and saves FAISS DB
- **Loading**: `load_vectorstore()` - Retrieves existing vectorstore from disk
- **Validation**: Comprehensive error checking and user feedback

#### 3. **Document Processing Pipeline**
1. **PDF Discovery**: Scans data folder for PDF files
2. **Document Loading**: PyPDFDirectoryLoader for batch processing
3. **Text Segmentation**: RecursiveCharacterTextSplitter for optimal chunks
4. **Embedding Generation**: NVIDIA embeddings for semantic representation
5. **Vector Storage**: FAISS indexing with persistence

## Installation & Setup

### Prerequisites
- Python 3.10 or 3.11
- NVIDIA API Key
- CUDA-compatible GPU (recommended)

### Environment Configuration

1. **Clone Repository**
```bash
git clone <repository-url>
cd 12.rag_qna_nvidia
```

2. **Install Dependencies**
```bash
uv sync
```

3. **Environment Variables**
Create a `.env` file:
```env
NVIDIA_API_KEY=your_nvidia_api_key_here
OPENAI_API_KEY=your_openai_api_key_here  # Optional
```

4. **Document Preparation**
Place PDF documents in the `data/` directory:
```
data/
├── document1.pdf
├── document2.pdf
└── ...
```

## Usage Instructions

### 1. **Application Launch**
```bash
streamlit run app.py
```

### 2. **Initial Setup**
- Application automatically scans for PDF files in `data/` folder
- If no vectorstore exists, click "🔄 Rebuild DB" to process documents
- System creates and saves FAISS database for future use

### 3. **Query Processing**
- Enter questions in natural language
- System retrieves relevant contexts and generates answers
- View similarity analysis to understand retrieval quality

### 4. **Results Interpretation**
- **Answer Section**: AI-generated response based on document context
- **Source Documents**: Retrieved text segments used for answer generation
- **Similarity Analysis**: Visual representation of context relevance

## Performance Metrics

The system provides several performance indicators:

- **Processing Time**: Query response latency
- **Similarity Scores**: Cosine similarity between query and contexts (0-1 scale)
- **Context Relevance**: Visual assessment of retrieval quality
- **Document Coverage**: Number of processed documents and text chunks

## Technical Specifications

### Dependencies
- **Core Framework**: Streamlit 1.46.0+
- **AI/ML**: LangChain 0.3.26+, NVIDIA AI Endpoints 0.3.17+
- **Vector Storage**: FAISS-CPU 1.11.0+
- **Visualization**: Matplotlib 3.10.3+, Scikit-learn 1.7.0+
- **Document Processing**: PyPDF 5.7.0+, Unstructured 0.18.5+

### System Requirements
- **Memory**: 8GB RAM minimum (16GB recommended)
- **Storage**: 2GB for dependencies, additional space for document vectorstore
- **GPU**: CUDA-compatible GPU for optimal performance (CPU fallback available)

## File Structure

```
12.rag_qna_nvidia/
├── app.py                 # Main Streamlit application
├── data/                  # PDF document storage
│   ├── faiss_db/         # Persistent vector database
│   └── *.pdf             # Source documents
├── image/                # Application screenshots and diagrams
├── pyproject.toml        # Project configuration and dependencies
├── README.md             # This documentation
└── .env                  # Environment variables (create manually)
```

## Troubleshooting

### Common Issues

1. **Missing API Keys**
   - Ensure `.env` file contains valid NVIDIA_API_KEY
   - Verify API key permissions and quotas

2. **Document Processing Errors**
   - Check PDF file integrity and readability
   - Ensure sufficient disk space for vectorstore creation

3. **Memory Issues**
   - Reduce document batch size for large collections
   - Consider using CPU-only mode for resource-constrained environments

4. **Similarity Visualization Errors**
   - Verify matplotlib backend compatibility
   - Check embedding dimension consistency

## Contributing

This project follows academic software development standards:

1. **Code Quality**: Maintain clean, documented, and tested code
2. **Documentation**: Update README for significant changes
3. **Performance**: Optimize for both accuracy and efficiency
4. **Compatibility**: Ensure cross-platform functionality

## License

This project is developed for educational and research purposes. Please refer to individual dependency licenses for commercial usage restrictions.

## Acknowledgments

- **NVIDIA AI Endpoints**: Advanced embedding and language model capabilities
- **LangChain Framework**: Comprehensive RAG implementation tools
- **FAISS**: Efficient vector similarity search and clustering
- **Streamlit**: Rapid web application development framework

---

*For technical support or feature requests, please refer to the project documentation or contact the development team.*
