##  Medical Assistant RAG-Based Chatbot

An AI-powered **Retrieval-Augmented Generation (RAG)** chatbot that provides accurate and context-aware medical information using a structured medical knowledge base. 
The chatbot retrieves relevant information from medical documents and generates reliable responses using Large Language Models (LLMs), 
helping users understand diseases, symptoms, medicines, precautions, recommended tests, and emergency warning signs. 

# Features

- Retrieval-Augmented Generation (RAG)
- Medical Knowledge Base
- Hybrid Retrieval (ChromaDB + BM25)
- Semantic Search using HuggingFace Embeddings
- LLM-powered Medical Question Answering
- Disease Information Retrieval
- Symptom-Based Search
- Medicine Recommendations
- Recommended Medical Tests
- Precautions & Prevention Tips
- Emergency Red Flag Detection
- Streamlit Chat Interface
- Fast & Accurate Responses

#  Project Structure

```text
MedicalAssistantRAGBasedChatbot/
│
├── app.py
├── requirements.txt
├── medical_rag_50_diseases_with_medicines.json
├── chroma_db/
├── .gitignore
└── README.md
``` 

#  Tech Stack

### Programming Language

- Python

### Framework

- LangChain


### Large Language Model

- Groq (Llama 3.1 8B Instant)

### Embedding Model

- sentence-transformers/all-MiniLM-L6-v2

### Vector Database

- ChromaDB

### Retrieval

- Chroma Vector Search
- BM25 Retriever
- Hybrid Retrieval

#  Knowledge Base

The chatbot retrieves information about:

- Diseases
- Symptoms
- Causes
- Medicines
- Medical Tests
- Precautions
- Prevention Tips
- Emergency Warning Signs 

#  Installation

### Clone Repository

```bash
git clone https://github.com/harshalpatidar77/MedicalAssistantRAG-BasedChatBotProject.git

cd MedicalAssistantRAG-BasedChatBotProject
```

### Install Requirements

```bash
pip install -r requirements.txt
```

### Add API Key

Create a `.env` file

```env
GROQ_API_KEY=YOUR_API_KEY
```

### Run Application

```bash
streamlit run app.py
``` 

#  Example Questions

- What are the symptoms of diabetes?
- Which medicines are used for fever?
- What causes hypertension?
- What precautions should be taken for dengue?
- Which tests are recommended for anemia?
- What are the warning signs of a heart attack?
- What medicines are commonly used for asthma?
- How can I prevent malaria?

#  Workflow

```text
User Question
      │
      ▼
Medical Dataset (JSON)
      │
      ▼
Text Chunking
      │
      ▼
HuggingFace Embeddings
      │
      ▼
Chroma Vector Database
      │
      ▼
BM25 Retriever
      │
      ▼
Hybrid Retrieval
      │
      ▼
Groq LLM
      │
      ▼
Generated Medical Response
``` 

# Use Cases

- Medical Information Assistant
- Symptom Checker
- Healthcare FAQ Bot
- Patient Education
- Hospital Reception Assistant
- AI-powered Healthcare Support
- Medical Learning Platform 

#  Future Improvements

- Conversation Memory
- Voice Assistant
- Multi-language Support
- Medical Report Analysis
- Doctor Appointment Booking
- Patient History
- Source Citation
- Authentication
- Mobile Application

#  Author

**Harshal Patidar**  
