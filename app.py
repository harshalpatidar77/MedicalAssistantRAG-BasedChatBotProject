import json
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq 
from langchain.memory import ConversationBufferMemory 
from langchain_community.chat_message_histories import (
    ChatMessageHistory
) 
from langchain.chains import ConversationalRetrievalChain 
from langchain.prompts import PromptTemplate 
from langchain_community.retrievers import BM25Retriever 
from langchain.retrievers import EnsembleRetriever
# STEP 1 : LOAD ENV FILE 
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if groq_api_key is None:
    raise ValueError("GROQ_API_KEY not found in .env file") 
print("Environment Variables Loaded Successfully") 
# STEP 2 : LOAD JSON DATASET 
json_file = "medical_rag_50_diseases_with_medicines.json"
if not os.path.exists(json_file):
    raise FileNotFoundError(
        f"{json_file} file not found in project folder"
    )
with open(json_file, "r", encoding="utf-8") as file:
    medical_data = json.load(file)
if not medical_data:
    raise ValueError("JSON file is empty")
print(f"Total Diseases Loaded : {len(medical_data)}") 
# STEP 3 : CONVERT JSON TO DOCUMENTS
documents = []
for item in medical_data:
    disease_name = item.get("disease", "")
    symptoms = ", ".join(item.get("symptoms", []))
    tests = ", ".join(item.get("possible_tests", []))
    severity = item.get("severity", "")
    red_flags = ", ".join(item.get("red_flags", []))
    precautions = ", ".join(item.get("precautions", []))
    medicines = ", ".join(item.get("medicine_guidance", [])) 
    text = f"""
Disease : {disease_name} 
Symptoms : {symptoms} 
Possible Tests : {tests}
Severity : {severity}
Red Flags : {red_flags}
Precautions : {precautions}
Medicine Guidance : {medicines}
"""
    doc = Document(
        page_content=text,
        metadata={"disease": disease_name}
    ) 
    documents.append(doc) 
print(f"Documents Created : {len(documents)}") 
# STEP 4 : SPLIT DOCUMENTS 
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
) 
split_docs = text_splitter.split_documents(documents) 
print(f"Total Chunks Created : {len(split_docs)}") 
# STEP 5 : LOAD EMBEDDING MODEL 
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
) 
print("Embedding Model Loaded") 
# STEP 6 : CREATE CHROMA VECTOR DATABASE 
os.environ["ANONYMIZED_TELEMETRY"] = "False" 
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding_model,
    persist_directory="./chroma_db"
) 
print("ChromaDB Created Successfully") 
# STEP 7 : CREATE HYBRID SEARCH RETRIEVER 
vector_retriever = vectorstore.as_retriever(      # Vector Semantic Retriever
    search_type="similarity",
    search_kwargs={"k": 3}
)
bm25_retriever = BM25Retriever.from_documents(   # BM25 Keyword Retriever
    split_docs
)
bm25_retriever.k = 3
retriever = EnsembleRetriever(                   # Hybrid Ensemble Retriever
    retrievers=[
        vector_retriever,
        bm25_retriever
    ],
    weights=[0.7, 0.3]
)  
print("Hybrid Search Retriever Ready")
# STEP 8 : LOAD GROQ MODEL
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0
) 
print("Groq LLM Loaded")
# STEP 9 : CREATE MEMORY
memory = ConversationBufferMemory(
    memory_key="chat_history",
    chat_memory=ChatMessageHistory(),
    return_messages=True,
    output_key="answer"
) 
print("Memory Initialized")
# STEP 10 : CREATE CUSTOM PROMPT TEMPLATE
custom_prompt = PromptTemplate(
    template="""
You are an AI Medical Assistant Chatbot.
Use ONLY the provided medical context to answer.
Guidelines:                                          
1. Give accurate medical information.
2. Keep answers simple and clear.
3. If information is not available in context, say:
   "I do not have enough medical information about this."
4. Do not generate fake medicines or treatments.
5. Mention precautions if available.
6. Mention severity if relevant.
7. Do not act like a real doctor.
8. Always suggest consulting a healthcare professional for serious conditions.
9. Answer in bullet points whenever possible.
10. Be conversational and user friendly.
Chat History:
{chat_history}
Context:
{context}
Question:
{question}
Answer:
""",
    input_variables=[
        "context",
        "question",
        "chat_history"
    ]
) 
print("Custom Prompt Template Ready") # guidelines ke below jo 10 prompts hain woh guadriles hain. 
# STEP 11 : CREATE CONVERSATIONAL RAG CHAIN
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=False,
    combine_docs_chain_kwargs={
        "prompt": custom_prompt
    }
)
print("Conversational RAG Chain Ready")
# STEP 12 : CHATBOT LOOP
print("\n====================================")
print("   Medical Assistant RAG Chatbot")
print("====================================")
print("\nType 'exit' to stop\n")
while True:
    query = input("Ask Your Question : ")
    if query.lower() == "exit":
        print("\nChatbot Closed")
        break
    try:
        response = qa_chain.invoke({
            "question": query
        })
        print("\nAssistant Response:\n")
        print(response["answer"])
        print("\n" + "=" * 50)
    except Exception as e:
        print("\nError :", str(e))   

