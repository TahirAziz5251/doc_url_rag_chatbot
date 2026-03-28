# import streamlit as st
# import torch
# import os 
# import tempfile
# from dotenv import load_dotenv
# from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline,QuantoConfig
# from sqlalchemy import create_engine, text
# import pandas as pd
# from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
# from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, SQLDatabaseLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnablePassthrough
# from langchain_core.prompts import ChatPromptTemplate

# load_dotenv()
# hf_token = os.getenv("HUGGINGFACE_API_KEY")

# st.set_page_config(page_title=" Professional RAG Chatbot", page_icon=":robot_face:", layout="wide")
# st.title("🚀RAG Conversational AI Chatbot")

# @st.cache_resource
# def initialize_model():
#     embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5", model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})
#     q_config = QuantoConfig(weights="int4")

#     print("Embeddings model loaded.")
#     model_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
#     model = AutoModelForCausalLM.from_pretrained(model_id, token=hf_token, device_map="cpu",quantization_config=q_config,low_cpu_mem_usage=True)
#     tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
#     pipe = pipeline(model=model, tokenizer=tokenizer, task="text-generation", max_new_tokens=512, temperature=0.2, top_p=0.9, repetition_penalty=1.1)
#     llm = HuggingFacePipeline(pipeline=pipe)
#     return embeddings, llm
# embeddings, llm = initialize_model()
# print("Models loaded successfully.")


# def process_data(source_type, path_or_file):
#     tmp_path = None
#     try:
#         with st.status(f"Ingesting {source_type}...", expanded=True) as status:
#             loader = None
#             if source_type == "PDF":
#                 if isinstance(path_or_file, list):
#                     path_or_file = path_or_file[0]
#                 with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
#                     tmp_file.write(path_or_file.read())
#                     tmp_path = tmp_file.name
#                 st.write("📂Loading PDF Content...")
#                 loader = PyPDFLoader(tmp_path)
#                 st.session_state.processed_source = path_or_file.name
                  
#             elif source_type == "Website":
                
#                 st.write("🌐Fetching Website Content...")
#                 loader = WebBaseLoader(path_or_file)
#                 st.session_state.processed_source = path_or_file
          
            
#             else:
#                 st.error("Unsupported source type. Please provide a file path or a web URL.")
#                 return None
#             documents = loader.load()
#             if not documents:
#                 st.warning("No content found.")
#                 return None
            
#             st.write(f"✂️ Splitting {len(documents)} document(s) into chunks...")
#             text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
#             chunks = text_splitter.split_documents(documents)
#             if chunks:
#                 st.write(f"🧠 Indexing {len(chunks)} chunks into FAISS...")
#                 vectorstore = FAISS.from_documents(chunks, embeddings)
#                 st.session_state.vectorstore = vectorstore
#                 status.update(label="✅ RAG Engine Ready!", state="complete", expanded=False)
#                 st.toast(f"{source_type} integrated successfully!", icon="✅")
#                 st.toast("Database updated!", icon="📂")
#                 return vectorstore
#             else:
#                 st.warning("Text splitting failed to create chunks.")
#                 return None
        
#     except Exception as e:
#         st.error(f"Error processing {source_type}: {str(e)}")
#         return None
#     finally:
#         if tmp_path and os.path.exists(tmp_path):
#             try:
#                 os.remove(tmp_path)
#             except Exception:
#                 pass
# if "messages" not in st.session_state:
#     st.session_state.messages = []
# if "processed_source" not in st.session_state:
#     st.session_state.processed_source = None
# if "vectorstore" in st.session_state:
#     st.success("🟢 System: RAG Engine Ready(Source Loaded)", icon="✅")
# else:
#     st.warning("🟡 System: Awaiting Documents(PDF, Web)", icon="⚠️") 
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.markdown(message["content"])

# with st.sidebar:
#     st.sidebar.header("Data Source Configuration")
#     source_type = st.selectbox("Select Data Source Type", ("PDF", "Website"))
#     source_input = None
#     query_input = None

#     if source_type in "PDF":
#         source_input = st.file_uploader("Upload a Document", type=["pdf"],accept_multiple_files=True)
#     elif source_type == "Website":
#         source_input = st.text_input("Enter Website URL", placeholder="e.g.,  https://wikipedia.com")


#     if st.button("Process Data"):
#         if source_input:
#             with st.spinner(f"Processing {source_type}..."):
#                 st.session_state.vectorstore = process_data(source_type, source_input)
#                 if st.session_state.vectorstore:
#                     st.success("Data Ingested!")
#         else:
#             st.error("Please provide the required {source_type} input.")


# prompt = st.chat_input("Enter your question here...")
# if prompt:

#     st.chat_message("user").markdown(prompt)
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     if "vectorstore" in st.session_state and st.session_state.vectorstore is not None:
#         retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

#         prompt_template = ChatPromptTemplate.from_template("""SYSTEM: You are a technical and Professional extraction assistant.
#         Your goal is to provide a minimalist, fact-based answer from the provided CONTEXT.
#         Your sole purpose is to answer the user's question based ONLY on the provided CONTEXT.
#         You are a helpful AI assistant that helps people find exact information.
#         CONSTRAINTS:
#         - Use *only* the retrieved context.
#         - Answer in 1-3 direct sentences.
#         - Be accurate and concise.
#         - Use a bulleted list ONLY if specifically asked for "types" or "steps".
#         - Provide only the direct answer.
#         - Do not include introductions (e.g., "Based on the document...") or concluding summaries.
#         - Avoid small talk, intros, or summaries.
#         - If the answer is NOT in the context, state clearly: "The provided document does not contain information to answer this question."
#         - answer must be accurate and precise. No small talk please:
#         CONTEXT: {context}
#         Question: {user_prompt}
#         ANSWER:""")

#         chain = (
#             {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)), 
#             "user_prompt": RunnablePassthrough()}
#             | prompt_template
#             | llm
#             | StrOutputParser()
#         )

        
#         with st.chat_message("assistant"):
#             message_placeholder = st.empty()
#             full_response = ""
      
#                 # st.session_state.messages.append({"role": "assistant", "content": response})
#             try:   
#                 for chunk in chain.stream(prompt):
#                     full_response += chunk
#                     message_placeholder.markdown(full_response + "▌")
#                 clean_response = full_response.split("ANSWER:")[-1].strip() if "ANSWER:" in full_response else full_response.strip()
                
                
#                 if any(tag in clean_response for tag in ["SYSTEM:", "CONTEXT:", "Question:"]):
#                     clean_response = "The provided documents do not contain information to answer this accurately."
                
                
#                 message_placeholder.markdown(clean_response)
#                 st.session_state.messages.append({"role": "assistant", "content": clean_response})

#             except Exception as e:
#                 st.error(f"Error during generation: {str(e)}")

#     else:
#         st.warning("Please upload Data sources to enable the RAG engine.", icon="⚠️")
                



