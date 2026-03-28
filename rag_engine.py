import os
import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnablePassthrough
# from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

class RAGManager:
    def __init__(self):
        self.hf_token = os.getenv("HUGGINGFACE_API_KEY")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="nomic-ai/nomic-embed-text-v1.5", 
            model_kwargs={"device": "cpu","trust_remote_code": True}, 
            encode_kwargs={"normalize_embeddings": True}
        )
        self.vectorstore = None
        self.llm = self._initialize_llm()

    def _initialize_llm(self):
        model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, token=self.hf_token, device_map="cpu",trust_remote_code=True,dtype=torch.float32,low_cpu_mem_usage=True
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=self.hf_token)
        pipe = pipeline(
            model=model, tokenizer=tokenizer, task="text-generation", 
            max_new_tokens=150, temperature=0.1, top_p=0.9
        )
        return HuggingFacePipeline(pipeline=pipe)

    def process_source(self, source_type, path_or_url):
        if source_type == "PDF":
            loader = PyPDFLoader(path_or_url)
        elif source_type == "Website":
            loader = WebBaseLoader(
            path_or_url,
            requests_kwargs={"verify": False}
        )
        
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.vectorstore.save_local("faiss_index")
        return len(chunks)

    def get_response(self, question):
        if self.vectorstore is None:
    
            if os.path.exists("faiss_index"):
                try:
                    self.vectorstore = FAISS.load_local(
                        "faiss_index", 
                        self.embeddings, 
                        allow_dangerous_deserialization=True
                    )
                except Exception as e:
                    return f"System: Error loading index: {str(e)}"
            else:
                return "System: Knowledge base is empty. Please upload a source first."
              
          
        try:
            
        
            docs = self.vectorstore.similarity_search(question, k=3)
            context = "\n".join([d.page_content for d in docs])
            # MAX_CONTEXT_CHARS = 800
            # context = context[:MAX_CONTEXT_CHARS]
            if not context.strip():
                return "The provided document does not contain information to answer this question."
            template = f"""<|im_start|>system
    You are a technical and Professional extraction assistant.
    Your goal is to provide a minimalist, fact-based answer from the provided CONTEXT.
    Your sole purpose is to answer the user's question based ONLY on the provided CONTEXT.
    You are a helpful AI assistant that helps people find exact information.
    CONSTRAINTS:
    - Use *only* the retrieved context.
    - Answer in 1-3 direct sentences.
    - Be accurate and concise.
    - Use a bulleted list ONLY if specifically asked for "types" or "steps".
    - Provide only the direct answer.
    - Do not include introductions (e.g., "Based on the document...") or concluding summaries.
    - Avoid small talk, intros, or summaries.
    - If the answer is NOT in the context, state clearly: "The provided document does not contain information to answer this question."
    - answer must be accurate and precise. No small talk please:.
    CONTEXT: 
    {context}<|im_end|>
    <|im_start|>user
    {question}<|im_end|>
    <|im_start|>assistant
    """
  

            raw_response = self.llm.invoke(template)
            if "<|im_start|>assistant" in raw_response:
                response = raw_response.split("<|im_start|>assistant")[-1].strip()
            else:
                response = raw_response.strip()
            final_response = response.replace("<|im_end|>", "").strip()
            return final_response if final_response else "The model was unable to generate an answer. Please ensure the document contains the relevant info."
        except Exception as e:
            print(f"Error in get_response: {e}")
            return "System: An error occurred while generating the response."
        
        # prompt = ChatPromptTemplate.from_template(template)
        # chain = (
        #     {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)), 
        #      "question": RunnablePassthrough()}
        #     | prompt | self.llm | StrOutputParser()
        # )
        
        # response = chain.invoke(question)
        # return response.split("ANSWER:")[-1].strip()
    
# if __name__ == "__main__":

#     manager = RAGManager()
#     print("Testing PDF Ingestion...")
 
    
#     print("Testing Website Ingestion...")
#     manager.process_source("Website", "https://example.com")
    
#     query = "What is Name of Student?"
#     print(f"Query: {query}")
#     print(f"Response: {manager.get_response(query)}")