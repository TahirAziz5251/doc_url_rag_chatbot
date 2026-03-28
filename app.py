import os
os.environ["USER_AGENT"] = "MyRAGChatbot/1.0"
from flask import Flask, render_template, request, jsonify
from rag_engine import RAGManager
from langchain_community.vectorstores import FAISS


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

rag = RAGManager()
rag.is_initialized = os.path.exists("rag_state.flag")
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/ingest', methods=['POST'])
def ingest():
    source_type = request.form.get('source_type')
    try:
        if source_type == "PDF":
            file = request.files['file']
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)
            chunk_count = rag.process_source("PDF", file_path)
        else:
            url = request.form.get('url')
            chunk_count = rag.process_source("Website", url)
            
        if chunk_count and chunk_count > 0:
            rag.is_initialized = True
            with open("rag_state.flag", "w") as f:
                f.write("ready")
        else:
            rag.is_initialized = False

        return jsonify({
            "status": "success",
            "chunks": chunk_count
        })

    except Exception as e:
        rag.is_initialized = False
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/status', methods=['GET'])
def get_status():
    try:
        if not getattr(rag, "is_initialized", False):
            return jsonify({"status": "EMPTY", "document": 0})

        num_docs = 0
        if rag.vectorstore is not None:
        
            num_docs = rag.vectorstore.index.ntotal 
        elif os.path.exists("faiss_index"):
   
            return jsonify({"status": "READY", "document": "Available"})

        return jsonify({
            "status": "READY" if num_docs > 0 else "EMPTY",
            "document": num_docs
        })
    except Exception as e:
        return jsonify({"status": "ERROR", "message": str(e)}), 500
    
@app.route('/reset', methods=['POST'])
def reset():
    try:
     
        if os.path.exists("faiss_index"):
            import shutil
            shutil.rmtree("faiss_index")

        for file in os.listdir(app.config['UPLOAD_FOLDER']):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file)
            os.remove(file_path)

        if os.path.exists("rag_state.flag"):
            os.remove("rag_state.flag")

        rag.is_initialized = False
        rag.vectorstore = None

        return jsonify({"status": "reset successful"})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    if not data or 'message' not in data:
        return jsonify({"reply": "System: No message received."}), 400
        
    user_msg = data.get('message')
    
    try:
        response = rag.get_response(user_msg)

        if not response or len(response.strip()) == 0:
            response = "The model was unable to generate an answer. Please ensure the document contains the relevant info."
            
        return jsonify({"reply": response})
    except Exception as e:
        print(f"Chat Route Error: {e}")
        return jsonify({"reply": "System: An error occurred during processing."}), 500

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=5001)