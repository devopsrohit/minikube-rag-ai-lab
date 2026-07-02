from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
import os
import uuid


OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://ollama.ai-lab.svc.cluster.local:11434"
)

CHROMA_DIR = os.getenv("CHROMA_DIR", "/app/chroma_db")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:0.5b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

app = FastAPI(
    title="Minikube RAG AI Lab",
    description="Local RAG chatbot using Minikube, Ollama, LangChain, FastAPI, and ChromaDB",
    version="1.0.0",
)

llm = ChatOllama(
    model=CHAT_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.2,
)

embeddings = OllamaEmbeddings(
    model=EMBED_MODEL,
    base_url=OLLAMA_BASE_URL,
)

vectorstore = Chroma(
    collection_name="ai_lab_docs",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
)


class ChatRequest(BaseModel):
    message: str


class RagRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Minikube RAG AI Lab</title>
    <style>
        :root {
            --bg: #f4f6fb;
            --panel: #ffffff;
            --border: #d9dee8;
            --text: #1f2937;
            --muted: #6b7280;
            --primary: #2563eb;
            --primary-dark: #1d4ed8;
            --success: #15803d;
            --danger: #dc2626;
            --user-bg: #e8f1ff;
            --bot-bg: #f3f4f6;
            --rag-bg: #ecfdf5;
        }

        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: Inter, Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
        }

        .layout {
            display: grid;
            grid-template-columns: 320px 1fr;
            min-height: 100vh;
        }

        .sidebar {
            background: #111827;
            color: white;
            padding: 28px 24px;
        }

        .sidebar h1 {
            font-size: 24px;
            margin: 0 0 8px;
        }

        .sidebar p {
            color: #cbd5e1;
            line-height: 1.5;
            font-size: 14px;
        }

        .badge {
            display: inline-block;
            padding: 6px 10px;
            background: #1f2937;
            border: 1px solid #374151;
            border-radius: 999px;
            font-size: 12px;
            margin: 6px 6px 0 0;
            color: #e5e7eb;
        }

        .main {
            padding: 32px;
        }

        .topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            margin-bottom: 24px;
        }

        .topbar h2 {
            margin: 0;
            font-size: 26px;
        }

        .status-pill {
            background: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
            padding: 8px 12px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 600;
        }

        .grid {
            display: grid;
            grid-template-columns: 380px 1fr;
            gap: 24px;
            align-items: start;
        }

        .card {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 22px;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.05);
        }

        .card h3 {
            margin: 0 0 8px;
            font-size: 18px;
        }

        .hint {
            color: var(--muted);
            font-size: 14px;
            line-height: 1.5;
            margin: 0 0 16px;
        }

        .field {
            margin-bottom: 16px;
        }

        .field label {
            display: block;
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 8px;
            color: #374151;
        }

        input[type="file"],
        textarea,
        select {
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: white;
            padding: 12px;
            font-size: 14px;
            outline: none;
        }

        textarea {
            min-height: 90px;
            resize: vertical;
            line-height: 1.5;
        }

        input[type="file"]:focus,
        textarea:focus,
        select:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
        }

        .button {
            border: none;
            background: var(--primary);
            color: white;
            border-radius: 12px;
            padding: 12px 16px;
            font-size: 14px;
            font-weight: 700;
            cursor: pointer;
            width: 100%;
        }

        .button:hover {
            background: var(--primary-dark);
        }

        .button.secondary {
            background: #111827;
        }

        .button.secondary:hover {
            background: #374151;
        }

        .button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }

        .upload-status {
            margin-top: 12px;
            font-size: 14px;
            line-height: 1.4;
        }

        .upload-status.ok {
            color: var(--success);
        }

        .upload-status.err {
            color: var(--danger);
        }

        .chat-card {
            padding: 0;
            overflow: hidden;
        }

        .chat-header {
            padding: 18px 22px;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
        }

        .chat-header h3 {
            margin: 0;
        }

        .chat-mode {
            font-size: 13px;
            color: var(--muted);
        }

        #chat {
            height: 520px;
            overflow-y: auto;
            padding: 22px;
            background:
                linear-gradient(rgba(255,255,255,0.92), rgba(255,255,255,0.92)),
                repeating-linear-gradient(
                    45deg,
                    #f8fafc,
                    #f8fafc 10px,
                    #f1f5f9 10px,
                    #f1f5f9 20px
                );
        }

        .empty-state {
            text-align: center;
            color: var(--muted);
            margin-top: 140px;
        }

        .empty-state strong {
            display: block;
            color: var(--text);
            margin-bottom: 8px;
            font-size: 18px;
        }

        .message-row {
            display: flex;
            margin-bottom: 16px;
        }

        .message-row.user-row {
            justify-content: flex-end;
        }

        .message-row.bot-row {
            justify-content: flex-start;
        }

        .bubble {
            max-width: 78%;
            padding: 14px 16px;
            border-radius: 16px;
            line-height: 1.55;
            font-size: 15px;
            white-space: pre-wrap;
            word-wrap: break-word;
            border: 1px solid var(--border);
        }

        .bubble.user {
            background: var(--user-bg);
            border-color: #bfdbfe;
            border-top-right-radius: 4px;
        }

        .bubble.bot {
            background: var(--bot-bg);
            border-top-left-radius: 4px;
        }

        .bubble.rag {
            background: var(--rag-bg);
            border-color: #bbf7d0;
            border-top-left-radius: 4px;
        }

        .bubble-title {
            font-size: 12px;
            font-weight: 800;
            color: var(--muted);
            margin-bottom: 6px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        .sources {
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px dashed #94a3b8;
            font-size: 13px;
            color: #475569;
        }

        .source-chip {
            display: inline-block;
            background: white;
            border: 1px solid #cbd5e1;
            border-radius: 999px;
            padding: 5px 9px;
            margin: 4px 4px 0 0;
        }

        .composer {
            border-top: 1px solid var(--border);
            padding: 18px 22px;
            background: white;
        }

        .composer-actions {
            display: grid;
            grid-template-columns: 1fr 160px;
            gap: 12px;
            margin-top: 12px;
        }

        .test-list {
            margin: 0;
            padding-left: 18px;
            color: var(--muted);
            font-size: 14px;
            line-height: 1.7;
        }

        .test-button {
            width: auto;
            margin: 6px 6px 0 0;
            padding: 8px 10px;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: white;
            cursor: pointer;
            font-size: 13px;
        }

        .test-button:hover {
            border-color: var(--primary);
            color: var(--primary);
        }

        @media (max-width: 1000px) {
            .layout {
                grid-template-columns: 1fr;
            }

            .grid {
                grid-template-columns: 1fr;
            }

            .sidebar {
                padding: 22px;
            }

            .main {
                padding: 22px;
            }

            .composer-actions {
                grid-template-columns: 1fr;
            }

            .bubble {
                max-width: 92%;
            }
        }
    </style>
</head>
<body>
    <div class="layout">
        <aside class="sidebar">
            <h1>AI Lab</h1>
            <p>
                A local Kubernetes RAG chatbot running with Minikube,
                Ollama, LangChain, FastAPI, and ChromaDB.
            </p>

            <div>
                <span class="badge">Minikube</span>
                <span class="badge">Ollama</span>
                <span class="badge">LangChain</span>
                <span class="badge">ChromaDB</span>
                <span class="badge">RAG</span>
            </div>

            <p style="margin-top: 24px;">
                <b>Chat model</b><br>
                qwen2.5:0.5b
            </p>

            <p>
                <b>Embedding model</b><br>
                nomic-embed-text
            </p>

            <p>
                <b>How to test</b><br>
                First upload a .txt or .md file, then ask a question using RAG mode.
            </p>
        </aside>

        <main class="main">
            <div class="topbar">
                <div>
                    <h2>RAG Chatbot Dashboard</h2>
                    <p class="hint" style="margin: 6px 0 0;">
                        Upload latest information, index it, and ask grounded questions.
                    </p>
                </div>
                <div class="status-pill">● Running locally</div>
            </div>

            <div class="grid">
                <section>
                    <div class="card">
                        <h3>1. Add knowledge</h3>
                        <p class="hint">
                            Upload a text file containing latest information.
                            The app will split it into chunks, create embeddings,
                            and store it in ChromaDB.
                        </p>

                        <div class="field">
                            <label for="fileInput">Knowledge file</label>
                            <input type="file" id="fileInput" accept=".txt,.md">
                        </div>

                        <button class="button" onclick="uploadFile()" id="uploadBtn">
                            Upload and index
                        </button>

                        <div id="uploadStatus" class="upload-status"></div>
                    </div>

                    <div class="card" style="margin-top: 20px;">
                        <h3>2. Test prompts</h3>
                        <p class="hint">
                            Click one to fill the message box.
                        </p>

                        <button class="test-button" onclick="fillPrompt('What is the RAG flow in this lab?')">
                            RAG flow
                        </button>
                        <button class="test-button" onclick="fillPrompt('Which model is used for chat?')">
                            Chat model
                        </button>
                        <button class="test-button" onclick="fillPrompt('Which model is used for embeddings?')">
                            Embedding model
                        </button>
                        <button class="test-button" onclick="fillPrompt('Which vector database is used?')">
                            Vector DB
                        </button>
                        <button class="test-button" onclick="fillPrompt('Explain this project in 5 bullet points.')">
                            Project summary
                        </button>

                        <hr style="border: none; border-top: 1px solid var(--border); margin: 18px 0;">

                        <h3>Checklist</h3>
                        <ul class="test-list">
                            <li>Ollama pod is running</li>
                            <li>qwen2.5:0.5b model is pulled</li>
                            <li>nomic-embed-text model is pulled</li>
                            <li>Text file is uploaded</li>
                            <li>Ask using RAG mode</li>
                        </ul>
                    </div>
                </section>

                <section class="card chat-card">
                    <div class="chat-header">
                        <div>
                            <h3>Chat</h3>
                            <div class="chat-mode">
                                Choose RAG for uploaded knowledge, or Normal Chat for general model response.
                            </div>
                        </div>

                        <select id="mode" style="max-width: 170px;">
                            <option value="rag">RAG mode</option>
                            <option value="chat">Normal chat</option>
                        </select>
                    </div>

                    <div id="chat">
                        <div class="empty-state" id="emptyState">
                            <strong>No messages yet</strong>
                            Upload a knowledge file and ask your first RAG question.
                        </div>
                    </div>

                    <div class="composer">
                        <div class="field" style="margin-bottom: 0;">
                            <label for="message">Your question</label>
                            <textarea id="message" placeholder="Example: What is the RAG flow in this lab?"></textarea>
                        </div>

                        <div class="composer-actions">
                            <button class="button secondary" onclick="clearChat()">
                                Clear chat
                            </button>
                            <button class="button" onclick="sendMessage()" id="sendBtn">
                                Send
                            </button>
                        </div>
                    </div>
                </section>
            </div>
        </main>
    </div>

    <script>
        function escapeHtml(text) {
            const div = document.createElement("div");
            div.innerText = text;
            return div.innerHTML;
        }

        function removeEmptyState() {
            const empty = document.getElementById("emptyState");
            if (empty) {
                empty.remove();
            }
        }

        function addMessage(role, text, type = "bot", sources = []) {
            removeEmptyState();

            const chat = document.getElementById("chat");
            const row = document.createElement("div");
            row.className = role === "user" ? "message-row user-row" : "message-row bot-row";

            const bubble = document.createElement("div");
            bubble.className = `bubble ${type}`;

            const title = document.createElement("div");
            title.className = "bubble-title";
            title.innerText = role === "user" ? "You" : type === "rag" ? "RAG Bot" : "Normal Bot";

            const body = document.createElement("div");
            body.innerHTML = escapeHtml(text);

            bubble.appendChild(title);
            bubble.appendChild(body);

            if (sources && sources.length > 0) {
                const sourcesDiv = document.createElement("div");
                sourcesDiv.className = "sources";
                sourcesDiv.innerHTML = "<b>Sources</b><br>";

                sources.forEach(src => {
                    const chip = document.createElement("span");
                    chip.className = "source-chip";
                    chip.innerText = src;
                    sourcesDiv.appendChild(chip);
                });

                bubble.appendChild(sourcesDiv);
            }

            row.appendChild(bubble);
            chat.appendChild(row);
            chat.scrollTop = chat.scrollHeight;

            return body;
        }

        function fillPrompt(text) {
            document.getElementById("message").value = text;
            document.getElementById("message").focus();
        }

        function clearChat() {
            const chat = document.getElementById("chat");
            chat.innerHTML = `
                <div class="empty-state" id="emptyState">
                    <strong>No messages yet</strong>
                    Upload a knowledge file and ask your first RAG question.
                </div>
            `;
        }

        async function uploadFile() {
            const fileInput = document.getElementById("fileInput");
            const status = document.getElementById("uploadStatus");
            const uploadBtn = document.getElementById("uploadBtn");

            status.className = "upload-status";
            status.innerText = "";

            if (!fileInput.files.length) {
                status.className = "upload-status err";
                status.innerText = "Please select a .txt or .md file first.";
                return;
            }

            const formData = new FormData();
            formData.append("file", fileInput.files[0]);

            uploadBtn.disabled = true;
            uploadBtn.innerText = "Indexing...";

            try {
                const response = await fetch("/ingest", {
                    method: "POST",
                    body: formData
                });

                if (!response.ok) {
                    throw new Error("Upload failed");
                }

                const data = await response.json();

                status.className = "upload-status ok";
                status.innerText = `Indexed ${data.chunks_added} chunks from ${data.filename}.`;
            } catch (err) {
                status.className = "upload-status err";
                status.innerText = "Upload failed. Check FastAPI and Ollama logs.";
            } finally {
                uploadBtn.disabled = false;
                uploadBtn.innerText = "Upload and index";
            }
        }

        async function sendMessage() {
            const input = document.getElementById("message");
            const mode = document.getElementById("mode").value;
            const sendBtn = document.getElementById("sendBtn");
            const message = input.value.trim();

            if (!message) return;

            addMessage("user", message, "user");
            input.value = "";

            sendBtn.disabled = true;
            sendBtn.innerText = "Thinking...";

            const pendingBody = addMessage(
                "bot",
                "Thinking...",
                mode === "rag" ? "rag" : "bot"
            );

            try {
                const endpoint = mode === "rag" ? "/rag" : "/chat";
                const payload = mode === "rag"
                    ? { question: message }
                    : { message: message };

                const response = await fetch(endpoint, {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                if (!response.ok) {
                    throw new Error("API request failed");
                }

                const data = await response.json();

                pendingBody.innerHTML = escapeHtml(data.answer || "No answer returned.");

                if (mode === "rag" && data.sources && data.sources.length > 0) {
                    const bubble = pendingBody.parentElement;

                    const sourcesDiv = document.createElement("div");
                    sourcesDiv.className = "sources";
                    sourcesDiv.innerHTML = "<b>Sources</b><br>";

                    data.sources.forEach(src => {
                        const chip = document.createElement("span");
                        chip.className = "source-chip";
                        chip.innerText = src;
                        sourcesDiv.appendChild(chip);
                    });

                    bubble.appendChild(sourcesDiv);
                }
            } catch (err) {
                pendingBody.innerHTML = "Error calling API. Check deployment logs.";
            } finally {
                sendBtn.disabled = false;
                sendBtn.innerText = "Send";
            }
        }

        document.getElementById("message").addEventListener("keydown", function(event) {
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                sendMessage();
            }
        });
    </script>
</body>
</html>
"""


@app.get("/health")
def health():
    return {
        "status": "running",
        "chat_model": CHAT_MODEL,
        "embedding_model": EMBED_MODEL,
        "ollama_base_url": OLLAMA_BASE_URL,
        "chroma_dir": CHROMA_DIR,
    }


@app.post("/chat")
def chat(req: ChatRequest):
    response = llm.invoke(req.message)
    return {
        "question": req.message,
        "answer": response.content,
    }


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    filename = file.filename or "uploaded-file"

    if not filename.endswith((".txt", ".md")):
        return {
            "filename": filename,
            "chunks_added": 0,
            "message": "Only .txt and .md files are supported in this lab version.",
        }

    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8", errors="ignore").strip()

    if not text:
        return {
            "filename": filename,
            "chunks_added": 0,
            "message": "Uploaded file is empty.",
        }

    docs = [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "doc_id": str(uuid.uuid4()),
            },
        )
    ]

    chunks = splitter.split_documents(docs)
    vectorstore.add_documents(chunks)

    return {
        "filename": filename,
        "chunks_added": len(chunks),
        "message": "File indexed successfully.",
    }


@app.post("/rag")
def rag(req: RagRequest):
    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 4,
        }
    )

    docs = retriever.invoke(req.question)

    if not docs:
        return {
            "question": req.question,
            "answer": "I do not know from the uploaded information.",
            "sources": [],
        }

    context = "\n\n".join(
        [
            f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
            for doc in docs
        ]
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful AI assistant.

Answer the question using only the context below.
If the context does not contain the answer, say:
"I do not know from the uploaded information."

Keep the answer clear, concise, and well formatted.

Context:
{context}

Question:
{question}
"""
    )

    chain = prompt | llm
    response = chain.invoke(
        {
            "context": context,
            "question": req.question,
        }
    )

    sources = list(
        {
            doc.metadata.get("source", "unknown")
            for doc in docs
        }
    )

    return {
        "question": req.question,
        "answer": response.content,
        "sources": sources,
    }
