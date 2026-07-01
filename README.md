# Minikube RAG AI Lab

A local Retrieval-Augmented Generation chatbot running on Kubernetes using **Minikube**, **Ollama**, **LangChain**, **FastAPI**, and **ChromaDB**.

This project demonstrates how to run a small AI application locally without using paid API keys.

## Architecture

```text
Browser UI
   ↓
FastAPI + LangChain
   ↓
ChromaDB Retriever
   ↓
Ollama Embeddings: nomic-embed-text
   ↓
Ollama Chat Model: qwen2.5:0.5b

Features
Local AI chatbot running inside Kubernetes
Browser-based chat UI
Normal chat mode
RAG mode using uploaded documents
Ollama model serving inside Minikube
ChromaDB vector store with persistent volume
LangChain-based retrieval and generation pipeline
No external LLM API key required
Tech Stack
Kubernetes
Minikube
Ollama
LangChain
FastAPI
ChromaDB
Docker
Python
Project Structure
minikube-rag-ai-lab/
├── app/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
├── k8s/
│   ├── namespace.yaml
│   ├── ollama.yaml
│   └── langchain-api.yaml
├── samples/
│   └── latest-info.txt
├── screenshots/
│   └── .gitkeep
├── .gitignore
└── README.md
Prerequisites

Install:

Docker
Minikube
kubectl

Recommended Minikube resources:

minikube start --driver=docker --memory=8192 --cpus=4 --disk-size=30g
Setup
1. Clone the repository
git clone https://github.com/YOUR_USERNAME/minikube-rag-ai-lab.git
cd minikube-rag-ai-lab
2. Create namespace
kubectl apply -f k8s/namespace.yaml
3. Deploy Ollama
kubectl apply -f k8s/ollama.yaml
kubectl rollout status deployment/ollama -n ai-lab
4. Pull models
kubectl exec -n ai-lab deploy/ollama -- ollama pull qwen2.5:0.5b
kubectl exec -n ai-lab deploy/ollama -- ollama pull nomic-embed-text

Test the chat model:

kubectl exec -n ai-lab deploy/ollama -- ollama run qwen2.5:0.5b "hello"
5. Build FastAPI image inside Minikube
eval $(minikube docker-env)
docker build -t langchain-ollama-api:latest ./app
6. Deploy LangChain API
kubectl apply -f k8s/langchain-api.yaml
kubectl rollout status deployment/langchain-api -n ai-lab
7. Open browser UI
kubectl port-forward -n ai-lab svc/langchain-api 8000:8000

Open:

http://localhost:8000
How to Test RAG
Open the browser UI.
Upload samples/latest-info.txt.
Select RAG mode.
Ask:
What is the RAG flow in this lab?
Ask:
Which model is used for embeddings?

The answer should be generated from the uploaded document.

API Endpoints
Health/UI
GET /
Normal Chat
POST /chat

Example:

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain Kubernetes pods simply"}'
Ingest Document
POST /ingest

Example:

curl -X POST http://localhost:8000/ingest \
  -F "file=@samples/latest-info.txt"
RAG Chat
POST /rag

Example:

curl -X POST http://localhost:8000/rag \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the RAG flow?"}'
Useful Kubernetes Commands

Check pods:

kubectl get pods -n ai-lab

Check services:

kubectl get svc -n ai-lab

Check Ollama logs:

kubectl logs -n ai-lab deploy/ollama --tail=100

Check API logs:

kubectl logs -n ai-lab deploy/langchain-api --tail=100

Restart API:

kubectl rollout restart deployment/langchain-api -n ai-lab

Delete the lab:

kubectl delete namespace ai-lab
