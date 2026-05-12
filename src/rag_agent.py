import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = BASE_DIR / "index" / "chroma_db"
COLLECTION_NAME = "research_resources"


class SimpleRAGAgent:
    def __init__(self):
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        self.chroma_client = chromadb.PersistentClient(path=str(INDEX_DIR))
        self.collection = self.chroma_client.get_collection(COLLECTION_NAME)

        self.llm_client = OpenAI(
            base_url="http://127.0.0.1:8000/v1",
            api_key="not-needed",
        )

    def retrieve(self, query, top_k=4):
        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True
        ).tolist()[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []

        for i, doc_id in enumerate(results["ids"][0]):
            retrieved.append({
                "id": doc_id,
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })

        return retrieved

    def build_prompt(self, user_query, retrieved_docs):
        context_blocks = []

        for i, item in enumerate(retrieved_docs, start=1):
            metadata = item["metadata"]

            block = f"""
Candidate {i}
ID: {item["id"]}
Title: {metadata.get("title")}
Type: {metadata.get("type")}
Task: {metadata.get("task")}
Domain: {metadata.get("domain")}
Modality: {metadata.get("modality")}
Framework: {metadata.get("framework")}
Repo URL: {metadata.get("repo_url")}
Has requirements: {metadata.get("has_requirements")}
Has weights: {metadata.get("has_weights")}
Verified status: {metadata.get("verified_status")}
Summary: {metadata.get("summary")}
""".strip()

            context_blocks.append(block)

        context = "\n\n---\n\n".join(context_blocks)

        prompt = f"""
You are a RAG-based research resource selection agent.

The user wants help finding the most relevant repository, model, or paper for a machine learning task.

User query:
{user_query}

Retrieved candidates:
{context}

Your job:
1. Understand the user task.
2. Compare the retrieved candidates.
3. Pick the best candidate.
4. Explain why it is the best.
5. Mention any limitations.
6. Return a structured recommendation.

Return your answer in this format:

Task Understanding:
...

Best Candidate:
...

Why this candidate:
...

Other possible candidates:
...

Next step for planner:
...
""".strip()

        return prompt

    def ask_llm(self, prompt):
        response = self.llm_client.chat.completions.create(
            model="local-model",
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful agent that selects ML repositories and papers based on retrieved context."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=600,
            temperature=0.2,
        )

        return response.choices[0].message.content

    def run(self, user_query):
        retrieved = self.retrieve(user_query)

        print("\nRetrieved candidates:")
        for item in retrieved:
            print(f"- {item['metadata'].get('title')} | score distance: {item['distance']:.4f}")

        prompt = self.build_prompt(user_query, retrieved)
        answer = self.ask_llm(prompt)

        return answer


if __name__ == "__main__":
    agent = SimpleRAGAgent()

    while True:
        query = input("\nUser task: ").strip()

        if query.lower() in ["exit", "quit"]:
            break

        answer = agent.run(query)

        print("\nRAG Agent Answer:\n")
        print(answer)