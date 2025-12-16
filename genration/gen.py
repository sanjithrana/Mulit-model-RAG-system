# groq_llm.py
import os
from groq import Groq
from typing import List, Dict
from dotenv import load_dotenv
load_dotenv()

class GroqLLM:
    def __init__(self, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = model

    def generate_answer(self, question: str, retrieved_chunks: List[Dict]) -> str:
        # Format context with citations
        context_lines = []
        for i, chunk in enumerate(retrieved_chunks):
            prefix = f"[{chunk['type'].upper()} (p.{chunk['page']})]"
            context_lines.append(f"{prefix} {chunk['content']}")

        context = "\n\n".join(context_lines)

        prompt = f"""You are an expert analyst answering questions based strictly on the provided document excerpts.
Cite your sources using the tags like [TEXT (p.3)], [IMAGE (p.5)], etc.

Context:
{context}

Question: {question}

Answer (with citations):"""

        chat_completion = self.client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.model,
            temperature=0.1,
            max_tokens=500
        )
        return chat_completion.choices[0].message.content