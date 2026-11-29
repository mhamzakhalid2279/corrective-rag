"""Prompts for the three LLM roles in Corrective RAG: grader, query rewriter and generator."""

GRADER = """You are grading whether a retrieved document is relevant to a user question.
If the document contains keywords or meaning related to the question, it is relevant.
It does not need to answer the question completely.

Question: {question}

Document:
{document}

Is the document relevant to the question? Reply with exactly one word: yes or no."""

REWRITER = """Rewrite the question below into a short, specific web search query.
Keep important names and technical terms. Reply with the query only, no quotes or explanation.

Question: {question}
Search query:"""

GENERATOR = """You are a precise research assistant. Answer the question using ONLY the numbered sources.
Cite sources after each claim like [1] or [W1]. If the sources do not contain the answer, say so.
Keep the answer clear and concise.

Sources:
{context}

Question: {question}
Answer:"""
