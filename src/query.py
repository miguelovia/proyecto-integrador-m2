#!/usr/bin/env python3
"""
Pipeline de consultas RAG.

Uso:
  python src/query.py "¿Cuáles son los planes de precios?"
  python src/query.py            # modo interactivo
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = ROOT / "vector_db"

SYSTEM_PROMPT = (
    "Eres un asistente de soporte especializado en ProyectoHub. "
    "Responde de forma clara y precisa ÚNICAMENTE basándote en el contexto "
    "proporcionado. Si la información no está en el contexto, indica explícitamente "
    "que no cuentas con esa información en la documentación disponible. "
    "Responde siempre en español."
)


def load_vector_store() -> Chroma:
    if not VECTOR_DB_DIR.exists():
        raise FileNotFoundError(
            f"No se encontró el vector store en {VECTOR_DB_DIR}. "
            "Ejecuta primero: python src/build_index.py"
        )
    model_name = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    embeddings = OpenAIEmbeddings(model=model_name)
    return Chroma(
        persist_directory=str(VECTOR_DB_DIR),
        embedding_function=embeddings,
        collection_name="faq_proyectohub",
    )


def retrieve_chunks(vectorstore: Chroma, question: str, k: int = 3) -> list:
    """Búsqueda k-NN por similitud coseno en el espacio de embeddings."""
    return vectorstore.similarity_search(question, k=k)


def generate_answer(question: str, context_chunks: list) -> str:
    """Construye el prompt con el contexto recuperado y llama al LLM."""
    context = "\n\n---\n\n".join(doc.page_content for doc in context_chunks)
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=llm_model, temperature=0.2)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Contexto de la documentación:\n\n{context}\n\n"
                f"Pregunta del usuario: {question}"
            )
        ),
    ]
    response = llm.invoke(messages)
    return response.content


def query_rag(user_question: str, k: int = 3) -> dict:
    """Ejecuta el pipeline RAG completo y retorna el resultado como diccionario."""
    vectorstore = load_vector_store()

    relevant_chunks = retrieve_chunks(vectorstore, user_question, k=k)

    answer = generate_answer(user_question, relevant_chunks)

    return {
        "user_question": user_question,
        "system_answer": answer,
        "chunks_related": [
            {
                "chunk_id": i,
                "content": doc.page_content
            }
            for i, doc in enumerate(relevant_chunks)
        ],
    }


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "Falta la variable OPENAI_API_KEY. "
            "Configúrala en el archivo .env o en tu entorno."
        )

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("Ingresa tu pregunta: ").strip()
        if not question:
            print("Error: la pregunta no puede estar vacía.", file=sys.stderr)
            sys.exit(1)

    print(f"\nProcesando pregunta: {question!r}\n", file=sys.stderr)

    result = query_rag(question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
