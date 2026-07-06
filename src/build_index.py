#!/usr/bin/env python3
"""
Pipeline de indexación RAG.

Pasos:
  1. Carga el documento fuente (data/faq_document.txt)
  2. Divide el texto en chunks con RecursiveCharacterTextSplitter
  3. Genera embeddings con OpenAI text-embedding-3-small
  4. Persiste los vectores en ChromaDB (vector_db/)
  5. Guarda metadatos de chunks en vector_db/chunks_metadata.json
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DOCUMENT_PATH = ROOT / "data" / "faq_document.txt"
VECTOR_DB_DIR = ROOT / "vector_db"


def load_document() -> list:
    print(f"[1/4] Cargando documento: {DOCUMENT_PATH}")
    if not DOCUMENT_PATH.exists():
        raise FileNotFoundError(f"No se encontró: {DOCUMENT_PATH}")
    loader = TextLoader(str(DOCUMENT_PATH), encoding="utf-8")
    docs = loader.load()
    total_chars = sum(len(d.page_content) for d in docs)
    print(f"      {len(docs)} documento(s) cargado(s), {total_chars:,} caracteres totales")
    return docs


def split_into_chunks(documents: list) -> list:
    print("[2/4] Dividiendo en chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        # Jerarquía de separadores: párrafos > líneas > oraciones > palabras > caracteres
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"      {len(chunks)} chunks generados")
    if len(chunks) < 20:
        raise ValueError(
            f"Se requieren al menos 20 chunks, pero se obtuvieron {len(chunks)}. "
            "Verifica que el documento tenga suficiente contenido."
        )
    # Muestra los primeros 3 chunks como vista previa
    for i, chunk in enumerate(chunks[:3]):
        preview = chunk.page_content[:80].replace("\n", " ")
        print(f"      Chunk {i}: '{preview}...'")
    return chunks


def build_vector_store(chunks: list) -> Chroma:
    print("[3/4] Generando embeddings y construyendo vector store...")
    model_name = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    embeddings = OpenAIEmbeddings(model=model_name)
    print(f"      Modelo de embeddings: {model_name}")

    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTOR_DB_DIR),
        collection_name="faq_proyectohub",
    )
    print(f"      Vector store persistido en: {VECTOR_DB_DIR}")
    return vectorstore


def save_chunks_metadata(chunks: list) -> None:
    print("[4/4] Guardando metadatos de chunks en JSON...")
    metadata = [
        {
            "id": i,
            "content": chunk.page_content,
            "char_count": len(chunk.page_content),
            "source_metadata": chunk.metadata,
        }
        for i, chunk in enumerate(chunks)
    ]
    output_path = VECTOR_DB_DIR / "chunks_metadata.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"      Metadatos guardados en: {output_path}")


def main():
    print("=" * 60)
    print("  PIPELINE DE INDEXACIÓN RAG — ProyectoHub FAQ")
    print("=" * 60)

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "Falta la variable OPENAI_API_KEY. "
            "Configúrala en el archivo .env o en tu entorno."
        )

    documents = load_document()
    chunks = split_into_chunks(documents)
    build_vector_store(chunks)
    save_chunks_metadata(chunks)

    print()
    print("=" * 60)
    print(f"  Índice construido exitosamente.")
    print(f"  Total de chunks indexados: {len(chunks)}")
    print(f"  Directorio vector store:   {VECTOR_DB_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
