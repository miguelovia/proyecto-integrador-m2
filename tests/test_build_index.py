import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import build_index


def test_load_document_missing_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(build_index, "DOCUMENT_PATH", tmp_path / "no_existe.txt")

    with pytest.raises(FileNotFoundError):
        build_index.load_document()


def test_load_document_reads_content(tmp_path, monkeypatch):
    doc_path = tmp_path / "faq.txt"
    doc_path.write_text("Contenido de prueba del FAQ.", encoding="utf-8")
    monkeypatch.setattr(build_index, "DOCUMENT_PATH", doc_path)

    docs = build_index.load_document()

    assert len(docs) == 1
    assert docs[0].page_content == "Contenido de prueba del FAQ."


def test_split_into_chunks_raises_when_too_short():
    docs = [Document(page_content="Texto muy corto.")]

    with pytest.raises(ValueError, match="al menos 20 chunks"):
        build_index.split_into_chunks(docs)


def test_split_into_chunks_uses_real_faq_document():
    faq_path = Path(__file__).resolve().parent.parent / "data" / "faq_document.txt"
    docs = [Document(page_content=faq_path.read_text(encoding="utf-8"))]

    chunks = build_index.split_into_chunks(docs)

    assert len(chunks) >= 20
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)


def test_build_vector_store_calls_chroma_with_expected_args(tmp_path, monkeypatch):
    monkeypatch.setattr(build_index, "VECTOR_DB_DIR", tmp_path / "vector_db")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    chunks = [Document(page_content="chunk de prueba")]

    with patch.object(build_index, "OpenAIEmbeddings") as mock_embeddings, \
            patch.object(build_index, "Chroma") as mock_chroma:
        mock_chroma.from_documents.return_value = MagicMock()

        build_index.build_vector_store(chunks)

        mock_embeddings.assert_called_once_with(model="text-embedding-3-small")
        mock_chroma.from_documents.assert_called_once()
        _, kwargs = mock_chroma.from_documents.call_args
        assert kwargs["documents"] == chunks
        assert kwargs["embedding"] == mock_embeddings.return_value
        assert kwargs["persist_directory"] == str(tmp_path / "vector_db")
        assert kwargs["collection_name"] == "faq_proyectohub"


def test_save_chunks_metadata_writes_expected_json(tmp_path, monkeypatch):
    monkeypatch.setattr(build_index, "VECTOR_DB_DIR", tmp_path)
    chunks = [
        Document(page_content="primer chunk", metadata={"source": "data/faq_document.txt"}),
        Document(page_content="segundo chunk", metadata={"source": "data/faq_document.txt"}),
    ]

    build_index.save_chunks_metadata(chunks)

    output_path = tmp_path / "chunks_metadata.json"
    assert output_path.exists()

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(saved) == 2
    assert saved[0] == {
        "id": 0,
        "content": "primer chunk",
        "char_count": len("primer chunk"),
        "source_metadata": {"source": "data/faq_document.txt"},
    }
