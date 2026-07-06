from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import query


def test_load_vector_store_missing_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(query, "VECTOR_DB_DIR", tmp_path / "no_existe")

    with pytest.raises(FileNotFoundError):
        query.load_vector_store()


def test_load_vector_store_builds_chroma_with_expected_args(tmp_path, monkeypatch):
    existing_dir = tmp_path / "vector_db"
    existing_dir.mkdir()
    monkeypatch.setattr(query, "VECTOR_DB_DIR", existing_dir)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    with patch.object(query, "OpenAIEmbeddings") as mock_embeddings, \
            patch.object(query, "Chroma") as mock_chroma:
        result = query.load_vector_store()

        mock_embeddings.assert_called_once_with(model="text-embedding-3-small")
        mock_chroma.assert_called_once_with(
            persist_directory=str(existing_dir),
            embedding_function=mock_embeddings.return_value,
            collection_name="faq_proyectohub",
        )
        assert result == mock_chroma.return_value


def test_retrieve_chunks_calls_similarity_search():
    mock_vectorstore = MagicMock()
    mock_vectorstore.similarity_search.return_value = ["doc1", "doc2"]

    result = query.retrieve_chunks(mock_vectorstore, "¿Cuáles son los planes?", k=2)

    mock_vectorstore.similarity_search.assert_called_once_with("¿Cuáles son los planes?", k=2)
    assert result == ["doc1", "doc2"]


def test_generate_answer_builds_prompt_and_returns_content(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    chunks = [
        Document(page_content="ProyectoHub ofrece cuatro planes."),
        Document(page_content="El plan Starter cuesta 45 pesos por colaborador."),
    ]
    mock_llm_instance = MagicMock()
    mock_llm_instance.invoke.return_value = MagicMock(content="Respuesta generada por el modelo.")

    with patch.object(query, "ChatOpenAI", return_value=mock_llm_instance) as mock_chat_openai:
        answer = query.generate_answer("¿Cuáles son los planes?", chunks)

    mock_chat_openai.assert_called_once_with(model="gpt-4o-mini", temperature=0.2)
    mock_llm_instance.invoke.assert_called_once()
    messages = mock_llm_instance.invoke.call_args[0][0]
    assert messages[0].content == query.SYSTEM_PROMPT
    assert "ProyectoHub ofrece cuatro planes." in messages[1].content
    assert "¿Cuáles son los planes?" in messages[1].content
    assert answer == "Respuesta generada por el modelo."


def test_query_rag_returns_expected_structure(monkeypatch):
    chunks = [
        Document(page_content="chunk uno"),
        Document(page_content="chunk dos"),
    ]

    monkeypatch.setattr(query, "load_vector_store", lambda: MagicMock())
    monkeypatch.setattr(query, "retrieve_chunks", lambda vs, q, k=3: chunks)
    monkeypatch.setattr(query, "generate_answer", lambda q, c: "Respuesta final")

    result = query.query_rag("¿Qué es ProyectoHub?")

    assert result == {
        "user_question": "¿Qué es ProyectoHub?",
        "system_answer": "Respuesta final",
        "chunks_related": [
            {"chunk_id": 0, "content": "chunk uno"},
            {"chunk_id": 1, "content": "chunk dos"},
        ],
    }
