import unittest
from unittest.mock import Mock, patch

import numpy as np

import langgraph_rag_backend as backend
from rag.config import Settings


class LocalEmbeddingTests(unittest.TestCase):
    def test_local_provider_is_the_default(self):
        settings = Settings(_env_file=None)
        self.assertEqual(settings.rag_embedding_provider, "local")
        self.assertEqual(settings.rag_embedding_model, "BAAI/bge-small-en-v1.5")

    def test_local_embeddings_return_plain_float_lists(self):
        fake_model = Mock()
        fake_model.embed.return_value = iter([np.array([0.1, 0.2]), np.array([0.3, 0.4])])
        fake_model.query_embed.return_value = iter([np.array([0.5, 0.6])])
        with patch("fastembed.TextEmbedding", return_value=fake_model):
            local = backend._LocalEmbeddings("any-model")
        self.assertEqual(local.embed_documents(["a", "b"]), [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(local.embed_query("q"), [0.5, 0.6])

    def test_get_embeddings_uses_local_model_without_an_api_key(self):
        backend._get_embeddings.cache_clear()
        try:
            with patch.object(backend, "_LocalEmbeddings") as local_class, patch.object(
                backend.settings, "rag_embedding_provider", "local"
            ), patch.object(backend, "openrouter_api_key", ""):
                backend._get_embeddings()
            local_class.assert_called_once_with(backend.settings.rag_embedding_model)
        finally:
            backend._get_embeddings.cache_clear()


class TracingMetadataTests(unittest.TestCase):
    def test_run_metadata_describes_the_pipeline_without_content(self):
        metadata = backend.langsmith_run_metadata("thread-1", "streamlit")
        self.assertEqual(metadata["interface"], "streamlit")
        self.assertEqual(metadata["application"], "rag-pdf-chatbot")
        self.assertEqual(metadata["embedding_model"], backend.embedding_model_name())
        self.assertNotEqual(metadata["thread_id"], "thread-1")
        self.assertNotIn("query", metadata)


if __name__ == "__main__":
    unittest.main()


class FusedRankingTests(unittest.TestCase):
    def test_final_ranking_follows_rrf_not_only_vector_score(self):
        from langchain_core.documents import Document

        from rag.retrieval import rerank_and_filter

        def doc(chunk_id, rrf, semantic=None):
            metadata = {"chunk_id": chunk_id, "_rrf_score": rrf}
            if semantic is not None:
                metadata["_semantic_score"] = semantic
            return Document(page_content=chunk_id, metadata=metadata)

        ranked = rerank_and_filter(
            [
                doc("vector-only", rrf=0.0164, semantic=0.70),
                doc("keyword-and-vector", rrf=0.0328, semantic=0.55),
                doc("keyword-only", rrf=0.0300),
            ],
            parent_documents={},
            threshold=0.25,
            final_results=3,
        )
        self.assertEqual(
            [item[1].page_content for item in ranked],
            ["keyword-and-vector", "keyword-only", "vector-only"],
        )
        # The reported score is still the semantic similarity when one exists.
        self.assertAlmostEqual(ranked[0][0], 0.55)
