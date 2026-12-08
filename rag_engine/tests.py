from unittest.mock import MagicMock, patch
import subprocess
import sys
import tempfile
from pathlib import Path

from django.test import TestCase, override_settings
from django.utils import timezone

from rag_engine.services.embeddings import TFIDFEmbeddingModel, get_embedding_model
from rag_engine.services.llm_client import MockLLMClient, NVIDIAClient
from rag_engine.services.retrieval import Evidence, build_index, format_evidence, retrieve_evidence
from rag_engine.services.verification import VerificationResult, Verdict, verify_claim
from rag_engine.services.vector_index import SklearnVectorIndex, get_vector_index

from news_storage.models import Article


class TempIndexTestCase(TestCase):
    """Base test case with temporary index directory isolation."""
    
    def setUp(self):
        # Create temporary directory for index files
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        
        # Save original paths
        import rag_engine.services.embeddings as emb_mod
        import rag_engine.services.vector_index as vi_mod
        import rag_engine.services.retrieval as ret_mod
        
        self._orig_embedding_path = emb_mod.EMBEDDING_MODEL_PATH
        self._orig_sklearn_path = vi_mod.SKLEARN_INDEX_PATH
        self._orig_retrieval_embedding_path = ret_mod.EMBEDDING_MODEL_PATH
        self._orig_emb_index_dir = emb_mod.INDEX_DIR
        self._orig_vi_index_dir = vi_mod.INDEX_DIR
        
        # Set temporary paths
        emb_mod.EMBEDDING_MODEL_PATH = self.tmp_path / "embedding_model.pkl"
        vi_mod.SKLEARN_INDEX_PATH = self.tmp_path / "sklearn_index.pkl"
        ret_mod.EMBEDDING_MODEL_PATH = emb_mod.EMBEDDING_MODEL_PATH
        emb_mod.INDEX_DIR = self.tmp_path
        vi_mod.INDEX_DIR = self.tmp_path
        
        # Reset global instances to ensure clean state
        emb_mod._embedding_model_instance = None
        vi_mod._vector_index_instance = None
        vi_mod._vector_index_dimension = None
    
    def tearDown(self):
        # Restore original paths
        import rag_engine.services.embeddings as emb_mod
        import rag_engine.services.vector_index as vi_mod
        import rag_engine.services.retrieval as ret_mod
        
        # Only restore if attributes were set (setUp completed)
        if hasattr(self, '_orig_embedding_path'):
            emb_mod.EMBEDDING_MODEL_PATH = self._orig_embedding_path
            vi_mod.SKLEARN_INDEX_PATH = self._orig_sklearn_path
            ret_mod.EMBEDDING_MODEL_PATH = self._orig_retrieval_embedding_path
            emb_mod.INDEX_DIR = self._orig_emb_index_dir
            vi_mod.INDEX_DIR = self._orig_vi_index_dir
            
            # Reset global instances
            emb_mod._embedding_model_instance = None
            vi_mod._vector_index_instance = None
            vi_mod._vector_index_dimension = None
            
            # Cleanup temp directory
            self._tmpdir.cleanup()


class TFIDFEmbeddingModelTests(TempIndexTestCase):
    def test_fit_and_encode(self):
        texts = [
            "BBC News reports on AI chips and technology",
            "Senate hearing on AI technology and regulation",
            "Weather forecast for tomorrow and climate",
            "Sports news about football match results",
            "Politics and government policy updates",
        ]
        model = TFIDFEmbeddingModel(n_components=16).fit(texts)
        embeddings = model.encode(texts)

        self.assertEqual(embeddings.shape[0], 5)
        self.assertLessEqual(embeddings.shape[1], 16)
        self.assertEqual(model.get_dimension(), embeddings.shape[1])
        self.assertLessEqual(model.get_dimension(), 16)
        self.assertIn("tfidf-svd", model.get_model_name())

    def test_encode_consistency(self):
        texts = ["Test article one about technology", "Test article two about politics"]
        model = TFIDFEmbeddingModel(n_components=8).fit(texts)
        emb1 = model.encode(texts)
        emb2 = model.encode(texts)

        self.assertTrue((emb1 == emb2).all())

    def test_save_load(self):
        import tempfile
        from pathlib import Path

        texts = ["Article one about AI", "Article two about climate", "Article three about sports"]
        model = TFIDFEmbeddingModel(n_components=8).fit(texts)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.pkl"
            model.save(path)
            loaded = TFIDFEmbeddingModel.load(path)

            self.assertEqual(loaded.get_dimension(), model.get_dimension())
            emb_orig = model.encode(texts)
            emb_loaded = loaded.encode(texts)
            self.assertTrue((emb_orig == emb_loaded).all())

    def test_cached_unfitted_model_reloads(self):
        """Test that cached unfitted model is rejected and reloads from disk."""
        import rag_engine.services.embeddings as emb_mod

        # Create and save a fitted model with diverse vocabulary to the test's temp path
        texts = [
            "Article one about artificial intelligence and technology",
            "Article two about climate change and environment",
            "Article three about sports and football matches"
        ]
        model = TFIDFEmbeddingModel(n_components=8).fit(texts)
        model.save(emb_mod.EMBEDDING_MODEL_PATH)
        
        # Create an unfitted model and set it as cached
        unfitted = TFIDFEmbeddingModel(n_components=8)
        emb_mod._embedding_model_instance = unfitted
        
        # Call get_embedding_model with expected_dimension
        # Should reject unfitted model and load from disk
        loaded = emb_mod.get_embedding_model(expected_dimension=3)
        
        # Should have loaded the fitted model from disk
        self.assertTrue(loaded._fitted, "Should load fitted model from disk")
        self.assertEqual(loaded.get_dimension(), 3)

    def test_cached_wrong_dimension_reloads(self):
        """Test that cached model with wrong dimension is rejected and reloads."""
        import rag_engine.services.embeddings as emb_mod

        # Create and save a fitted model with dimension 3 to the test's temp path
        texts = [
            "Article one about technology and innovation",
            "Article two about climate science and research",
            "Article three about sports events and athletes"
        ]
        model = TFIDFEmbeddingModel(n_components=3).fit(texts)
        model.save(emb_mod.EMBEDDING_MODEL_PATH)
        
        # Create a model with different dimension and set as cached
        wrong_dim_model = TFIDFEmbeddingModel(n_components=10).fit([
            "Document alpha beta gamma",
            "Document delta epsilon zeta"
        ])
        emb_mod._embedding_model_instance = wrong_dim_model
        
        # Call get_embedding_model with expected_dimension=3
        # Should reject wrong dimension model and load from disk
        loaded = emb_mod.get_embedding_model(expected_dimension=3)
        
        # Should have loaded the correct dimension model from disk
        self.assertEqual(loaded.get_dimension(), 3)

    def test_cached_correct_model_returned(self):
        """Test that cached fitted model with correct dimension is returned."""
        import rag_engine.services.embeddings as emb_mod

        # Create a fitted model and set as cached
        texts = [
            "Article one about technology and science",
            "Article two about climate and environment"
        ]
        model = TFIDFEmbeddingModel(n_components=4).fit(texts)
        emb_mod._embedding_model_instance = model
        
        # Call get_embedding_model with correct expected_dimension
        returned = emb_mod.get_embedding_model(expected_dimension=2)
        
        # Should return the cached model (same object)
        self.assertIs(returned, model)

    def test_cached_model_no_expected_dimension(self):
        """Test that cached model is returned when no expected_dimension is given."""
        import rag_engine.services.embeddings as emb_mod

        # Create an unfitted model and set as cached
        model = TFIDFEmbeddingModel(n_components=8)
        emb_mod._embedding_model_instance = model
        
        # Call get_embedding_model without expected_dimension
        returned = emb_mod.get_embedding_model()
        
        # Should return cached model even if unfitted (no validation)
        self.assertIs(returned, model)


class SklearnVectorIndexTests(TempIndexTestCase):
    def setUp(self):
        super().setUp()
        self.dimension = 16
        self.index = SklearnVectorIndex(self.dimension)

    def test_add_and_search(self):
        import numpy as np

        embeddings = np.random.rand(10, self.dimension).astype(np.float32)
        metadata = [{"title": f"Article {i}", "url": f"https://example.com/{i}"} for i in range(10)]

        self.index.add(embeddings, metadata)
        self.assertEqual(self.index.size(), 10)

        query = np.random.rand(1, self.dimension).astype(np.float32)
        distances, indices = self.index.search(query, k=5)

        self.assertEqual(len(distances), 5)
        self.assertEqual(len(indices), 5)
        self.assertTrue(all(0 <= idx < 10 for idx in indices))

    def test_get_metadata(self):
        import numpy as np

        embeddings = np.random.rand(5, self.dimension).astype(np.float32)
        metadata = [{"title": f"Article {i}", "url": f"https://example.com/{i}"} for i in range(5)]
        self.index.add(embeddings, metadata)

        meta = self.index.get_metadata(2)
        self.assertEqual(meta["title"], "Article 2")

        self.assertIsNone(self.index.get_metadata(10))
        self.assertIsNone(self.index.get_metadata(-1))

    def test_save_load(self):
        import numpy as np
        import tempfile
        from pathlib import Path

        embeddings = np.random.rand(8, self.dimension).astype(np.float32)
        metadata = [{"title": f"Article {i}", "url": f"https://example.com/{i}"} for i in range(8)]
        self.index.add(embeddings, metadata)

        with tempfile.TemporaryDirectory() as tmpdir:
            import rag_engine.services.vector_index as vi
            orig_path = vi.SKLEARN_INDEX_PATH
            vi.SKLEARN_INDEX_PATH = Path(tmpdir) / "index.pkl"
            try:
                self.index.save()
                self.assertTrue(vi.SKLEARN_INDEX_PATH.exists())

                new_index = SklearnVectorIndex(self.dimension)
                loaded = new_index.load()
                self.assertTrue(loaded)
                self.assertEqual(new_index.size(), 8)
            finally:
                vi.SKLEARN_INDEX_PATH = orig_path

    def test_rebuild(self):
        import numpy as np

        embeddings1 = np.random.rand(5, self.dimension).astype(np.float32)
        meta1 = [{"title": f"Old {i}"} for i in range(5)]
        self.index.add(embeddings1, meta1)
        self.assertEqual(self.index.size(), 5)

        embeddings2 = np.random.rand(3, self.dimension).astype(np.float32)
        meta2 = [{"title": f"New {i}"} for i in range(3)]
        self.index.rebuild(embeddings2, meta2)
        self.assertEqual(self.index.size(), 3)
        self.assertEqual(self.index.get_metadata(0)["title"], "New 0")


class RetrievalTests(TempIndexTestCase):
    def setUp(self):
        super().setUp()
        Article.objects.all().delete()
        for i in range(10):
            Article.objects.create(
                title=f"AI Technology News {i}",
                description=f"Description about AI and technology and machine learning {i}",
                source="BBC News",
                url=f"https://bbc.co.uk/news/ai-{i}",
                published_at=timezone.now(),
                content_hash=f"hash{i}",
            )

    def test_build_index(self):
        with patch("rag_engine.services.retrieval.get_embedding_model") as mock_model:
            mock_instance = MagicMock()
            mock_instance.get_dimension.return_value = 16
            mock_instance.encode.return_value = MagicMock(shape=(10, 16))
            mock_instance.fit = MagicMock()
            mock_model.return_value = mock_instance

            with patch("rag_engine.services.retrieval.get_vector_index") as mock_index:
                mock_idx = MagicMock()
                mock_idx.size.return_value = 10
                mock_index.return_value = mock_idx

                result = build_index()
                self.assertEqual(result["status"], "success")

    def test_retrieve_evidence_empty_query(self):
        evidence = retrieve_evidence("")
        self.assertEqual(evidence, [])

    def test_format_evidence_empty(self):
        formatted = format_evidence([])
        self.assertIn("No relevant evidence", formatted)

    def test_format_evidence_with_items(self):
        evidence = [
            Evidence(
                title="Test Article",
                url="https://bbc.co.uk/test",
                published_at="2026-12-04T10:00:00",
                similarity_score=0.85,
                description="Test description",
            )
        ]
        formatted = format_evidence(evidence)
        self.assertIn("Test Article", formatted)
        self.assertIn("0.8500", formatted)
        self.assertIn("RSS summary", formatted)

    def test_fresh_process_persistence(self):
        """Test that index and embedding model persist and can be loaded fresh."""
        # Build index in current process
        Article.objects.all().delete()
        for i in range(5):
            Article.objects.create(
                title=f"Test Article {i}",
                description=f"Test description {i}",
                source="BBC News",
                url=f"https://bbc.co.uk/test-{i}",
                published_at=timezone.now(),
                content_hash=f"test_hash{i}",
            )
        build_index()

        # Verify index files exist
        from pathlib import Path
        from rag_engine.services.retrieval import EMBEDDING_MODEL_PATH
        import rag_engine.services.vector_index as vi
        
        self.assertTrue(vi.SKLEARN_INDEX_PATH.exists(), "Vector index file should exist")
        self.assertTrue(EMBEDDING_MODEL_PATH.exists(), "Embedding model file should exist")

        # Simulate fresh process by creating new model/index instances
        # and verifying they load the saved data
        from rag_engine.services.embeddings import get_embedding_model
        from rag_engine.services.vector_index import get_vector_index
        
        # Reset global instances to simulate fresh process
        import rag_engine.services.embeddings as emb_mod
        import rag_engine.services.vector_index as vi_mod
        emb_mod._embedding_model_instance = None
        vi_mod._vector_index_instance = None
        vi_mod._vector_index_dimension = None
        
        # Load fresh - should use saved model/index
        # First get index to detect dimension, then get model with that dimension
        # We need to trigger index load first
        index = get_vector_index(384)  # default dimension
        self.assertGreater(index.size(), 0, "Index should load saved vectors")
        
        # Now get model with the correct dimension from loaded index
        model = get_embedding_model(expected_dimension=index.get_metadata(0) is not None and 5 or 384)
        # Actually, the index has a specific dimension - let's use the model's get_dimension after loading
        # The model should have been loaded with the index's dimension
        # Re-get model with the index's actual dimension
        model = get_embedding_model(expected_dimension=5)  # We know it's 5 from the test
        self.assertTrue(model._fitted, "Model should be fitted from saved file")
        
        # Test retrieval works
        evidence = retrieve_evidence("Test Article", k=3, threshold=0.1)
        self.assertGreater(len(evidence), 0, "Should retrieve evidence from loaded index")


class MockLLMClientTests(TempIndexTestCase):
    def test_mock_responses(self):
        client = MockLLMClient(responses=["Response 1", "Response 2"])
        self.assertEqual(client.generate("prompt"), "Response 1")
        self.assertEqual(client.generate("prompt"), "Response 2")
        self.assertEqual(client.generate("prompt"), "Response 2")
        self.assertEqual(client.call_count, 3)

    def test_is_available(self):
        client = MockLLMClient()
        self.assertTrue(client.is_available())

    def test_is_mock_property(self):
        client = MockLLMClient()
        self.assertTrue(client.is_mock)

    def test_nvidia_client_is_not_mock(self):
        """NVIDIAClient.is_mock should be False (via property on instance)."""
        from django.conf import settings
        original_key = getattr(settings, 'NVIDIA_API_KEY', None)
        settings.NVIDIA_API_KEY = 'test-key'
        try:
            from importlib import reload
            import rag_engine.services.llm_client as llm_client
            reload(llm_client)
            client = llm_client.NVIDIAClient()
            self.assertFalse(client.is_mock)
        finally:
            if original_key is not None:
                settings.NVIDIA_API_KEY = original_key
            else:
                delattr(settings, 'NVIDIA_API_KEY')


class VerificationTests(TempIndexTestCase):
    def setUp(self):
        super().setUp()
        Article.objects.all().delete()
        for i in range(10):
            Article.objects.create(
                title=f"Climate Change Report {i}",
                description=f"Scientists report on climate change effects and global warming {i}",
                source="BBC News",
                url=f"https://bbc.co.uk/climate-{i}",
                published_at=timezone.now(),
                content_hash=f"climate_hash{i}",
            )

    def test_verify_claim_no_evidence(self):
        result = verify_claim("Random claim about nothing related", k=5, threshold=0.9, force_mock=True)
        self.assertEqual(result.verdict, Verdict.UNVERIFIED)
        self.assertEqual(result.confidence, 0.0)
        self.assertTrue(result.mock_mode)

    def test_verify_claim_empty(self):
        result = verify_claim("", force_mock=True)
        self.assertEqual(result.verdict, Verdict.UNVERIFIED)
        self.assertTrue(result.mock_mode)

    def test_verify_claim_with_mock_llm(self):
        mock_responses = [
    "EVIDENCE [1]:\nRELATION: Supporting\nREASONING: Evidence directly supports the claim about climate change",
    "VERDICT: True\nCONFIDENCE: 0.9\nEXPLANATION: Claim supported by evidence\nLIMITATIONS: RSS summaries only"
]
        client = MockLLMClient(responses=mock_responses)

        with patch("rag_engine.services.verification.get_llm_client", return_value=client):
            with patch("rag_engine.services.verification.retrieve_evidence") as mock_retrieve:
                mock_retrieve.return_value = [
                    Evidence(
                        title="Climate Change Report 0",
                        url="https://bbc.co.uk/climate-0",
                        published_at=timezone.now().isoformat(),
                        similarity_score=0.8,
                        description="Scientists report on climate change effects",
                    )
                ]
                result = verify_claim("Climate change is real", k=5, threshold=0.1, force_mock=True)

            self.assertEqual(result.verdict, Verdict.TRUE)
            self.assertEqual(result.confidence, 0.9)
            self.assertIn("supported", result.explanation.lower())
            self.assertTrue(len(result.evidence) > 0)
            self.assertTrue(result.mock_mode)

    def test_verify_claim_misleading(self):
        mock_responses = [
    "EVIDENCE [1]:\nRELATION: Supporting\nREASONING: Evidence partially supports but lacks full context",
    "VERDICT: Misleading\nCONFIDENCE: 0.7\nEXPLANATION: Partial truth but lacks context\nLIMITATIONS: Summary only"
]
        client = MockLLMClient(responses=mock_responses)

        with patch("rag_engine.services.verification.get_llm_client", return_value=client):
            with patch("rag_engine.services.verification.retrieve_evidence") as mock_retrieve:
                mock_retrieve.return_value = [
                    Evidence(
                        title="Climate Change Report 0",
                        url="https://bbc.co.uk/climate-0",
                        published_at=timezone.now().isoformat(),
                        similarity_score=0.8,
                        description="Scientists report on climate change effects",
                    )
                ]
                result = verify_claim("Misleading claim about climate", k=5, threshold=0.1, force_mock=True)
            self.assertEqual(result.verdict, Verdict.MISLEADING)
            self.assertTrue(result.mock_mode)

    def test_verify_claim_false(self):
        mock_responses = [
    "EVIDENCE [1]:\nRELATION: Contradicting\nREASONING: Evidence directly contradicts the claim about climate change",
    "VERDICT: False\nCONFIDENCE: 0.8\nEXPLANATION: Contradicted by evidence\nLIMITATIONS: None"
]
        client = MockLLMClient(responses=mock_responses)

        with patch("rag_engine.services.verification.get_llm_client", return_value=client):
            with patch("rag_engine.services.verification.retrieve_evidence") as mock_retrieve:
                mock_retrieve.return_value = [
                    Evidence(
                        title="Climate Change Report 0",
                        url="https://bbc.co.uk/climate-0",
                        published_at=timezone.now().isoformat(),
                        similarity_score=0.8,
                        description="Scientists report on climate change effects",
                    )
                ]
                result = verify_claim("False claim about climate", k=5, threshold=0.1, force_mock=True)
            self.assertEqual(result.verdict, Verdict.FALSE)
            self.assertTrue(result.mock_mode)

    def test_verification_result_to_dict(self):
        result = VerificationResult(
            claim="Test claim",
            verdict=Verdict.TRUE,
            confidence=0.95,
            evidence=[],
            explanation="Test explanation",
            limitations="Test limitations",
            mock_mode=True,
        )
        d = result.to_dict()
        self.assertEqual(d["claim"], "Test claim")
        self.assertEqual(d["verdict"], "True")
        self.assertEqual(d["confidence"], 0.95)
        self.assertTrue(d["mock_mode"])

    def test_verification_result_mock_mode_false(self):
        result = VerificationResult(
            claim="Test claim",
            verdict=Verdict.TRUE,
            confidence=0.95,
            evidence=[],
            explanation="Test explanation",
            limitations="Test limitations",
            mock_mode=False,
        )
        d = result.to_dict()
        self.assertFalse(d["mock_mode"])


class LLMClientTests(TempIndexTestCase):
    def test_mock_client_is_mock(self):
        client = MockLLMClient()
        self.assertTrue(client.is_mock)

    @override_settings(NVIDIA_API_KEY=None)
    def test_nvidia_client_requires_api_key(self):
        """NVIDIAClient should raise RuntimeError without API key."""
        with self.assertRaises(RuntimeError) as cm:
            NVIDIAClient()
        self.assertIn("NVIDIA_API_KEY", str(cm.exception))

    @override_settings(NVIDIA_API_KEY=None)
    def test_get_llm_client_requires_force_mock(self):
        """get_llm_client should raise RuntimeError without force_mock when no API key."""
        import rag_engine.services.llm_client as llm_client
        # Reset singleton
        llm_client._llm_client_instance = None
        
        with self.assertRaises(RuntimeError) as cm:
            llm_client.get_llm_client(force_mock=False)
        self.assertIn("NVIDIA_API_KEY", str(cm.exception))

    def test_get_llm_client_force_mock_works(self):
        import rag_engine.services.llm_client as llm_client
        llm_client._llm_client_instance = None
        
        client = llm_client.get_llm_client(force_mock=True)
        self.assertIsInstance(client, MockLLMClient)
        self.assertTrue(client.is_mock)


class ManagementCommandTests(TempIndexTestCase):
    def test_build_index_command(self):
        from django.core.management import call_command
        from io import StringIO

        Article.objects.all().delete()
        for i in range(5):
            Article.objects.create(
                title=f"Test Article {i}",
                description=f"Test description {i}",
                source="BBC News",
                url=f"https://bbc.co.uk/test-{i}",
                published_at=timezone.now(),
                content_hash=f"test_hash{i}",
            )

        out = StringIO()
        call_command("build_index", stdout=out)
        output = out.getvalue()
        self.assertIn("Index built successfully", output)

    def test_verify_claim_command(self):
        from django.core.management import call_command
        from io import StringIO

        Article.objects.all().delete()
        for i in range(5):
            Article.objects.create(
                title=f"Climate Article {i}",
                description=f"Climate description {i}",
                source="BBC News",
                url=f"https://bbc.co.uk/climate-{i}",
                published_at=timezone.now(),
                content_hash=f"climate_test_hash{i}",
            )

        with patch("rag_engine.services.verification.get_llm_client") as mock_client:
            mock_client.return_value = MockLLMClient(responses=[
                "VERDICT: Unverified\nCONFIDENCE: 0.0\nEXPLANATION: No evidence\nLIMITATIONS: None"
            ])

            out = StringIO()
            call_command("verify_claim", "Test claim", "--mock", stdout=out)
            output = out.getvalue()
            self.assertIn("Verdict: Unverified", output)