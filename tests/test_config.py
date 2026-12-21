import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from rag.config import Settings


ROOT = Path(__file__).resolve().parents[1]


class SettingsTests(unittest.TestCase):
    def test_invalid_related_chunk_settings_are_rejected(self):
        with self.assertRaises(ValidationError):
            Settings(
                _env_file=None,
                rag_chunk_size=100,
                rag_chunk_overlap=100,
            )

    def test_backend_import_does_not_require_key_or_open_storage(self):
        environment = os.environ.copy()
        for key in ("OPENROUTER_API_KEY", "RAG_DATABASE_PATH", "RAG_QDRANT_PATH"):
            environment.pop(key, None)
        environment["PYTHONPATH"] = str(ROOT)
        script = (
            "import langgraph_rag_backend as backend; "
            "from pathlib import Path; "
            "assert backend.openrouter_api_key == ''; "
            "assert backend.conn is None and backend._usage_conn is None; "
            "assert not Path('chatbot.db').exists(); "
            "assert not Path('qdrant_storage').exists()"
        )
        with tempfile.TemporaryDirectory(prefix="rag-import-test-") as working:
            subprocess.run(
                [sys.executable, "-c", script],
                cwd=working,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )


if __name__ == "__main__":
    unittest.main()
