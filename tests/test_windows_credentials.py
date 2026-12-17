import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fxai.research.windows_credentials import read_trader_key
from fxai.research.llm import LLMConfig

FAKE="sk-test_1234567890abcdef"

class WindowsCredentials(unittest.TestCase):
    def test_non_windows(self):
        with patch("sys.platform","linux"):
            self.assertIsNone(read_trader_key())

    def test_env_override_and_fallback(self):
        with patch.dict(os.environ,{"OPENAI_API_KEY":FAKE},clear=True),patch("fxai.research.llm.read_trader_key") as read:
            self.assertEqual(LLMConfig.from_env().api_key,FAKE)
            read.assert_not_called()
        with patch.dict(os.environ,{},clear=True),patch("fxai.research.llm.read_trader_key",return_value=FAKE):
            self.assertEqual(LLMConfig.from_env().api_key,FAKE)

    def test_windows_read(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/"KaguTrader"/"keys"/"trader.dpapi"
            file.parent.mkdir(parents=True);file.write_text("encrypted-placeholder")
            with patch("sys.platform","win32"),patch.dict(os.environ,{"LOCALAPPDATA":d},clear=True),patch("subprocess.run",return_value=SimpleNamespace(returncode=0,stdout=FAKE)) as run:
                self.assertEqual(read_trader_key(),FAKE)
                self.assertNotIn(FAKE,str(run.call_args))
            with patch("sys.platform","win32"),patch.dict(os.environ,{"LOCALAPPDATA":d},clear=True),patch("subprocess.run",return_value=SimpleNamespace(returncode=1,stdout=FAKE)):
                with self.assertRaisesRegex(RuntimeError,"Cannot decrypt"):read_trader_key()

if __name__=="__main__":unittest.main()
