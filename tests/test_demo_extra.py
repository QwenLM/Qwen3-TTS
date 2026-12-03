import importlib.metadata
import subprocess
import sys
import unittest

from packaging.requirements import Requirement


DISABLE_DEMO = """
import importlib.abc
import sys
class NoDemo(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'gradio':
            raise ModuleNotFoundError('Gradio is absent', name=fullname)
sys.meta_path.insert(0, NoDemo())
"""


class DemoExtraTest(unittest.TestCase):
    def test_gradio_is_only_required_for_demo(self):
        requirements = importlib.metadata.requires('qwen-tts') or []
        gradio = [Requirement(value) for value in requirements if Requirement(value).name == 'gradio']
        self.assertEqual(len(gradio), 1)
        marker = gradio[0].marker
        self.assertIsNotNone(marker)
        self.assertFalse(marker.evaluate({'extra': ''}))
        self.assertTrue(marker.evaluate({'extra': 'demo'}))

    def test_inference_import_succeeds_without_demo(self):
        result = subprocess.run(
            [sys.executable, '-I', '-c', DISABLE_DEMO + '\nfrom qwen_tts import Qwen3TTSModel'],
            capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cli_explains_how_to_install_demo(self):
        result = subprocess.run(
            [sys.executable, '-I', '-c', DISABLE_DEMO + '\nfrom qwen_tts.cli import demo'],
            capture_output=True, text=True, timeout=180,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('qwen-tts[demo]', result.stderr)


if __name__ == '__main__':
    unittest.main()
