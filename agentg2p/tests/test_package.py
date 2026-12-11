# -*- coding: utf-8 -*-
"""The package metadata: the version in pyproject.toml is the same as agentg2p.__version__."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def literal(path, pattern):
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    return match.group(1) if match else None


class VersionTest(unittest.TestCase):
    def test_pyproject_version_equals_dunder_version(self):
        # uv_build needs a static version in pyproject.toml, and the tests import the
        # package from src/ without metadata, so the version is in both files.
        project = literal(ROOT / "pyproject.toml", r'^version = "([^"]+)"$')
        package = literal(ROOT / "src" / "agentg2p" / "__init__.py", r'^__version__ = "([^"]+)"$')
        self.assertIsNotNone(project)
        self.assertEqual(project, package)


if __name__ == "__main__":
    unittest.main()
