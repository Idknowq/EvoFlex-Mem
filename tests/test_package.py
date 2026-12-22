"""Smoke test for the installed package."""

import unittest
from importlib import import_module


class PackageTest(unittest.TestCase):
    def test_engine_modules_import(self):
        for name in ("config", "engine", "memory", "retrieval", "render", "storage", "llm"):
            with self.subTest(module=name):
                import_module(f"evoflex_mem.{name}")
