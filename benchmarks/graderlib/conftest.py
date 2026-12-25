# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""conftest for the hidden-grader sandbox.

Enforces the independence rule: neither a grader nor a candidate solution may
import qassert. The tool under evaluation must never take part in grading.
"""
import importlib.abc
import sys


class _BlockQassert(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "qassert" or name.startswith("qassert."):
            raise ImportError(
                "qassert is blocked inside the grading sandbox (graders and "
                "solutions must be independent of the tool under evaluation)"
            )
        return None


sys.meta_path.insert(0, _BlockQassert())
for _name in [m for m in sys.modules if m == "qassert" or m.startswith("qassert.")]:
    del sys.modules[_name]
