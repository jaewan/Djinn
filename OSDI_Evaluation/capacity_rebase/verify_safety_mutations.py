#!/usr/bin/env python3
"""Remove one production guard in memory, then run its real regression tests.

No source files are rewritten. Exit success means pytest detected the mutant;
infrastructure errors and a surviving mutant are errors, not successful tests.
"""
import argparse
import ast
import inspect
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mutation", choices=["ring_guard", "generation_mask", "generation_shape"])
    ap.add_argument("--junitxml", required=True)
    args = ap.parse_args()
    import pytest
    if args.mutation == "ring_guard":
        import djinn.backend.runtime.ring_buffer as module
        owner = module.WeightRingBuffer
        fn = owner.register_model
        test = "tests/test_ring_registration_exclusivity.py"
        target = ast.If
        marker = "RING_EXCLUSIVE_STREAMING"
    else:
        import djinn.server.hybrid_executor as module
        owner = module
        fn = module.run_generation_loop
        test = "tests/test_generation_input_scope.py"
        target = ast.For if args.mutation == "generation_mask" else ast.If
        marker = ("GENERATION_INPUT_UNSUPPORTED" if args.mutation == "generation_mask"
                  else "GENERATION_INPUT_UNSUPPORTED: input_ids")
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))

    class RemoveGuard(ast.NodeTransformer):
        removed = 0

        def generic_visit(self, node):
            if isinstance(node, target) and any(
                isinstance(n, ast.Raise) and any(
                    isinstance(c, ast.Constant) and isinstance(c.value, str)
                    and marker in c.value for c in ast.walk(n))
                for n in ast.walk(node)
            ):
                self.removed += 1
                return ast.copy_location(ast.Pass(), node)
            return super().generic_visit(node)

    transformer = RemoveGuard()
    mutant = transformer.visit(tree)
    assert transformer.removed == 1, transformer.removed
    namespace = dict(vars(module))
    exec(compile(ast.fix_missing_locations(mutant), "<guard-mutant>", "exec"), namespace)
    setattr(owner, fn.__name__, namespace[fn.__name__])
    result = pytest.main([str(REPO / test), "-q", "--tb=short", "--junitxml=" + args.junitxml])
    if result != pytest.ExitCode.TESTS_FAILED:
        raise SystemExit(f"MUTATION NOT VALIDATED: pytest returned {result}")
    print("MUTATION_DETECTED=" + args.mutation)


if __name__ == "__main__":
    main()
