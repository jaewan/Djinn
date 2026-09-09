"""Process-local negative control: bypass common working-copy admission, not files."""
import ast
from pathlib import Path
import sys
from evidence import REPO
sys.path.insert(0, str(REPO))
import pytest
import djinn.server.continuation_executor as implementation


def main():
    if sys.argv[1:] != ['--bypass-working-copy-admission']:
        raise ValueError('explicit single negative control required')
    tree = ast.parse(Path(implementation.__file__).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ContinuationExecutor')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
    class Bypass(ast.NodeTransformer):
        count = 0
        def visit_With(self, node):
            node = self.generic_visit(node)
            if len(node.items) == 1:
                context = node.items[0].context_expr
                if isinstance(context, ast.Call) and isinstance(context.func, ast.Name) and context.func.id == 'device_allocation_preflight':
                    self.count += 1
                    return node.body
            return node
    transform = Bypass(); method = transform.visit(method)
    if transform.count != 1: raise RuntimeError('mutation target not exactly once')
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = dict(vars(implementation)); exec(compile(module, '<R9-F3 admission-bypass mutant>', 'exec'), namespace)
    implementation.ContinuationExecutor.execute = namespace['execute']
    nodeid = str(Path(__file__).with_name('test_runtime_continuation.py')) + '::test_working_copy_refusal_prices_actual_members_and_unwinds_borrows'
    code = pytest.main(['-q', nodeid, '--tb=short'])
    print('NEGATIVE CONTROL expected pytest assertion failure (1), observed', int(code))
    # A broken import/collection (2-5) is not evidence of discrimination.
    return 0 if int(code) == 1 else 2


if __name__ == '__main__': raise SystemExit(main())
