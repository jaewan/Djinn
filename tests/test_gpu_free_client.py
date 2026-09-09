"""Pillar 2 (GPU-free client): importing the client must not drag in the server.

The whole point of interposing at the framework layer (above CUDA) is that the
client needs only CPU-only PyTorch. If `import djinn` pulls the server package,
every client process inherits the server's heavy, GPU-adjacent dependency graph
and the CPU-only-client claim is false. This test is the regression gate.
"""
import subprocess
import sys


def test_import_djinn_loads_zero_server_modules():
    """A fresh `import djinn` must load 0 djinn.server modules.

    Run in a subprocess so this test's own imports don't pollute sys.modules.
    """
    code = (
        "import sys, djinn; "
        "srv=[m for m in sys.modules if m.startswith('djinn.server')]; "
        "print(len(srv)); "
        "print(';'.join(sorted(srv)[:10]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, f"import djinn failed:\n{out.stderr}"
    lines = [l for l in out.stdout.strip().splitlines() if l.strip()]
    count = int(lines[0])
    leaked = lines[1] if len(lines) > 1 else ""
    assert count == 0, f"import djinn leaked {count} server modules: {leaked}"


def test_lazy_server_exports_still_resolve():
    """Symbols relocated to lazy __getattr__ must still resolve on demand
    (server package present in this env)."""
    import djinn
    assert djinn.SubgraphBuilder is not None
    assert djinn.SmartSubgraphBuilder is not None
