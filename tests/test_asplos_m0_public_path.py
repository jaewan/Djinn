"""ASPLOS M0 boundary tests for the ordinary public model-loading path.

The test is deliberately offline: a minimal ``transformers`` module stands in
for Hugging Face so the oracle cannot be hidden by network, cache, or model
availability.  The subprocess also blocks ``djinn.server`` imports and hides
CUDA devices.  This is a CPU-executed smoke test, not the decisive M0
CPU-only-wheel/no-driver environment.
"""

import os
import subprocess
import sys
import textwrap


def _run_client_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_public_loader_opt_in_is_fail_closed_and_lifecycle_safe():
    """One public init call must turn ordinary ``from_pretrained`` into a ghost load.

    The assertions also prove that an intercepted loader error fails closed
    instead of invoking the original local weight-loading method.
    """

    code = textwrap.dedent(
        r"""
        import importlib.machinery
        import inspect
        import sys
        import types
        from importlib.abc import MetaPathFinder

        import torch


        blocked_server_imports = []


        class BlockServerImports(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname == "djinn.core.enhanced_model_manager"
                    or fullname == "djinn.server"
                    or fullname.startswith("djinn.server.")
                ):
                    blocked_server_imports.append(fullname)
                    raise ModuleNotFoundError(
                        "client boundary forbids importing " + fullname,
                        name=fullname,
                    )
                return None


        fake_transformers = types.ModuleType("transformers")
        fake_transformers.__spec__ = importlib.machinery.ModuleSpec(
            "transformers", loader=None
        )


        class FakeAutoConfig:
            fail = False
            loads = 0

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                cls.loads += 1
                if cls.fail:
                    raise RuntimeError("offline config failure")
                if model_id == "offline/unserializable":
                    return {"not_json": object()}
                return {"model_id": model_id}


        class FakeAutoModel(torch.nn.Module):
            local_loads = 0
            config_builds = 0

            def __init__(self):
                super().__init__()

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                cls.local_loads += 1
                return cls()

            @classmethod
            def from_config(cls, config):
                cls.config_builds += 1
                return cls()


        class FakeAutoModelForCausalLM(FakeAutoModel):
            local_loads = 0


        fake_transformers.AutoConfig = FakeAutoConfig
        fake_transformers.AutoModel = FakeAutoModel
        fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
        sys.modules["transformers"] = fake_transformers
        sys.meta_path.insert(0, BlockServerImports())

        before_auto = inspect.getattr_static(
            FakeAutoModel, "from_pretrained"
        )
        before_causal = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )

        import djinn

        after_import_auto = inspect.getattr_static(
            FakeAutoModel, "from_pretrained"
        )
        after_import_causal = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        init_result = djinn.init(
            auto_connect=False,
            intercept_huggingface=True,
        )
        after_auto = inspect.getattr_static(
            FakeAutoModel, "from_pretrained"
        )
        after_causal = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        model = FakeAutoModelForCausalLM.from_pretrained("offline/tiny")
        metadata = getattr(model.model, "_djinn_ghost_metadata", None)
        try:
            FakeAutoModel.from_pretrained("offline/encoder")
        except RuntimeError as exc:
            generic_model_failed_closed = (
                "remote semantics are not yet supported" in str(exc)
            )
        else:
            generic_model_failed_closed = False

        first_pool = djinn.get_runtime_state().thread_pool
        repeated_init_result = djinn.init(
            auto_connect=False,
            intercept_huggingface=True,
        )
        repeated_pool = djinn.get_runtime_state().thread_pool
        after_repeated_init = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        conflicting_init_result = djinn.init(
            auto_connect=False,
            thread_pool_size=8,
            profiling=True,
            intercept_huggingface=True,
        )
        pool_after_conflicting_init = djinn.get_runtime_state().thread_pool

        from concurrent.futures import ThreadPoolExecutor
        import djinn.backend.runtime.initialization as runtime_initialization

        original_init_impl = runtime_initialization._genie_init_async_impl

        class FakeCoordinator:
            async def stop(self):
                return None

        async def successful_retry_init(**settings):
            state = runtime_initialization._runtime_state
            state.thread_pool = ThreadPoolExecutor(
                max_workers=settings["thread_pool_size"]
            )
            state.coordinator = FakeCoordinator()
            state.server_address = settings["server_address"]
            state.auto_connect = settings["auto_connect"]
            state.thread_pool_size = settings["thread_pool_size"]
            state.profiling = settings["profiling"]
            state.connection_status = "connected"
            state.initialization_error = None
            state.initialized = True
            return {
                "status": "success",
                "initialized": True,
                "server_address": settings["server_address"],
                "thread_pool_size": settings["thread_pool_size"],
                "profiling": settings["profiling"],
            }

        runtime_initialization._genie_init_async_impl = successful_retry_init
        try:
            remote_retry_result = djinn.init(
                server_address="offline-worker:15555",
                auto_connect=True,
                intercept_huggingface=True,
            )
            remote_retry_state = djinn.get_runtime_state()
            remote_retry_pool = remote_retry_state.thread_pool
            remote_retry_connection_status = remote_retry_state.connection_status
        finally:
            runtime_initialization._genie_init_async_impl = original_init_impl

        FakeAutoConfig.fail = True
        try:
            FakeAutoModelForCausalLM.from_pretrained("offline/broken")
        except RuntimeError as exc:
            failed_closed = "offline/broken" in str(exc)
        else:
            failed_closed = False

        FakeAutoConfig.fail = False
        # A pinned revision is now SUPPORTED and identity-bearing: pinning one is
        # the mitigation for the aliasing case a ghost cannot detect
        # client-side. Only a malformed revision is rejected. The aliasing
        # oracle lives in tests/test_asplos_m0_text_identity.py.
        pinned = FakeAutoModelForCausalLM.from_pretrained(
            "offline/revision",
            revision="rev-0123456789",
        )
        accepted_revision = (
            pinned.model._djinn_ghost_metadata["revision"] == "rev-0123456789"
        )
        try:
            FakeAutoModelForCausalLM.from_pretrained(
                "offline/revision",
                revision="",
            )
        except RuntimeError as exc:
            rejected_revision = (
                "revision" in str(exc) and "offline/revision" in str(exc)
            )
        else:
            rejected_revision = False

        try:
            FakeAutoModelForCausalLM.from_pretrained(
                "offline/positional",
                object(),
            )
        except RuntimeError as exc:
            rejected_positional_args = "Positional model arguments" in str(exc)
        else:
            rejected_positional_args = False

        try:
            FakeAutoModelForCausalLM.from_pretrained(
                "offline/unserializable",
            )
        except RuntimeError as exc:
            failed_ghost_construction = (
                "Failed to create ghost model" in str(exc)
                and "offline/unserializable" in str(exc)
            )
        else:
            failed_ghost_construction = False

        try:
            FakeAutoModelForCausalLM.from_pretrained(
                "offline/custom-config",
                config={"model_type": "custom"},
            )
        except RuntimeError as exc:
            rejected_explicit_config = (
                "config" in str(exc) and "offline/custom-config" in str(exc)
            )
        else:
            rejected_explicit_config = False

        sensitive_options_failed_closed = True
        for option_name, option_value in (
            ("local_files_only", True),
            ("trust_remote_code", True),
            ("token", "secret-sentinel"),
        ):
            config_loads_before = FakeAutoConfig.loads
            try:
                FakeAutoModelForCausalLM.from_pretrained(
                    "offline/unsupported-" + option_name,
                    **{option_name: option_value},
                )
            except RuntimeError as exc:
                sensitive_options_failed_closed &= (
                    option_name in str(exc)
                    and "secret-sentinel" not in str(exc)
                    and FakeAutoConfig.loads == config_loads_before
                )
            else:
                sensitive_options_failed_closed = False

        try:
            model.generate()
        except RuntimeError as exc:
            generate_failed_closed = "do not yet support generate" in str(exc)
        else:
            generate_failed_closed = False

        try:
            model.train()
        except RuntimeError as exc:
            training_failed_closed = "inference-only" in str(exc)
        else:
            training_failed_closed = False

        try:
            model(torch.zeros(1), torch.ones(1))
        except RuntimeError as exc:
            extra_positional_input_failed_closed = "at most one positional" in str(exc)
        else:
            extra_positional_input_failed_closed = False

        server_modules = sorted(
            name for name in sys.modules if name.startswith("djinn.server")
        )
        eager_manager_loaded = "djinn.core.enhanced_model_manager" in sys.modules

        import asyncio
        from djinn.backend.runtime.initialization import shutdown as shutdown_runtime

        asyncio.run(shutdown_runtime())
        after_shutdown_auto = inspect.getattr_static(
            FakeAutoModel, "from_pretrained"
        )
        after_shutdown_causal = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )

        from djinn.frontend.core.model_loader_interceptor import (
            install_model_loader_hooks,
            uninstall_model_loader_hooks,
        )

        with ThreadPoolExecutor(max_workers=8) as executor:
            parallel_install_results = list(
                executor.map(lambda _: install_model_loader_hooks(), range(32))
            )
        parallel_descriptor = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        parallel_uninstall_result = uninstall_model_loader_hooks()
        after_parallel_uninstall = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )

        plain_init_result = djinn.init(auto_connect=False)
        after_plain_init = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        plain_pool = djinn.get_runtime_state().thread_pool
        asyncio.run(shutdown_runtime())

        import importlib

        djinn_config = importlib.import_module("djinn.config")
        original_get_config = djinn_config.get_config

        def fail_runtime_config():
            raise RuntimeError("forced runtime initialization failure")

        djinn_config.get_config = fail_runtime_config
        failed_init_result = djinn.init(
            auto_connect=False,
            intercept_huggingface=True,
        )
        after_failed_init_auto = inspect.getattr_static(
            FakeAutoModel, "from_pretrained"
        )
        after_failed_init_causal = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        djinn_config.get_config = original_get_config
        retry_init_result = djinn.init(
            auto_connect=False,
            intercept_huggingface=True,
        )
        retry_descriptor = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        retry_initialization_error = runtime_initialization._runtime_state.initialization_error
        asyncio.run(shutdown_runtime())
        final_descriptor = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )

        cancellation_base_result = djinn.init(auto_connect=False)
        cancellation_base_pool = djinn.get_runtime_state().thread_pool
        cancellation_base_pool.shutdown(wait=True)

        import threading

        shutdown_started = threading.Event()
        release_shutdown = threading.Event()

        class BlockingPool:
            def shutdown(self, wait=True):
                shutdown_started.set()
                release_shutdown.wait(timeout=30)

        runtime_initialization._runtime_state.thread_pool = BlockingPool()

        async def cancellation_probe():
            child_started = asyncio.Event()

            async def blocked_init(**kwargs):
                child_started.set()
                await asyncio.Event().wait()

            runtime_initialization._genie_init_async_impl = blocked_init
            task = asyncio.create_task(
                djinn.init_async(
                    server_address="offline-worker:15556",
                    auto_connect=True,
                    intercept_huggingface=True,
                )
            )
            await child_started.wait()
            while not shutdown_started.is_set():
                await asyncio.sleep(0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                release_shutdown.set()
                runtime_initialization._genie_init_async_impl = original_init_impl

        asyncio.run(cancellation_probe())
        after_cancel_auto = inspect.getattr_static(
            FakeAutoModel, "from_pretrained"
        )
        after_cancel_causal = inspect.getattr_static(
            FakeAutoModelForCausalLM, "from_pretrained"
        )
        cancellation_state = runtime_initialization._runtime_state
        server_modules = sorted(
            name for name in sys.modules if name.startswith("djinn.server")
        )

        print("torch_cuda_build=", torch.version.cuda)
        print("cuda_available=", torch.cuda.is_available())
        print("init_status=", init_result.get("status"))
        print(
            "intercept_huggingface=",
            init_result.get("intercept_huggingface"),
        )
        print(
            "hook_installed_on_import=",
            after_import_causal is not before_causal,
        )
        print("hook_installed=", after_causal is not before_causal)
        print("local_loads=", FakeAutoModelForCausalLM.local_loads)
        print("ghost_model=", getattr(model, "_is_ghost_model", False))
        print("ghost_metadata=", metadata)
        print("failed_closed=", failed_closed)
        print("accepted_revision=", accepted_revision)
        print("rejected_revision=", rejected_revision)
        print("rejected_positional_args=", rejected_positional_args)
        print("failed_ghost_construction=", failed_ghost_construction)
        print("rejected_explicit_config=", rejected_explicit_config)
        print("sensitive_options_failed_closed=", sensitive_options_failed_closed)
        print("generate_failed_closed=", generate_failed_closed)
        print("training_failed_closed=", training_failed_closed)
        print(
            "extra_positional_input_failed_closed=",
            extra_positional_input_failed_closed,
        )
        print("idempotent_init=", repeated_pool is first_pool)
        print("conflicting_init_status=", conflicting_init_result.get("status"))
        print("remote_retry_status=", remote_retry_result.get("status"))
        print(
            "descriptors_restored=",
            after_shutdown_auto is before_auto
            and after_shutdown_causal is before_causal,
        )
        print("plain_reinit_status=", plain_init_result.get("status"))
        print("parallel_install_safe=", all(parallel_install_results))
        print("failed_init_status=", failed_init_result.get("status"))
        print("failed_init_error=", failed_init_result.get("error"))
        print(
            "failed_init_rolled_back=",
            after_failed_init_auto is before_auto
            and after_failed_init_causal is before_causal,
        )
        print("retry_init_status=", retry_init_result.get("status"))
        print(
            "cancelled_init_rolled_back=",
            after_cancel_auto is before_auto
            and after_cancel_causal is before_causal
            and cancellation_state.intercept_huggingface is False,
        )
        print("eager_manager_loaded=", eager_manager_loaded)
        print("blocked_server_imports=", blocked_server_imports)
        print("server_modules=", server_modules)

        assert torch.cuda.is_available() is False
        assert after_import_auto is before_auto
        assert after_import_causal is before_causal
        assert init_result.get("status") == "success"
        assert init_result.get("intercept_huggingface") is True
        assert after_auto is not before_auto
        assert after_causal is not before_causal, (
            "first unsupported boundary: djinn.init() left the ordinary "
            "Hugging Face from_pretrained loader unchanged"
        )
        assert FakeAutoModelForCausalLM.local_loads == 0
        assert FakeAutoModel.local_loads == 0
        assert FakeAutoModelForCausalLM.config_builds == 0
        assert FakeAutoModel.config_builds == 0
        assert getattr(model, "_is_ghost_model", False) is True
        assert isinstance(model, torch.nn.Module)
        assert model.training is False
        assert model.eval() is model
        assert metadata["ghost"] is True
        assert metadata["model_id"] == "offline/tiny"
        assert metadata["model_class"] == "transformers.AutoModelForCausalLM"
        assert metadata["task"] == "causal-lm"
        assert model.model.state_dict() == {}
        assert generic_model_failed_closed is True
        assert failed_closed is True
        assert accepted_revision is True
        assert rejected_revision is True
        assert rejected_positional_args is True
        assert failed_ghost_construction is True
        assert rejected_explicit_config is True
        assert sensitive_options_failed_closed is True
        assert generate_failed_closed is True
        assert training_failed_closed is True
        assert extra_positional_input_failed_closed is True
        assert repeated_init_result.get("status") == "success"
        assert repeated_pool is first_pool
        assert after_repeated_init is after_causal
        assert conflicting_init_result.get("status") == "error"
        assert conflicting_init_result.get("initialized") is True
        assert "reconfiguration is unsupported" in conflicting_init_result.get(
            "error", ""
        )
        assert pool_after_conflicting_init is first_pool
        assert remote_retry_result.get("status") == "success"
        assert remote_retry_result.get("server_address") == "offline-worker:15555"
        assert remote_retry_connection_status == "connected"
        assert remote_retry_pool is not first_pool
        assert after_shutdown_auto is before_auto
        assert after_shutdown_causal is before_causal
        assert all(parallel_install_results)
        assert parallel_descriptor is not before_causal
        assert parallel_uninstall_result is True
        assert after_parallel_uninstall is before_causal
        assert djinn.is_initialized() is False
        assert plain_init_result.get("status") == "success"
        assert plain_init_result.get("intercept_huggingface") is False
        assert after_plain_init is before_causal
        assert plain_pool is not first_pool
        assert failed_init_result.get("status") == "error"
        assert failed_init_result.get("initialized") is False
        assert failed_init_result.get("intercept_huggingface") is False
        assert "forced runtime initialization failure" in failed_init_result.get(
            "error", ""
        )
        assert after_failed_init_auto is before_auto
        assert after_failed_init_causal is before_causal
        assert retry_init_result.get("status") == "success"
        assert retry_init_result.get("intercept_huggingface") is True
        assert retry_descriptor is not before_causal
        assert retry_initialization_error is None
        assert final_descriptor is before_causal
        assert after_cancel_auto is before_auto
        assert after_cancel_causal is before_causal
        assert cancellation_state.intercept_huggingface is False
        assert cancellation_state.initialized is False
        assert cancellation_state.initialization_task is None
        assert cancellation_state.initialization_error is None
        assert cancellation_base_result.get("status") == "success"
        assert eager_manager_loaded is False
        assert blocked_server_imports == []
        assert server_modules == []
        """
    )

    completed = _run_client_subprocess(code)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "ordinary public path did not reach a remote ghost model\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    assert "secret-sentinel" not in completed.stdout
    assert "secret-sentinel" not in completed.stderr


def test_explicit_huggingface_interception_fails_if_transformers_is_absent():
    """An unavailable requested loader must be an init error, not a false success."""

    code = textwrap.dedent(
        r"""
        import sys
        from importlib.abc import MetaPathFinder


        blocked_server_imports = []


        class BlockTransformers(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname == "djinn.core.enhanced_model_manager"
                    or fullname == "djinn.server"
                    or fullname.startswith("djinn.server.")
                ):
                    blocked_server_imports.append(fullname)
                    raise ModuleNotFoundError(
                        "client boundary forbids importing " + fullname,
                        name=fullname,
                    )
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ModuleNotFoundError(
                        "test blocks " + fullname,
                        name=fullname,
                    )
                return None


        sys.meta_path.insert(0, BlockTransformers())

        import djinn

        result = djinn.init(
            auto_connect=False,
            intercept_huggingface=True,
        )
        server_modules = sorted(
            name for name in sys.modules if name.startswith("djinn.server")
        )

        print("init_status=", result.get("status"))
        print("initialized=", result.get("initialized"))
        print(
            "intercept_huggingface=",
            result.get("intercept_huggingface"),
        )
        print("error=", result.get("error"))
        print("blocked_server_imports=", blocked_server_imports)
        print("server_modules=", server_modules)

        assert result.get("status") == "error"
        assert result.get("initialized") is False
        assert result.get("intercept_huggingface") is False
        assert "transformers is installed" in result.get("error", "")
        assert djinn.is_initialized() is False
        assert blocked_server_imports == []
        assert server_modules == []
        """
    )

    completed = _run_client_subprocess(code)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "explicit loader enablement did not fail closed\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
