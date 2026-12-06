"""Offline oracle for ordinary invocation of an intercepted model.

The subprocess uses the production ghost, fingerprint, manager-registration,
and wrapper paths.  Only the network coordinator is replaced: its double
records the descriptor that production registration selected and returns a
deterministic structured result.  This keeps the oracle independent of a
worker, model cache, GPU, and network while still making an accidental
``state_dict()`` registration fatal.
"""

import os
import subprocess
import sys
import textwrap

import pytest


def _run_client_subprocess(code: str, inline: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["DJINN_CLIENT_INLINE_LOOP"] = inline
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


@pytest.mark.parametrize("inline", ["1", "0"], ids=["inline-default", "bridge-only"])
def test_ordinary_wrapper_invocation_is_running_loop_safe_and_metadata_only(inline):
    """An ordinary model call must await remote execution without local weights.

    Ownership contract (decided 6 Dec 2026): registration, connection setup,
    lease renewal and model-step sessions run on the bridge thread. A hot-path
    invocation of an already registered model runs on the caller's thread on a
    private per-thread loop (DJINN_CLIENT_INLINE_LOOP, default on). With
    DJINN_CLIENT_INLINE_LOOP=0 every coordinator operation is on the bridge.
    """

    code = r"""
        import asyncio
        import importlib.machinery
        import sys
        import threading
        import types
        from importlib.abc import MetaPathFinder

        import torch


        blocked_server_imports = []


        class BlockServerImports(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "djinn.server" or fullname.startswith("djinn.server."):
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
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                return {"model_id": model_id, "vocab_size": 32}


        class FakeAutoModel(torch.nn.Module):
            local_loads = 0

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                cls.local_loads += 1
                raise AssertionError("the original local loader must not run")


        class FakeAutoModelForCausalLM(FakeAutoModel):
            local_loads = 0


        fake_transformers.AutoConfig = FakeAutoConfig
        fake_transformers.AutoModel = FakeAutoModel
        fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
        sys.modules["transformers"] = fake_transformers
        sys.meta_path.insert(0, BlockServerImports())

        import djinn
        from djinn.core.coordinator import DjinnCoordinator
        from djinn.core.ghost_loader import HuggingFaceGhostModel
        from djinn.core.secure_serializer import SecureSerializer
        from djinn.wire.transport.protocol import MessageType
        import djinn.core.coordinator as coordinator_module
        import djinn.core.enhanced_model_manager as manager_module


        events = []
        state_dict_calls = 0


        def forbidden_state_dict(self, *args, **kwargs):
            global state_dict_calls
            state_dict_calls += 1
            raise AssertionError("ghost registration attempted weight serialization")


        HuggingFaceGhostModel.state_dict = forbidden_state_dict


        class OfflineCoordinator:
            # Exercise the production descriptor-versus-state_dict branch.
            register_remote_model = DjinnCoordinator.register_remote_model

            def _get_server_address(self):
                return "offline-worker:15555"

            # Borrows the production register_remote_model above, so it must
            # accept the deadline keywords that call site passes. Pinning the
            # old three-argument signature is what made this double raise
            # TypeError once registration gained an explicit budget.
            async def _send_tcp_request(self, server_address, message_type, payload,
                                        **deadlines):
                await asyncio.sleep(0)
                request = SecureSerializer.deserialize_request(payload)
                assert server_address == "offline-worker:15555"
                assert message_type == MessageType.REGISTER_MODEL
                assert request["ghost"] is True
                assert request["model_id"] == "offline/tiny"
                assert request["descriptor"]["ghost"] is True
                assert request["weight_ids"] == []
                assert "weights_binary" not in request
                events.append(
                    (
                        "register_ghost",
                        request["model_id"],
                        request["fingerprint"],
                        threading.get_ident(),
                    )
                )
                response = SecureSerializer.serialize_response({"status": "success"})
                return MessageType.REGISTER_MODEL, response

            async def execute_remote_model(
                self,
                *,
                fingerprint,
                inputs,
                profile_id,
                qos_class,
                deadline_ms,
                return_metrics,
                semantic_hints,
            ):
                await asyncio.sleep(0)
                events.append(
                    (
                        "execute",
                        sorted(inputs),
                        fingerprint,
                        threading.get_ident(),
                    )
                )
                result = {
                    "logits": inputs["input_ids"].to(torch.float32) + 10,
                    "attention_mask": inputs["attention_mask"],
                }
                return result, {"source": "offline-coordinator"}

        INLINE = __import__("os").environ["DJINN_CLIENT_INLINE_LOOP"] != "0"
        coordinator_module.set_coordinator(OfflineCoordinator())
        manager_module._global_manager = None
        application_thread_id = threading.get_ident()


        def ordinary_application():
            init_result = djinn.init(
                auto_connect=False,
                intercept_huggingface=True,
            )
            model = FakeAutoModelForCausalLM.from_pretrained("offline/tiny")

            async def invoke_from_existing_application_loop():
                return model(
                    torch.tensor([[1, 2, 3]]),
                    attention_mask=torch.tensor([[1, 1, 1]]),
                )

            output = asyncio.run(invoke_from_existing_application_loop())
            return init_result, model, output


        init_result, model, output = ordinary_application()
        sync_output = model(
            input_ids=torch.tensor([[4, 5]]),
            attention_mask=torch.tensor([[1, 1]]),
        )
        try:
            model(
                torch.tensor([[6]]),
                input_ids=torch.tensor([[7]]),
            )
        except RuntimeError as exc:
            duplicate_input_failed_closed = "both positionally and by keyword" in str(
                exc
            )
        else:
            duplicate_input_failed_closed = False

        registered = manager_module._global_manager.registered_models
        fingerprints = list(registered)
        server_modules = sorted(
            name for name in sys.modules if name.startswith("djinn.server")
        )

        from djinn.backend.runtime.initialization import shutdown as shutdown_runtime

        asyncio.run(shutdown_runtime())
        live_bridge_threads = [
            thread.name
            for thread in threading.enumerate()
            if thread.name == "djinn-model-invocation"
        ]

        print("init_status=", init_result.get("status"))
        print("local_loads=", FakeAutoModelForCausalLM.local_loads)
        print("state_dict_calls=", state_dict_calls)
        print("events=", events)
        print("registered_fingerprints=", fingerprints)
        print("output=", output)
        print("sync_output=", sync_output)
        print("duplicate_input_failed_closed=", duplicate_input_failed_closed)
        print("live_bridge_threads_after_shutdown=", live_bridge_threads)
        print("blocked_server_imports=", blocked_server_imports)
        print("server_modules=", server_modules)

        assert init_result.get("status") == "success"
        assert FakeAutoModelForCausalLM.local_loads == 0
        assert state_dict_calls == 0
        assert [event[0] for event in events] == [
            "register_ghost",
            "execute",
            "execute",
        ]
        assert events[0][-1] != application_thread_id
        if INLINE:
            # The first call registers the model, so it runs on the bridge;
            # the second call, of a registered model, runs inline.
            assert events[1][-1] == events[0][-1]
            assert events[2][-1] == application_thread_id
        else:
            assert {event[-1] for event in events} == {events[0][-1]}
        assert len(fingerprints) == 1
        assert registered[fingerprints[0]]["model"] is model.model
        assert registered[fingerprints[0]]["ghost_metadata"]["ghost"] is True
        assert torch.equal(
            output["logits"],
            torch.tensor([[11.0, 12.0, 13.0]]),
        )
        assert torch.equal(
            output["attention_mask"],
            torch.tensor([[1, 1, 1]]),
        )
        assert torch.equal(
            sync_output["logits"],
            torch.tensor([[14.0, 15.0]]),
        )
        assert duplicate_input_failed_closed is True
        assert live_bridge_threads == []
        assert blocked_server_imports == []
        assert server_modules == []
    """

    completed = _run_client_subprocess(code, inline)

    print(completed.stdout, end="")

    assert completed.returncode == 0, (
        "ordinary invocation did not complete through metadata-only registration\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
