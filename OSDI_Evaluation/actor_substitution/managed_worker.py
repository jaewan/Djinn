"""Install evaluation-only observers, then run the normal production launcher."""
import os
import runpy
import sys

from .managed_hooks import HookState, install_supervisor, install_worker


def main():
    role = "worker" if "--worker-child" in sys.argv else "supervisor"
    state = HookState(os.environ["DJINN_ACTOR_STUDY_DIRECTORY"], role)
    if role == "worker":
        install_worker(state)
    else:
        install_supervisor(state, "OSDI_Evaluation.actor_substitution.managed_worker")
    if os.environ.get("DJINN_ACTOR_GPU_DIAGNOSTIC") == "1" and role == "worker":
        from .gpu_observer import install_managed
        install_managed(state)
    state.start_control()
    runpy.run_module("djinn.server.server_main", run_name="__main__")


if __name__ == "__main__":
    main()
