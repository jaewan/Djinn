# Djinn overview

GPU-free Python clients retain logical tensor state and program decisions while
shared workers execute admitted tensor operations and manage physical backing.
The current route uses explicit sessions/regions, alias-aware state, completion
custody and bounded placement/delivery. It does not promise arbitrary unmodified
PyTorch, active compute scaling or durable recovery.

Read [current status](DJINN_CURRENT_STATUS.md), [the implementation plan](DJINN_IMPLEMENTATION_PLAN.md)
and [deployment profiles](CONSOLIDATED_PROFILES_20260922.md).
