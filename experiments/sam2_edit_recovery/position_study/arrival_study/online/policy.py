"""Admission at a predictor reload. Only the information available at dispatch is passed in."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    cap_mib: int
    alice_live: bool
    alice_ready: bool


def admission(rule, observation):
    if rule in ("hold", "drain"):
        return rule
    if rule not in ("capacity", "online"):
        raise ValueError(f"unknown admission rule {rule}")
    if observation.alice_live and observation.cap_mib < 1000:
        return "drain"
    if rule == "online" and observation.alice_ready:
        return "drain"
    return "hold"
