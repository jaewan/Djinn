from __future__ import annotations

import json
from dataclasses import replace

import pytest

from djinn.fabric.recovery_model import (
    ExecutionGrant,
    RecoveryModelError,
    RecoveryOutcome,
    StateDurability,
    TransferCommand,
    TransferPhase,
    WorkerId,
    apply_transfer_command,
    command_envelope,
    expected_transfer_command,
    inject_worker_crash,
    recover_worker_failure,
)
from djinn.fabric.transfer_adapter import (
    CommandDisposition,
    InjectedFault,
    TransferAdapterError,
    TransferReconciliationDriver,
    enumerate_adapter_fault_scenarios,
)


FAULT_COMMANDS = (
    TransferCommand.RESERVE_TARGET,
    TransferCommand.COPY_TARGET,
    TransferCommand.VERIFY_TARGET,
    TransferCommand.FENCE_SOURCE,
    TransferCommand.COMMIT_METADATA,
    TransferCommand.ACTIVATE_TARGET,
    TransferCommand.CLEAN_SOURCE,
)

WORKER_COMMANDS = tuple(
    command
    for command in FAULT_COMMANDS
    if command != TransferCommand.COMMIT_METADATA
)


def make_driver():
    driver = TransferReconciliationDriver.create(StateDurability.VOLATILE)
    driver.begin()
    return driver


def advance_to(driver, command):
    while expected_transfer_command(driver.state) != command:
        step = driver.step()
        assert step.execution.acknowledged
        driver.assert_safe()


def assert_committed(driver):
    assert driver.state.phase == TransferPhase.READY
    assert driver.state.outcome == RecoveryOutcome.MOVE_COMMITTED
    assert driver.state.owner == WorkerId.B
    assert driver.state.executable_workers() == (WorkerId.B,)
    assert driver.physical_executable_workers() == (WorkerId.B,)
    assert driver.belief_allocation_units() == 1
    assert driver.physical_allocation_units() == 1
    assert driver.cleanup_debt_units == 0
    assert driver.uncertain_allocation_units == 0
    assert driver.accounted_allocation_units == 1
    driver.assert_safe()


def test_normal_driver_reconciles_every_command_once():
    driver = make_driver()
    steps = driver.run_to_completion()
    assert tuple(step.execution.command for step in steps) == tuple(TransferCommand)
    assert all(step.execution.disposition == CommandDisposition.APPLIED for step in steps)
    assert_committed(driver)


@pytest.mark.parametrize("command", FAULT_COMMANDS)
@pytest.mark.parametrize(
    "fault,first_disposition",
    [
        (InjectedFault.FAIL_BEFORE_EFFECT, CommandDisposition.FAILED_BEFORE_EFFECT),
        (InjectedFault.DROP_ACK_AFTER_EFFECT, CommandDisposition.ACK_LOST),
    ],
)
def test_failure_and_ack_loss_at_every_transfer_boundary_reconcile_once(
    command, fault, first_disposition
):
    driver = make_driver()
    advance_to(driver, command)
    phase_before = driver.state.phase
    driver.adapter.inject_once(command, fault)

    first = driver.step()
    assert first.execution.disposition == first_disposition
    assert first.phase_before == phase_before
    assert first.phase_after == phase_before
    assert not first.model_advanced
    assert len(driver.physical_executable_workers()) <= 1
    driver.assert_safe()
    if fault == InjectedFault.FAIL_BEFORE_EFFECT:
        assert first.execution.effect_count == 0
        assert driver.uncertain_command is None
    else:
        assert first.execution.effect_count == 1
        assert driver.uncertain_command == command
        assert driver.physical_allocation_units() <= driver.accounted_allocation_units
        if command == TransferCommand.RESERVE_TARGET:
            assert first.uncertain_allocation_units == 1
            assert first.accounted_allocation_units == 2
        if command == TransferCommand.CLEAN_SOURCE:
            assert driver.cleanup_debt_units == 1

    replay = driver.step()
    assert replay.execution.disposition == (
        CommandDisposition.APPLIED
        if fault == InjectedFault.FAIL_BEFORE_EFFECT
        else CommandDisposition.REPLAYED
    )
    assert replay.execution.effect_count == 1
    assert driver.uncertain_command is None
    driver.assert_safe()
    driver.run_to_completion()
    assert_committed(driver)


@pytest.mark.parametrize("command", WORKER_COMMANDS)
def test_worker_unreachability_persists_until_explicit_resolution(command):
    driver = make_driver()
    advance_to(driver, command)
    phase_before = driver.state.phase
    worker_id = driver.adapter.participant_for(command)
    assert worker_id is not None
    driver.adapter.inject_once(command, InjectedFault.UNREACHABLE_BEFORE_EFFECT)

    blocked = driver.step()
    assert blocked.execution.disposition == CommandDisposition.RECOVERY_BLOCKED
    assert blocked.phase_after == phase_before
    assert not blocked.model_advanced
    assert driver.state.blocked_on == worker_id
    assert blocked.execution.effect_count == 0
    driver.assert_safe()
    if command == TransferCommand.CLEAN_SOURCE:
        assert driver.cleanup_debt_units == 1
    with pytest.raises(RecoveryModelError, match="recovery_blocked"):
        driver.step()

    driver.resolve_reachable(worker_id)
    applied = driver.step()
    assert applied.execution.disposition == CommandDisposition.APPLIED
    assert applied.execution.effect_count == 1
    driver.run_to_completion()
    assert_committed(driver)


def test_activation_ack_loss_never_exposes_two_physical_grants():
    driver = make_driver()
    advance_to(driver, TransferCommand.ACTIVATE_TARGET)
    assert driver.physical_executable_workers() == ()
    driver.adapter.inject_once(
        TransferCommand.ACTIVATE_TARGET,
        InjectedFault.DROP_ACK_AFTER_EFFECT,
    )
    lost = driver.step()
    assert lost.execution.disposition == CommandDisposition.ACK_LOST
    assert driver.state.phase == TransferPhase.METADATA_COMMITTED
    assert driver.state.executable_workers() == ()
    assert driver.physical_executable_workers() == (WorkerId.B,)
    driver.assert_safe()

    replay = driver.step()
    assert replay.execution.disposition == CommandDisposition.REPLAYED
    assert driver.state.phase == TransferPhase.TARGET_ACTIVATED
    assert driver.state.executable_workers() == (WorkerId.B,)
    driver.assert_safe()


def test_cleanup_ack_loss_is_explicit_debt_until_receipt_replay():
    driver = make_driver()
    advance_to(driver, TransferCommand.CLEAN_SOURCE)
    assert driver.belief_allocation_units() == 2
    assert driver.physical_allocation_units() == 2
    driver.adapter.inject_once(
        TransferCommand.CLEAN_SOURCE,
        InjectedFault.DROP_ACK_AFTER_EFFECT,
    )

    lost = driver.step()
    assert lost.execution.disposition == CommandDisposition.ACK_LOST
    assert driver.cleanup_debt_units == 1
    assert driver.belief_allocation_units() == 2
    assert driver.physical_allocation_units() == 1

    replay = driver.step()
    assert replay.execution.disposition == CommandDisposition.REPLAYED
    assert driver.cleanup_debt_units == 0
    assert driver.belief_allocation_units() == 1
    assert driver.physical_allocation_units() == 1


def test_completed_old_phase_replay_is_effect_free_after_later_progress():
    driver = make_driver()
    reserve = driver.step()
    copy = driver.step()
    assert reserve.execution.effect_count == 1
    assert copy.execution.effect_count == 1
    phase_before = driver.state.phase

    replay = driver.step(TransferCommand.RESERVE_TARGET)
    assert replay.execution.disposition == CommandDisposition.REPLAYED
    assert replay.execution.effect_count == 1
    assert replay.phase_after == phase_before
    assert not replay.model_advanced
    driver.assert_safe()


def test_adapter_rejects_conflicting_envelope_before_any_effect():
    driver = make_driver()
    envelope = command_envelope(driver.state, TransferCommand.RESERVE_TARGET)
    prospective = apply_transfer_command(driver.state, envelope)
    conflicting = replace(envelope, transfer_id="conflicting-transfer")
    with pytest.raises(TransferAdapterError, match="conflicts"):
        driver.adapter.execute(conflicting, prospective)
    assert driver.adapter.workers[WorkerId.B].effects[TransferCommand.RESERVE_TARGET] == 0


def test_worker_rejects_grants_bound_to_other_worker_process_or_version():
    driver = make_driver()
    source = driver.adapter.workers[WorkerId.A]
    grant = source.replica.active_grant
    assert grant is not None
    assert source.accepts_grant(grant)
    assert not source.accepts_grant(replace(grant, worker_id=WorkerId.B))
    assert not source.accepts_grant(replace(grant, worker_process_epoch=2))
    assert not source.accepts_grant(replace(grant, state_version=2))
    assert not source.accepts_grant(replace(grant, authority_epoch=2))
    assert not source.accepts_grant(
        ExecutionGrant("new-id", WorkerId.A, 1, 1, 1)
    )


def test_fault_scenario_serialization_is_deterministic():
    def run():
        driver = make_driver()
        driver.adapter.inject_once(
            TransferCommand.VERIFY_TARGET,
            InjectedFault.DROP_ACK_AFTER_EFFECT,
        )
        advance_to(driver, TransferCommand.VERIFY_TARGET)
        first = driver.step().as_dict()
        second = driver.step().as_dict()
        driver.run_to_completion()
        return json.dumps(
            {"steps": [first, second], "final": driver.as_dict()},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()

    assert run() == run()


@pytest.mark.parametrize("command", FAULT_COMMANDS)
@pytest.mark.parametrize("crashed_worker", tuple(WorkerId))
def test_confirmed_crash_composes_with_one_uncertain_command(
    command, crashed_worker
):
    driver = make_driver()
    advance_to(driver, command)
    driver.adapter.inject_once(command, InjectedFault.DROP_ACK_AFTER_EFFECT)
    lost = driver.step()
    assert lost.execution.disposition == CommandDisposition.ACK_LOST

    expected_base = driver.state
    participant = driver.adapter.participant_for(command)
    if participant is None or participant != crashed_worker:
        envelope = command_envelope(expected_base, command)
        expected_base = apply_transfer_command(expected_base, envelope)
    expected = recover_worker_failure(
        inject_worker_crash(expected_base, crashed_worker)
    )

    assert driver.confirm_crash(crashed_worker) == expected.outcome
    assert driver.state == expected
    assert driver.uncertain_command is None
    assert driver.confirmed_crash_count == 1
    assert len(driver.physical_executable_workers()) <= 1
    assert driver.physical_allocation_units() == driver.belief_allocation_units()
    driver.assert_safe()
    with pytest.raises(TransferAdapterError, match="one confirmed crash"):
        driver.confirm_crash(
            WorkerId.B if crashed_worker == WorkerId.A else WorkerId.A
        )


@pytest.mark.parametrize("command", WORKER_COMMANDS)
def test_confirmed_crash_resolves_matching_unreachability(command):
    driver = make_driver()
    advance_to(driver, command)
    worker_id = driver.adapter.participant_for(command)
    assert worker_id is not None
    driver.adapter.inject_once(command, InjectedFault.UNREACHABLE_BEFORE_EFFECT)
    driver.step()
    assert driver.state.blocked_on == worker_id
    outcome = driver.confirm_crash(worker_id)
    assert outcome != RecoveryOutcome.NONE
    assert driver.state.blocked_on is None
    assert driver.confirmed_crash_count == 1
    driver.assert_safe()


def test_crash_of_other_worker_does_not_erase_unresolved_partition():
    driver = make_driver()
    driver.adapter.inject_once(
        TransferCommand.RESERVE_TARGET,
        InjectedFault.UNREACHABLE_BEFORE_EFFECT,
    )
    driver.step()
    before = driver.as_dict()
    with pytest.raises(RecoveryModelError, match="uncertainty and another crash"):
        driver.confirm_crash(WorkerId.A)
    assert driver.as_dict() == before


def test_surviving_uncertain_effect_without_receipt_fails_closed():
    driver = make_driver()
    advance_to(driver, TransferCommand.VERIFY_TARGET)
    envelope = command_envelope(driver.state, TransferCommand.VERIFY_TARGET)
    driver.adapter.inject_once(
        TransferCommand.VERIFY_TARGET,
        InjectedFault.DROP_ACK_AFTER_EFFECT,
    )
    driver.step()
    assert driver.adapter.receipt_available(envelope)
    driver.adapter.workers[WorkerId.B].receipts.pop(envelope)
    before = driver.as_dict()
    with pytest.raises(TransferAdapterError, match="no replayable receipt"):
        driver.confirm_crash(WorkerId.A)
    assert driver.as_dict() == before


def test_complete_adapter_fault_matrix_is_unique_and_reconciled():
    scenarios = enumerate_adapter_fault_scenarios()
    assert len(scenarios) == 20
    assert len({(item.command, item.fault) for item in scenarios}) == 20
    assert sum(
        item.first_step.execution.disposition == CommandDisposition.FAILED_BEFORE_EFFECT
        for item in scenarios
    ) == 7
    assert sum(
        item.first_step.execution.disposition == CommandDisposition.ACK_LOST
        for item in scenarios
    ) == 7
    assert sum(
        item.first_step.execution.disposition == CommandDisposition.RECOVERY_BLOCKED
        for item in scenarios
    ) == 6
    for item in scenarios:
        assert item.final_belief_allocation_units == 1
        assert item.final_physical_allocation_units == 1
        assert item.final_cleanup_debt_units == 0
        assert item.final_uncertain_allocation_units == 0
        assert item.final_accounted_allocation_units == 1
        assert item.final_physical_executable_workers == (WorkerId.B,)
