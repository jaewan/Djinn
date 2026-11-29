from OSDI_Evaluation.resubmission_pilot.run_guarded import owned_descendant, process_identity


def put(root, pid, parent, birth):
    path = root / str(pid)
    path.mkdir()
    fields = ['S', str(parent)] + ['0'] * 17 + [str(birth)]
    (path / 'stat').write_text(f'{pid} (worker with spaces) ' + ' '.join(fields))


def test_supervisor_descendant_is_owned_but_peer_is_not(tmp_path):
    put(tmp_path, 101, 1, 10)
    put(tmp_path, 102, 101, 11)
    put(tmp_path, 103, 102, 12)
    put(tmp_path, 201, 1, 13)
    assert process_identity(103, tmp_path) == (102, 12)
    assert owned_descendant(103, 101, tmp_path)
    assert not owned_descendant(201, 101, tmp_path)
    assert not owned_descendant(999, 101, tmp_path)


def test_reparented_worker_and_cycle_are_not_fresh_ownership(tmp_path):
    put(tmp_path, 103, 1, 12)
    put(tmp_path, 201, 202, 13)
    put(tmp_path, 202, 201, 14)
    assert not owned_descendant(103, 101, tmp_path)
    assert not owned_descendant(201, 101, tmp_path)
