from scripts.asplos_fleet_fanout import _supervised_server_code


def test_generated_supervisor_launcher_is_valid_python():
    source = _supervised_server_code()
    compile(source, "<asplos-fleet-supervisor>", "exec")
    assert 'Path(os.environ["RUN_DIR"], "server_ready")' in source
    assert 'await supervisor.start()' in source
    assert 'await supervisor.wait_until_stopped()' in source
