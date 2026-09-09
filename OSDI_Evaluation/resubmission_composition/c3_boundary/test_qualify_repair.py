"""CPU gates for exact moved test population and non-vacuous JUnit reading."""
import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import pytest
from . import qualify_repair as run


def test_cpu_gpu_reclassification_is_exact_not_absolute_deselection():
    cmd = run.cpu_command(Path('/tmp/not_written.xml'))
    selected = {arg.removeprefix('--deselect=') for arg in cmd if arg.startswith('--deselect=')}
    expected = {'tests/test_capability_policy.py::' + name for name in (
        'test_receipt_names_the_overloads_decisions_level_and_digest', 'test_receipt_records_a_refusal')}
    assert selected == expected
    assert {str(Path(item.split('::')[0]).relative_to(run.REPO)) + '::' + item.split('::')[1]
            for item in run.RECLASSIFIED_GPU_TESTS} == expected
    assert set(run.RECLASSIFIED_GPU_TESTS) <= set(run.GPU_TESTS)
    tree=ast.parse((run.REPO/'tests/test_capability_policy.py').read_text())
    names={node.name for node in tree.body if isinstance(node,ast.FunctionDef)}
    assert {item.split('::')[1] for item in expected} <= names


def xml_witness(tmp_path, mutation=None):
    root=ET.Element('testsuites')
    suite=ET.SubElement(root,'testsuite',tests='6',failures='0',errors='0',skipped='0')
    for cls,name in sorted(run.GPU_INVENTORY):
        ET.SubElement(suite,'testcase',classname=cls,name=name)
    if mutation is not None:
        mutation(suite)
    path=tmp_path/'tests.xml'
    ET.ElementTree(root).write(path)
    return path


def test_actual_gpu_inventory_is_required(tmp_path):
    assert run.junit(xml_witness(tmp_path),6)['passed']==6


def test_recomputed_gate_is_identical_after_json_serialization(tmp_path):
    tests=run.junit(xml_witness(tmp_path),6)
    assert json.loads(json.dumps(tests))==tests


@pytest.mark.parametrize('mutation',[
    lambda s:s.remove(s[0]),
    lambda s:s[0].set('name','unrelated_test'),
    lambda s:s[0].set('classname','unrelated_module'),
    lambda s:s[0].attrib.update(s[1].attrib),
    lambda s:ET.SubElement(s[0],'skipped'),
    lambda s:ET.SubElement(s[0],'failure'),
    lambda s:ET.SubElement(s[0],'error'),
    lambda s:s.set('failures','1'),
    lambda s:s.set('errors','1'),
    lambda s:s.set('skipped','1'),
])
def test_wrong_or_nonpassing_inventory_refuses(tmp_path,mutation):
    with pytest.raises(ValueError):
        run.junit(xml_witness(tmp_path,mutation),6)
