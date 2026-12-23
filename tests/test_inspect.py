import json

import pytest

from conftest import CUBE_CORNERS, CUBE_FACES
from foundry3d.cli import main
from foundry3d.errors import FoundryError
from foundry3d.inspect_glb import inspect_glb, link_occlusion, read_glb, write_glb


def test_closed_cube_passes(cube_glb):
    report = inspect_glb(cube_glb)
    assert report['passed'] and report['watertight'] and report['grounded']
    assert (report['triangles'], report['vertices'], report['solids']) == (12, 8, 1)
    assert report['nonManifoldEdges'] == 0 and report['insideOutSolids'] == 0 and report['misorientedEdges'] == 0
    assert report['size'] == [1.0, 1.0, 1.0] and report['zMin'] == 0.0
    assert report['volume'] == pytest.approx(1.0)
    assert [t['roles'] for t in report['textures']] == [['baseColor'], ['metallicRoughness'], ['normal']]
    assert report['textures'][0]['width'] == 16
    assert report['vramEstimateMB']['total'] > 0


def test_tangents_are_reported_and_counted_in_the_geometry_estimate(glb_factory):
    bare = inspect_glb(glb_factory('bare.glb'))
    tangent = inspect_glb(glb_factory('tangent.glb', tangents=True))
    assert bare['hasTangents'] is False and tangent['hasTangents'] is True
    assert tangent['passed'] and tangent['triangles'] == 12 and tangent['vertices'] == 8
    assert tangent['vramEstimateMB']['geometry'] > bare['vramEstimateMB']['geometry']


def test_tangents_count_only_when_every_triangle_primitive_has_them(glb_factory):
    path = glb_factory('mixed.glb', tangents=True)
    document, binary = read_glb(path)
    document['meshes'][0]['primitives'].append({'attributes': {'POSITION': 0}, 'indices': 1, 'material': 0})
    write_glb(path, document, binary)
    assert inspect_glb(path)['hasTangents'] is False


def test_vertices_split_at_seams_are_welded_before_counting_edges(glb_factory):
    report = inspect_glb(glb_factory(split=True))
    assert report['passed'] and report['vertices'] == 8 and report['nonManifoldEdges'] == 0


def test_a_missing_face_is_reported(glb_factory):
    report = inspect_glb(glb_factory(faces=CUBE_FACES[:-1]))
    assert not report['passed'] and report['nonManifoldEdges'] == 3
    assert any('non-manifold' in p for p in report['problems'])


def test_an_inside_out_solid_is_reported(glb_factory):
    report = inspect_glb(glb_factory(faces=[(a, c, b) for a, b, c in CUBE_FACES]))
    assert report['insideOutSolids'] == 1 and not report['passed']


def test_one_flipped_face_is_a_winding_fault(glb_factory):
    faces = [CUBE_FACES[0][::-1]] + CUBE_FACES[1:]
    assert inspect_glb(glb_factory(faces=faces))['misorientedEdges'] > 0


def test_a_floating_mesh_is_not_grounded(glb_factory):
    report = inspect_glb(glb_factory(lift=0.25))
    assert not report['grounded'] and report['zMin'] == 0.25 and not report['passed']


def test_two_separate_cubes_count_as_two_solids(glb_factory):
    corners = CUBE_CORNERS + [(x + 3.0, y, z) for x, y, z in CUBE_CORNERS]
    faces = CUBE_FACES + [(a + 8, b + 8, c + 8) for a, b, c in CUBE_FACES]
    report = inspect_glb(glb_factory(corners=corners, faces=faces))
    assert report['solids'] == 2 and report['passed']


def test_occlusion_is_linked_to_the_packed_texture(cube_glb):
    assert link_occlusion(cube_glb) == 1
    document, _ = read_glb(cube_glb)
    assert document['materials'][0]['occlusionTexture']['index'] == 1
    assert link_occlusion(cube_glb) == 0
    report = inspect_glb(cube_glb)
    assert report['materials'][0]['occlusionTexture'] and report['passed']
    assert report['textures'][1]['roles'] == ['metallicRoughness', 'occlusion']


def test_not_a_glb_is_refused(tmp_path):
    bad = tmp_path / 'bad.glb'
    bad.write_bytes(b'not a model at all, just some text')
    with pytest.raises(FoundryError):
        inspect_glb(bad)


def test_cli_inspect_json_is_one_document(cube_glb, capsys):
    assert main(['inspect', str(cube_glb), '--json']) == 0
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report['ok'] and report['triangles'] == 12 and out.err == ''


def test_cli_inspect_fails_on_an_open_mesh(glb_factory, capsys):
    assert main(['inspect', str(glb_factory(faces=CUBE_FACES[:-1])), '--json']) == 1
    assert json.loads(capsys.readouterr().out)['ok'] is False


def test_cli_inspect_of_a_missing_file_is_a_json_error(tmp_path, capsys):
    assert main(['inspect', str(tmp_path / 'absent.glb'), '--json']) == 1
    out = json.loads(capsys.readouterr().out)
    assert out['ok'] is False and out['error'] == 'FoundryError'


def test_cli_inspect_text_report(cube_glb, capsys):
    assert main(['inspect', str(cube_glb)]) == 0
    out = capsys.readouterr().out
    assert 'PASS' in out and 'non-manifold edges' in out and 'VRAM estimate' in out
