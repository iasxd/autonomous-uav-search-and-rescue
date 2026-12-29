"""Procedural asset sanity checks: closed primitives must face outward
(Gazebo culls back faces, so inverted triangles would render as holes)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

from procgen.meshes import blob, box, frustum, jagged_wall, signed_volume  # noqa: E402


def test_box_outward():
    assert signed_volume(box(2, 3, 4)) > 23.9


def test_frustum_outward():
    assert signed_volume(frustum(1.0, 0.5, 2.0, segs=16)) > 0


def test_blob_outward():
    assert signed_volume(blob(1, 1, 1, amp=0.2, seed=3)) > 0
    assert signed_volume(blob(1, 1, 0.6, amp=0.3, seed=4, hemisphere=True)) > 0


def test_jagged_wall_outward():
    assert signed_volume(jagged_wall(5.0, 0.2, [1.0, 2.0, 0.5, 1.5, 2.2])) > 0


def test_generated_world_is_valid_xml():
    import xml.dom.minidom as md
    pkg = os.path.join(os.path.dirname(__file__), '..')
    md.parse(os.path.join(pkg, 'worlds', 'disaster_zone.sdf'))
    md.parse(os.path.join(pkg, 'models', 'x500_relief', 'model.sdf'))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
