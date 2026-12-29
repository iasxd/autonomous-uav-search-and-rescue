"""OdometryBuffer must map image stamps (sim clock) onto PX4 timestamps (agent wall clock)."""
from types import SimpleNamespace

from disaster_relief_uav.common import OdometryBuffer


def odom(ts_us, x):
    return SimpleNamespace(timestamp=ts_us, timestamp_sample=ts_us, position=(x, 0.0, -15.0),
                           q=(1.0, 0.0, 0.0, 0.0), velocity=(3.5, 0.0, 0.0))


def test_lookup_uses_receive_clock_offset():
    buf = OdometryBuffer()
    wall0, sim0 = 1_796_846_406_000_000, 50_000_000   # PX4 (wall) vs sim time bases
    for k in range(100):                               # 100 Hz, x = 0.035 m per sample
        latency = 3_000 if k % 7 else 1_000            # jittery delivery; min is the true offset
        buf.add(odom(wall0 + k * 10_000, k * 0.035), recv_us=sim0 + k * 10_000 + latency)
    pos, _q, _v = buf.lookup(sim0 + 500_000 + 1_000)   # image captured at sample 50
    assert abs(pos[0] - 50 * 0.035) < 1e-9


def test_without_receive_time_lookup_is_by_px4_stamp():
    buf = OdometryBuffer()
    for k in range(10):
        buf.add(odom(1_000_000 + k * 10_000, float(k)))
    assert buf.lookup(1_030_000)[0][0] == 3.0
    assert buf.lookup(9_000_000)[0][0] == 9.0          # far away -> latest sample


def test_time_base_reset_clears_offset():
    buf = OdometryBuffer()
    buf.add(odom(1_000_000_000, 0.0), recv_us=50_000_000)
    buf.add(odom(5_000_000, 1.0), recv_us=60_000_000)  # PX4 restarted
    assert buf.offset_us == 55_000_000
