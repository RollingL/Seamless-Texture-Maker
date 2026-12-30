"""错开拼接：遇到节疤时细条不能把它切碎。"""
import numpy as np

from seamless import seam


def test_fibre_strips_go_around_a_knot():
    rng = np.random.default_rng(0)
    cost = rng.uniform(0.5, 1.5, (600, 300)).astype(np.float32)
    y, x = np.mgrid[0:600, 0:300]
    knot = np.hypot((x - 150) / 1.2, y - 300) < 60
    cost[knot] += 8
    path = seam._fibres(cost, 60)
    inside = [knot[r, c] for r, c in enumerate(path)]
    assert np.mean(inside) < 0.02                       # 接缝不穿过节疤
    side = path[250:350] < 150
    assert side.all() or not side.any()                 # 整个节疤都在接缝的同一侧，没有被切成几段
    assert len(np.unique(path)) > 8                     # 别处仍然错落有致


def test_running_argmin():
    v = np.array([3, 1, 2, 1, 0, 5.0])
    k = seam._running_argmin(v)
    assert (v[k] == np.minimum.accumulate(v)).all() and (k <= np.arange(6)).all()
