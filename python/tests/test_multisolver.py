"""The bindings on problems whose answers are known. Each check has a control: the same check on a wrong input fails."""

import math
import pathlib
import re

import mpmath as mp
import multisolver as ms
import numpy as np
import pytest

mp.mp.dps = 150


README = pathlib.Path(__file__).parent.parent / "README.md"


def value(parts):
    """the exact sum of a number's parts"""
    return mp.fsum(mp.mpf(float(p)) for p in parts)


def split(x, n):
    """the n parts of an mpmath number"""
    out = []
    for _ in range(n):
        out.append(float(x))
        x -= mp.mpf(out[-1])
    return out


def squares(targets, seen=None):
    """z_i^2 = targets_i with the residual exact to the parts of z, and its Jacobian in float64 or in full"""

    def residual(z):
        if seen is not None:
            seen.append(z.shape)
        cols = [split(value(z[:, i]) ** 2 - t, z.shape[0]) for i, t in enumerate(targets)]
        return np.array(cols).T

    def jacobian(z):
        j = np.zeros((z.shape[0], len(targets), len(targets)))
        for i in range(len(targets)):
            j[:, i, i] = 2 * z[:, i]
        return j

    return residual, jacobian


def start(values, parts):
    z = np.zeros((parts, len(values)))
    z[0] = values
    return z


@pytest.mark.parametrize("parts, tol", [(2, 1e-30), (4, 1e-60), (8, 1e-120)])
def test_newton_gives_the_digits_of_its_parts(parts, tol):
    """sqrt(2) and sqrt(3) to `tol`. Control: the double-double answer misses the bound of quad-double."""
    seen = []
    f, j = squares([2, 3], seen)
    r = ms.newton(f, j, start([1.5, 1.5], parts), tol=tol)
    miss = max(abs(value(r.z[:, i]) - mp.sqrt(t)) for i, t in enumerate([2, 3]))
    assert r.converged and r.stop == "tol" and miss <= tol
    assert r.z.shape == (parts, 2) and set(seen) == {(parts, 2)}
    assert len(r.fnorm) == len(r.scale) + 1
    if parts == 2:
        assert miss > 1e-60


def test_newton_with_cheaper_jacobians():
    """A float64 Jacobian, float64 factors and a Jacobian kept for three steps give the same root in more steps."""
    f, j = squares([2, 3])
    z = start([1.5, 1.5], 4)
    full = ms.newton(f, j, z, tol=1e-55)
    others = [
        ms.newton(f, lambda z: j(z)[0], z, tol=1e-55),
        ms.newton(f, j, z, tol=1e-55, factor="f64"),
        ms.newton(f, j, z, tol=1e-55, every=3),
    ]
    for r in others:
        assert r.converged and abs(value(r.z[:, 0]) - mp.sqrt(2)) <= 1e-55
    assert len(others[2].scale) > len(full.scale)


def test_newton_says_when_it_fails():
    """z^2 = -1 has no real root: no convergence, and no exception either"""
    f, j = squares([-1])
    r = ms.newton(f, j, start([0.7], 2))
    assert not r.converged and r.stop in ("refused", "max_iter", "not_finite")
    assert "converged=False" in repr(r)


def test_callbacks_exceptions_come_back():
    """the caller's own exception is raised, and no callback runs after it"""
    calls = []

    def residual(z):
        calls.append(1)
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        ms.newton(residual, lambda z: np.eye(1), start([1.0], 2))
    assert len(calls) == 1


def test_wrong_shapes_and_types_are_refused():
    f, j = squares([2])
    good = start([1.5], 2)
    for z in (np.zeros(3), np.zeros((3, 1)), np.zeros((2, 0))):
        with pytest.raises((TypeError, ValueError)):
            ms.newton(f, j, z)
    with pytest.raises(ValueError, match="the residual"):
        ms.newton(lambda z: np.zeros((2, 2)), j, good)
    with pytest.raises(ValueError, match="the Jacobian"):
        ms.newton(f, lambda z: np.zeros((2, 2)), good)
    with pytest.raises(TypeError, match="complex"):
        ms.newton(lambda z: z * 1j, j, good)
    with pytest.raises(TypeError, match="object"):
        ms.newton(lambda z: np.array([[mp.mpf(1)], [mp.mpf(0)]]), j, good)
    with pytest.raises(TypeError, match="2\\*\\*53"):
        ms.newton(f, j, np.array([[2**53 + 1], [0]]))
    assert ms.wynn(np.array([[2**53], [0]]))[0, 0] == 2.0**53
    for kw in ({"damping": "no"}, {"factor": "no"}, {"factor": "dd", "every": 2}, {"every": 0}):
        with pytest.raises(ValueError):
            ms.newton(f, j, good, **kw)


def planted(sigma):
    """A = R diag(sigma) S^T with R and S orthogonal, exact in float64 for powers of two"""

    def reflect(n, ones):
        v = np.zeros(n)
        v[list(ones)] = 1
        return np.eye(n) - np.outer(v, v) / 2

    r = reflect(6, (0, 1, 2, 3)) @ reflect(6, (2, 3, 4, 5))
    s = reflect(6, (1, 2, 4, 5)) @ reflect(6, (0, 2, 3, 4))
    return r @ np.diag(sigma) @ s.T, r, s


def test_weak_directions_and_drift_are_the_planted_ones():
    """Singular values 2^-20 and 2^-10 below 1, 2, 4, 8. Control: the strongest direction is not the weakest."""
    sigma = np.array([2.0**-20, 2.0**-10, 1, 2, 4, 8])
    a, r, s = planted(sigma)
    w = ms.weak_directions(a, 2)
    assert np.allclose(w.sigma[0], sigma[:2], rtol=1e-14)
    assert w.right.shape == w.left.shape == (2, 2, 6)
    for i in range(2):
        assert abs(abs(w.right[i, 0] @ s[:, i]) - 1) <= 1e-14
        assert abs(abs(w.left[i, 0] @ r[:, i]) - 1) <= 1e-14
    assert abs(w.right[0, 0] @ s[:, 5]) <= 1e-14
    for k in range(6):
        y = s[k] / sigma
        d = w.drift(k)
        assert np.allclose(d.along, abs(y[:2]), rtol=1e-12, atol=1e-9)
        assert math.isclose(d.most, np.linalg.norm(y), rel_tol=1e-12)
        assert math.isclose(d.rest, np.linalg.norm(y[2:]), rel_tol=1e-8, abs_tol=1e-12)
        unit = np.eye(6)[k]
        assert w.drift(unit).most == d.most == w.drift(np.array([unit, 0 * unit])).most
    with pytest.raises(IndexError):
        w.drift(6)
    with pytest.raises(ValueError):
        ms.weak_directions(a, 7)
    with pytest.raises(ValueError):
        ms.weak_directions(np.zeros((3, 3)))


class Free:
    """x + y = 1 and eps (x - 0.3) = 0, solved to a residual of 1e-10"""

    def __init__(self, eps):
        self.eps = eps
        self.grids = []

    def solve(self, z, finer):
        self.grids.append(finer)
        x = z["x"]
        if abs(self.eps * (x - 0.3)) > 1e-10:
            x = 0.3
        return {"x": x, "y": 1 - x}

    def confirm(self, **kw):
        return ms.confirm(self.solve, lambda z: z["x"], lambda z, to: {**z, "x": to[0]}, {"x": 0.31, "y": 0.69}, **kw)


def test_confirm_accepts_only_a_number_that_is_fixed():
    """times 1 the number is fixed; times 1e-14 every solve meets its tolerance and the starts stay in the answers"""
    good, bad = Free(1.0), Free(1e-14)
    c = good.confirm()
    assert c.accepted and c.state["x"] == 0.3 and c.spread == 0 and good.grids == [False, False, True]
    c = bad.confirm()
    assert not c.accepted and math.isclose(c.by_start, 2e-3 * 0.31, rel_tol=1e-9)
    with pytest.raises(ValueError, match="tenth"):
        good.confirm(tol=1e-3)


def test_confirm_tells_a_failed_solve_from_a_bug():
    def fails(z, finer):
        if finer:
            raise ms.NotConverged("too coarse a start")
        return 2.0

    c = ms.confirm(fails, lambda z: z, lambda z, to: to[0], 2.0)
    assert not c.accepted and c.by_start == 0 and c.spread == math.inf and c.state is None
    assert [t.why for t in c.trials] == [None, None, "too coarse a start"]
    with pytest.raises(ZeroDivisionError):
        ms.confirm(lambda z, finer: 1 / 0, lambda z: z, lambda z, to: to[0], 2.0)


def branch(p, z):
    """z^2 = p, which folds at p = 0"""
    t = mp.mpf(p[0]) + mp.mpf(p[1])
    f, j = squares([t])
    return ms.newton(f, j, z, tol=1e-28)


def test_walk_follows_a_branch_and_stops_at_its_fold():
    """sqrt(p) from p = 1 to 4, to 1e-28 at every point. Control: the walk to p = -1 ends before the fold at 0."""
    seen = []
    r = ms.walk(branch, [(1.0, start([1.0], 2))], 4.0, taken=lambda p, z, s: seen.append((p, s.step)))
    assert r.reached and r.path[-1][0] == (4.0, 0.0) and len(seen) == len(r.path) == len(r.steps)
    for (hi, lo), z in r.path:
        assert abs(value(z[:, 0]) - mp.sqrt(mp.mpf(hi) + lo)) <= 1e-28
    r = ms.walk(branch, [(1.0, start([1.0], 2))], -1.0)
    assert not r.reached and 0 <= r.path[-1][0][0] < 0.01 and "refused" in r.end


def test_walk_listens_to_its_functions():
    """a check that refuses long steps shortens them, and taken ends the walk"""
    at = [(1.0, start([1.0], 2))]
    plain = ms.walk(branch, at, 4.0)
    last = [1.0]

    def check(p, z, err):
        return True if abs(p[0] - last[0]) <= 0.125 else "too long"

    def taken(p, z, step):
        last[0] = p[0]
        return p[0] < 2

    r = ms.walk(branch, at, 4.0, check=check, taken=taken)
    assert max(s.step for s in plain.steps) > 0.125 >= max(s.step for s in r.steps)
    assert not r.reached and 2 <= r.path[-1][0][0] <= 2.125 and r.refused[0][2] == "too long"
    with pytest.raises(ValueError, match="check must"):
        ms.walk(branch, at, 4.0, check=lambda p, z, err: None)
    with pytest.raises(ValueError):
        ms.walk(branch, [], 4.0)


def test_zeros_are_counted_and_found():
    """(z - 1)(z - 2i) exp(z): both zeros in the square of side 6, one in the circle about 2i, within the error
    that circle states. Control: one is not counted by a square that leaves it out."""

    def g(z):
        return (z - 1) * (z - 2j) * np.exp(z)

    def square(a):
        return [a - 1j * a, a + 1j * a, -a + 1j * a, -a - 1j * a]

    w = ms.winding(g, square(3.0))
    assert w.resolved and abs(w.turns - 2) <= 1e-12
    assert abs(ms.winding(g, square(1.5)).turns - 1) <= 1e-12
    c = ms.circle(g, 2j, 0.5)
    assert c.resolved and len(c.zeros) == 1 and abs(c.zeros[0] - 2j) <= c.zeros_err[0] <= 1e-4
    assert abs(ms.muller(g, 0.9, 0.1) - 1) <= 1e-12
    assert ms.muller(lambda z: z - 1, 1, 0.1) == 1
    pair = ms.circle(lambda z: (1e5 + math.log(abs(z - 1)), np.angle(z - 1)), 1.1, 0.5)
    assert len(pair.zeros) == 1 and abs(pair.zeros[0] - 1) <= max(pair.zeros_err[0], 1e-12)
    with pytest.raises(TypeError, match="complex number or the pair"):
        ms.winding(lambda z: "no", square(1.0))


def test_limits():
    """sum 1/k^2 by Levin's transform and (1 + h)^(1/h) by Neville's, in quad-double. Control: the last partial sum
    itself is far off."""
    sums = [mp.fsum(mp.mpf(1) / k**2 for k in range(1, n + 1)) for n in range(1, 30)]
    s = np.array([split(x, 4) for x in sums]).T
    _, best, _ = ms.settle(ms.levin(s, kind="u"))
    assert abs(value(best) - mp.pi**2 / 6) <= 1e-20 < abs(sums[-1] - mp.pi**2 / 6)
    h = [mp.mpf(2) ** -k for k in range(1, 16)]
    f = np.array([split((1 + x) ** (1 / x), 4) for x in h]).T
    t = np.array([split(x, 4) for x in h]).T
    assert abs(value(ms.neville(t, f)[:, -1]) - mp.e) <= 1e-25
    assert abs(value(ms.rational(t, f)[:, -1]) - mp.e) <= 1e-25
    assert abs(ms.leading_exponent([float(x) for x in h], f)[-1] - 1) <= 1e-3
    coef, rms = ms.poly_limit(t[:, 8:], f[:, 8:], 3)
    assert abs(value(coef[:, 0]) - mp.e) <= 1e-8 and rms <= 1e-8
    with pytest.raises(ValueError, match="one shape"):
        ms.poly_limit(np.zeros((0, 3)), np.zeros((0, 3)), 1)
    geometric = np.array([split(1 - mp.mpf(1) / 3**n, 2) for n in range(12)]).T
    assert abs(value(ms.wynn(geometric)[:, 2]) - 1) <= 1e-28


def test_nearest_singularity():
    """(1 - x / 2)^(1/2): at 2 with exponent 1/2, in float64 and in double-double, where it is closer. Control: another
    exponent is not within the bar."""
    c = [mp.mpf(1)]
    for k in range(1, 41):
        c.append(c[-1] * (k - 1 - mp.mpf(1) / 2) / k / 2)
    plain = ms.singularity([float(x) for x in c])
    fine = ms.singularity(np.array([split(x, 2) for x in c]).T)
    for s in (plain, fine):
        assert s.kind == "real" and abs(value(s.re) - 2) <= max(s.bar, 1e-14)
        assert abs(value(s.alpha) - 0.5) <= max(s.alpha_bar, 1e-12) < abs(value(s.alpha) - 1)
    assert abs(value(fine.re) - 2) < 1e-16
    assert ms.singularity([1.0]) is None


def test_the_readme_runs():
    """its examples as they stand, with the answers they name"""
    names = {}
    for block in re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL):
        exec(block, names)
    assert names["r"].converged and abs(value(names["r"].z[:, 0]) - mp.sqrt(2)) <= 1e-28
    assert math.isclose(names["d"].most, 1.5e9, rel_tol=0.02)
