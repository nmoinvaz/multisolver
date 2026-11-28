//! Beyn's method and the two polishes of `eig` on planted families whose eigenvalues are known exactly:
//! T(z) = P L(z) Q with P, Q fixed and well conditioned and L(z) upper triangular, its diagonal (z - mu_i) for the
//! planted eigenvalues mu_i and 2 + e^z (no zero within |Im z| < pi) for the others, its strict upper part entire
//! (0.3 sin(z + i + 2j)). det T = det P det Q prod L_ii, so the eigenvalues are the mu_i, simple, and nothing else
//! within |Im z| < pi. Each check comes with a control that feeds it a wrong result and asserts that it fails.
use multisolver::eig::{beyn, newton, rii, BeynOpts, BeynReport, Nep, PolishOpts, C64};

fn add(a: C64, b: C64) -> C64 {
    (a.0 + b.0, a.1 + b.1)
}
fn sub(a: C64, b: C64) -> C64 {
    (a.0 - b.0, a.1 - b.1)
}
fn mul(a: C64, b: C64) -> C64 {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn div(a: C64, b: C64) -> C64 {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
fn abs(a: C64) -> f64 {
    a.0.hypot(a.1)
}
fn cexp(a: C64) -> C64 {
    let e = a.0.exp();
    (e * a.1.cos(), e * a.1.sin())
}
fn csin(a: C64) -> C64 {
    (a.0.sin() * a.1.cosh(), a.0.cos() * a.1.sinh())
}
fn ccos(a: C64) -> C64 {
    (a.0.cos() * a.1.cosh(), -a.0.sin() * a.1.sinh())
}

/// Gaussian elimination with partial pivoting on a dense complex n x n (column-major), for the tests' solves
fn lu_solve(a: &[C64], n: usize, b: &[C64], p: usize) -> Vec<C64> {
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    for c in 0..n {
        let piv = (c..n)
            .max_by(|&i, &j| abs(m[c * n + i]).partial_cmp(&abs(m[c * n + j])).unwrap())
            .unwrap();
        if piv != c {
            for j in 0..n {
                m.swap(j * n + c, j * n + piv);
            }
            for j in 0..p {
                x.swap(j * n + c, j * n + piv);
            }
        }
        let d = m[c * n + c];
        for i in c + 1..n {
            let f = div(m[c * n + i], d);
            if f == (0.0, 0.0) {
                continue;
            }
            for j in c..n {
                m[j * n + i] = sub(m[j * n + i], mul(f, m[j * n + c]));
            }
            for j in 0..p {
                x[j * n + i] = sub(x[j * n + i], mul(f, x[j * n + c]));
            }
        }
    }
    for j in 0..p {
        for i in (0..n).rev() {
            let mut s = x[j * n + i];
            for k in i + 1..n {
                s = sub(s, mul(m[k * n + i], x[j * n + k]));
            }
            x[j * n + i] = div(s, m[i * n + i]);
        }
    }
    x
}

fn matvec(a: &[C64], n: usize, x: &[C64]) -> Vec<C64> {
    let mut y = vec![(0.0, 0.0); n];
    for j in 0..n {
        for i in 0..n {
            y[i] = add(y[i], mul(a[j * n + i], x[j]));
        }
    }
    y
}

/// the planted family; `shift` evaluates the solve at z + shift (a wrong solve), `dscale` scales T' (a wrong
/// derivative), `aplus` evaluates the action at z + aplus (a wrong residual), `claim_real` declares it real
struct Planted {
    n: usize,
    pairs: Vec<(f64, f64)>,
    mu: Vec<C64>,
    p: Vec<f64>,
    q: Vec<f64>,
    shift: C64,
    dscale: f64,
    aplus: C64,
    claim_real: bool,
}

impl Planted {
    fn new(mu: Vec<C64>, n: usize) -> Self {
        // P = I + 0.3 G, Q = I + 0.3 G' with G, G' fixed pseudo-random in [-1, 1]
        let mut s: u64 = 0x2545_F491_4F6C_DD1D;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        let mut p = vec![0.0; n * n];
        let mut q = vec![0.0; n * n];
        for i in 0..n * n {
            p[i] = 0.3 * r() / (n as f64).sqrt();
            q[i] = 0.3 * r() / (n as f64).sqrt();
        }
        for i in 0..n {
            p[i * n + i] += 1.0;
            q[i * n + i] += 1.0;
        }
        Planted {
            n,
            pairs: vec![],
            mu,
            p,
            q,
            shift: (0.0, 0.0),
            dscale: 1.0,
            aplus: (0.0, 0.0),
            claim_real: false,
        }
    }

    /// with conjugate pairs a +- ib as real 2 x 2 blocks [[z - a, b], [-b, z - a]] first on the diagonal, so that
    /// T(conj z) = conj T(z) when every mu is real
    fn with_pairs(pairs: Vec<(f64, f64)>, mu: Vec<C64>, n: usize) -> Self {
        let mut t = Planted::new(mu, n);
        t.pairs = pairs;
        t
    }

    /// L(z) or L'(z): the pair blocks, then the diagonal (z - mu_i), then 2 + e^z, with the strict upper part
    /// 0.3 sin(z + i + 2j) outside the pair blocks
    fn l(&self, z: C64, deriv: bool) -> Vec<C64> {
        let n = self.n;
        let np = 2 * self.pairs.len();
        let mut l = vec![(0.0, 0.0); n * n];
        for (k, &(a, b)) in self.pairs.iter().enumerate() {
            let (i, j) = (2 * k, 2 * k + 1);
            let d = if deriv { (1.0, 0.0) } else { sub(z, (a, 0.0)) };
            l[i * n + i] = d;
            l[j * n + j] = d;
            if !deriv {
                l[j * n + i] = (b, 0.0);
                l[i * n + j] = (-b, 0.0);
            }
        }
        for i in np..n {
            let m = i - np;
            l[i * n + i] = if m < self.mu.len() {
                if deriv {
                    (1.0, 0.0)
                } else {
                    sub(z, self.mu[m])
                }
            } else if deriv {
                cexp(z)
            } else {
                add((2.0, 0.0), cexp(z))
            };
        }
        for i in 0..n {
            for j in i + 1..n {
                if j == i + 1 && i % 2 == 0 && j < np {
                    continue;
                }
                let a = add(z, ((i + 2 * j) as f64, 0.0));
                l[j * n + i] = if deriv {
                    mul((0.3, 0.0), ccos(a))
                } else {
                    mul((0.3, 0.0), csin(a))
                };
            }
        }
        l
    }

    /// P L(z) Q (or with L')
    fn t(&self, z: C64, deriv: bool) -> Vec<C64> {
        let n = self.n;
        let l = self.l(z, deriv);
        let mut pl = vec![(0.0, 0.0); n * n];
        for j in 0..n {
            for k in 0..n {
                let lk = l[j * n + k];
                if lk == (0.0, 0.0) {
                    continue;
                }
                for i in 0..n {
                    pl[j * n + i] = add(pl[j * n + i], mul((self.p[k * n + i], 0.0), lk));
                }
            }
        }
        let mut t = vec![(0.0, 0.0); n * n];
        for j in 0..n {
            for k in 0..n {
                let qk = (self.q[j * n + k], 0.0);
                for i in 0..n {
                    t[j * n + i] = add(t[j * n + i], mul(pl[k * n + i], qk));
                }
            }
        }
        t
    }
}

impl Nep for Planted {
    fn n(&self) -> usize {
        self.n
    }
    fn solve(&self, z: C64, v: &[C64], p: usize) -> Result<Vec<C64>, String> {
        Ok(lu_solve(&self.t(add(z, self.shift), false), self.n, v, p))
    }
    fn apply(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(matvec(&self.t(add(z, self.aplus), false), self.n, x))
    }
    fn apply_deriv(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(matvec(&self.t(z, true), self.n, x)
            .into_iter()
            .map(|v| (v.0 * self.dscale, v.1 * self.dscale))
            .collect())
    }
    fn real(&self) -> bool {
        self.claim_real
    }
}

const INSIDE: [C64; 4] = [(0.1, 0.3), (-0.4, -0.2), (0.7, 0.1), (0.5, -0.6)];
const OUTSIDE: [C64; 2] = [(2.9, 0.2), (-2.5, 1.0)];

fn planted() -> Planted {
    Planted::new(INSIDE.iter().chain(OUTSIDE.iter()).copied().collect(), 14)
}

/// the coarse rule's check: every eigenvalue within 1e-6 of one from the rule on every other point
fn half_ok(rep: &BeynReport) -> bool {
    (0..rep.eigenvalues.len()).all(|i| rep.half_diff(i) < 1e-6)
}

/// the real-family N/2 rule against the full circle's: the same count, each within 1e-10
fn coarse_ok(h: &[C64], f: &[C64]) -> bool {
    h.len() == f.len() && match_err(h, f) < 1e-10
}

/// the largest distance from a true eigenvalue to the nearest found, and from a found one to the nearest true
fn match_err(found: &[C64], truth: &[C64]) -> f64 {
    let a = truth
        .iter()
        .map(|t| found.iter().map(|f| abs(sub(*f, *t))).fold(f64::INFINITY, f64::min))
        .fold(0.0, f64::max);
    let b = found
        .iter()
        .map(|f| truth.iter().map(|t| abs(sub(*f, *t))).fold(f64::INFINITY, f64::min))
        .fold(0.0, f64::max);
    a.max(b)
}

/// Pass: on |z - 0.2| = 1 (4 eigenvalues inside; the outside ones at distance 2.7 and more from the centre, so the
/// trapezoid error is about (1/2.7)^64), with 64 points and 8 probes, Beyn's rank is 4 and its eigenvalues match the
/// planted ones within 1e-9 before any polish, and the N/2 rule's agree within 1e-6. Controls: the solve at z + 1e-3
/// moves every eigenvalue by 1e-3, and the first check must fail; the report with one of the N/2 rule's eigenvalues
/// moved by 1e-3 (the four others and the full rule's unchanged) must fail the second.
#[test]
fn beyn_finds_the_planted_eigenvalues() {
    let o = BeynOpts {
        n_points: 64,
        probes: 8,
        ..BeynOpts::default()
    };
    let t = planted();
    let rep = beyn(&t, (0.2, 0.0), 1.0, &o).unwrap();
    let err = match_err(&rep.eigenvalues, &INSIDE);
    assert!(
        rep.rank == 4 && !rep.saturated && err < 1e-9,
        "rank {} err {err:e}",
        rep.rank
    );
    assert!(half_ok(&rep), "{:?} {:?}", rep.eigenvalues, rep.half);
    let mut wrong = rep.clone();
    wrong.half[0] = add(wrong.half[0], (1e-3, 0.0));
    assert!(!half_ok(&wrong), "the coarse-rule control did not fire");
    let mut bad = planted();
    bad.shift = (1e-3, 0.0);
    let rb = beyn(&bad, (0.2, 0.0), 1.0, &o).unwrap();
    assert!(match_err(&rb.eigenvalues, &INSIDE) >= 1e-9, "the control did not fire");
}

/// Pass: an empty circle (|z - 1.6| = 0.3, nearest eigenvalue 0.9 away) gives rank 0 with the default bars, and
/// with 4 probes on the circle that holds 4 the report says nothing of saturation only when the rank is below p.
/// Control: the rank bars at 0 count the quadrature noise of the empty circle as eigenvalues (rank > 0).
#[test]
fn rank_detection_counts_only_eigenvalues_inside() {
    let t = planted();
    let o = BeynOpts {
        n_points: 64,
        probes: 8,
        ..BeynOpts::default()
    };
    let rep = beyn(&t, (1.6, 0.0), 0.3, &o).unwrap();
    assert_eq!(rep.rank, 0, "{:?}", rep.singular_values);
    let o4 = BeynOpts {
        n_points: 64,
        probes: 4,
        ..BeynOpts::default()
    };
    let r4 = beyn(&t, (0.2, 0.0), 1.0, &o4).unwrap();
    assert!(r4.saturated && r4.rank == 4, "rank {} with 4 probes", r4.rank);
    let o0 = BeynOpts {
        rank_rel: 0.0,
        abs_tol: 0.0,
        ..o
    };
    let r0 = beyn(&t, (1.6, 0.0), 0.3, &o0).unwrap();
    assert!(r0.rank > 0, "the control did not fire");
}

/// the Newton check: converged, within 1e-13 of mu, and |T x| / |x| below 1e-12
fn newton_ok(e: &multisolver::eig::EigPair, mu: C64) -> bool {
    e.converged && abs(sub(e.lambda, mu)) < 1e-13 && e.residual < 1e-12
}

/// Pass: Newton's method from mu + (1e-3, 1e-3) with the eigenvector perturbed by 1e-3 converges to mu within 1e-13
/// in at most 6 steps, with |T x| / |x| below 1e-12. Control: T' scaled by 1.5 leaves a linear contraction of
/// about 1/3 per step, and the same check must fail;
/// the passing result with its residual set to 1e-11 must fail it too.
#[test]
fn newton_converges_quadratically() {
    let t = planted();
    let mu = INSIDE[2];
    let rep = beyn(
        &t,
        (0.2, 0.0),
        1.0,
        &BeynOpts {
            n_points: 64,
            probes: 8,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    let i = (0..rep.eigenvalues.len())
        .min_by(|&a, &b| {
            abs(sub(rep.eigenvalues[a], mu))
                .partial_cmp(&abs(sub(rep.eigenvalues[b], mu)))
                .unwrap()
        })
        .unwrap();
    let x0: Vec<C64> = rep.vectors[i]
        .iter()
        .enumerate()
        .map(|(k, v)| add(*v, (1e-3 * (k as f64).sin(), 0.0)))
        .collect();
    let o = PolishOpts {
        max_iter: 6,
        stall: 0.0,
        ..PolishOpts::default()
    };
    let e = newton(&t, add(mu, (1e-3, 1e-3)), &x0, &o).unwrap();
    assert!(newton_ok(&e, mu), "{e:?}");
    let mut wrong = e.clone();
    wrong.residual = 1e-11;
    assert!(!newton_ok(&wrong, mu), "the residual control did not fire");
    let mut bad = planted();
    bad.dscale = 1.5;
    let eb = newton(&bad, add(mu, (1e-3, 1e-3)), &x0, &o).unwrap();
    assert!(!newton_ok(&eb, mu), "the control did not fire");
}

/// Pass: residual inverse iteration from mu + 1e-3 (shift fixed there) converges to mu within 1e-12 in at most 40
/// steps. Control: the action T(z) taken at z + 1e-4 makes it converge to mu - 1e-4, and the same check must fail.
#[test]
fn rii_converges_to_the_planted_eigenvalue() {
    let t = planted();
    let mu = INSIDE[0];
    let rep = beyn(
        &t,
        (0.2, 0.0),
        1.0,
        &BeynOpts {
            n_points: 64,
            probes: 8,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    let i = (0..rep.eigenvalues.len())
        .min_by(|&a, &b| {
            abs(sub(rep.eigenvalues[a], mu))
                .partial_cmp(&abs(sub(rep.eigenvalues[b], mu)))
                .unwrap()
        })
        .unwrap();
    let o = PolishOpts {
        max_iter: 40,
        ..PolishOpts::default()
    };
    let e = rii(&t, add(mu, (1e-3, 0.0)), &rep.vectors[i], &o).unwrap();
    assert!(e.converged && abs(sub(e.lambda, mu)) < 1e-12, "{e:?}");
    let mut bad = planted();
    bad.aplus = (1e-4, 0.0);
    let eb = rii(&bad, add(mu, (1e-3, 0.0)), &rep.vectors[i], &o).unwrap();
    assert!(abs(sub(eb.lambda, mu)) >= 1e-12, "the control did not fire");
}

/// Pass: a real family (the pair 0.2 +- 0.4i as a real block, and 0.3, -0.5, inside |z - 0.1| = 0.9; 2.9 and
/// -2.5 outside) declared real takes half the solves (32 of 64) and gives the same eigenvalues as the full circle
/// within 1e-10, each within 1e-9 of the planted one, and its rule on every other point gives the full circle's
/// within 1e-10 too. Controls: one of its N/2-rule eigenvalues moved by 1e-9 must fail that comparison; a family
/// that is not real (0.1 + 0.3i without its conjugate) declared real gives eigenvalues off the planted ones by more
/// than 1e-9.
#[test]
fn a_real_family_halves_the_solves() {
    let inside = [(0.2, 0.4), (0.2, -0.4), (0.3, 0.0), (-0.5, 0.0)];
    let mut t = Planted::with_pairs(
        vec![(0.2, 0.4)],
        vec![(0.3, 0.0), (-0.5, 0.0), (2.9, 0.0), (-2.5, 0.0)],
        12,
    );
    let o = BeynOpts {
        n_points: 64,
        probes: 8,
        ..BeynOpts::default()
    };
    let full = beyn(&t, (0.1, 0.0), 0.9, &o).unwrap();
    t.claim_real = true;
    let half = beyn(&t, (0.1, 0.0), 0.9, &o).unwrap();
    assert!(
        half.solves == 32 && full.solves == 64,
        "{} {}",
        half.solves,
        full.solves
    );
    let d = match_err(&half.eigenvalues, &full.eigenvalues);
    let e = match_err(&half.eigenvalues, &inside);
    assert!(d < 1e-10 && e < 1e-9, "half vs full {d:e}, against the planted {e:e}");
    assert!(
        coarse_ok(&half.half, &full.half),
        "the N/2 rules: half vs full {:e}",
        match_err(&half.half, &full.half)
    );
    let mut wrong = half.half.clone();
    wrong[0] = add(wrong[0], (1e-9, 0.0));
    assert!(
        !coarse_ok(&wrong, &full.half),
        "the coarse-comparison control did not fire"
    );
    let mut bad = Planted::new(INSIDE.iter().chain(OUTSIDE.iter()).copied().collect(), 14);
    bad.claim_real = true;
    let rb = beyn(
        &bad,
        (0.2, 0.0),
        1.0,
        &BeynOpts {
            n_points: 64,
            probes: 8,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    assert!(match_err(&rb.eigenvalues, &INSIDE) > 1e-9, "the control did not fire");
}

/// a scalar family t(z) with its derivative
struct Scalar {
    f: fn(C64) -> C64,
    fp: fn(C64) -> C64,
}

impl Nep for Scalar {
    fn n(&self) -> usize {
        1
    }
    fn solve(&self, z: C64, v: &[C64], _p: usize) -> Result<Vec<C64>, String> {
        let d = (self.f)(z);
        Ok(v.iter().map(|x| div(*x, d)).collect())
    }
    fn apply(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(vec![mul((self.f)(z), x[0])])
    }
    fn apply_deriv(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(vec![mul((self.fp)(z), x[0])])
    }
}

/// Pass: t(z) = z - 2 on |z| = 1 with 4 points and one probe leaves a moment above the rank bars (quadrature
/// leakage, 2^-4), whose eigenvalue 2 lies outside: none is returned, and it is listed in `outside` (control: the
/// report with that value moved to 3 must fail the same check). A zero radius is refused, and so are
/// zero probes.
#[test]
fn eigenvalues_outside_the_circle_are_not_returned() {
    let t = Scalar {
        f: |z| sub(z, (2.0, 0.0)),
        fp: |_| (1.0, 0.0),
    };
    let rep = beyn(
        &t,
        (0.0, 0.0),
        1.0,
        &BeynOpts {
            n_points: 4,
            probes: 1,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    let exterior_ok =
        |r: &BeynReport| r.eigenvalues.is_empty() && r.outside.len() == 1 && abs(sub(r.outside[0], (2.0, 0.0))) < 1e-12;
    assert!(exterior_ok(&rep), "{rep:?}");
    let mut wrong = rep.clone();
    wrong.outside[0] = (3.0, 0.0);
    assert!(!exterior_ok(&wrong), "the exterior-location control did not fire");
    assert!(
        beyn(&t, (0.0, 0.0), 0.0, &BeynOpts::default()).is_err(),
        "a zero radius was accepted"
    );
    assert!(beyn(
        &t,
        (0.0, 0.0),
        1.0,
        &BeynOpts {
            probes: 0,
            ..BeynOpts::default()
        }
    )
    .is_err());
}

/// Pass: residual inverse iteration on t(z) = z^2 - 1 from lambda0 = 0 meets a zero scalar derivative with a
/// nonzero residual there, and reports no convergence; Newton's method from a start vector of 1e-200 (whose square
/// underflows) reaches the planted eigenvalue as from a unit one, within 1e-14 of it (control: that result with
/// lambda moved by 1e-13 must fail the same check).
#[test]
fn degenerate_starts_are_reported_or_handled() {
    let t = Scalar {
        f: |z| sub(mul(z, z), (1.0, 0.0)),
        fp: |z| (2.0 * z.0, 2.0 * z.1),
    };
    let e = rii(&t, (0.0, 0.0), &[(1.0, 0.0)], &PolishOpts::default()).unwrap();
    assert!(!e.converged, "{e:?}");
    let p = planted();
    let mu = INSIDE[1];
    let rep = beyn(
        &p,
        (0.2, 0.0),
        1.0,
        &BeynOpts {
            n_points: 64,
            probes: 8,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    let i = (0..rep.eigenvalues.len())
        .min_by(|&a, &b| {
            abs(sub(rep.eigenvalues[a], mu))
                .partial_cmp(&abs(sub(rep.eigenvalues[b], mu)))
                .unwrap()
        })
        .unwrap();
    let tiny: Vec<C64> = rep.vectors[i].iter().map(|v| (v.0 * 1e-200, v.1 * 1e-200)).collect();
    let o = PolishOpts::default();
    let a = newton(&p, add(mu, (1e-4, 0.0)), &rep.vectors[i], &o).unwrap();
    let b = newton(&p, add(mu, (1e-4, 0.0)), &tiny, &o).unwrap();
    let pair_ok = |e: &multisolver::eig::EigPair| e.converged && abs(sub(e.lambda, mu)) < 1e-14;
    assert!(pair_ok(&a) && pair_ok(&b), "{a:?} {b:?}");
    let mut wrong = b.clone();
    wrong.lambda = add(mu, (1e-13, 0.0));
    assert!(!pair_ok(&wrong), "the tiny-start control did not fire");
    assert!(newton(&p, mu, &[(0.0, 0.0); 14], &o).is_err());
}

/// Pass: t(z) = 1 + (1e308 + 1e308 i) z from lambda0 = 0 (u^H z of order 1e308, whose Smith denominator would
/// overflow unscaled) converges to its zero -1 / (1e308 (1 + i)) within 1e-14 of its size, with a finite vector
/// (control: the same result with lambda set to 0 must fail that bound).
#[test]
fn newton_divides_without_overflow() {
    let t = Scalar {
        f: |z| add((1.0, 0.0), mul((1e308, 1e308), z)),
        fp: |_| (1e308, 1e308),
    };
    let e = newton(&t, (0.0, 0.0), &[(1.0, 0.0)], &PolishOpts::default()).unwrap();
    let want = div((-1e-308, 0.0), (1.0, 1.0)); // -1 / (1e308 (1 + i)) = (-5e-309, 5e-309)
    assert!(
        e.converged && e.x.iter().all(|v| v.0.is_finite() && v.1.is_finite()),
        "{e:?}"
    );
    let root_ok = |e: &multisolver::eig::EigPair| abs(sub(e.lambda, want)) <= 1e-14 * abs(want);
    assert!(root_ok(&e), "{e:?} against {want:?}");
    let mut wrong = e.clone();
    wrong.lambda = (0.0, 0.0);
    assert!(!root_ok(&wrong), "the root-bound control did not fire");
}

/// Pass: residual inverse iteration on t(z) = z^2 - 3z + 3 (zeros 1.5 +- 0.866i) from the real start 0, where the
/// scalar Newton steps stay real and cycle, ends its scalar budget unsolved and reports no convergence; an action
/// that returns NaN gives a NaN residual, not 0; and a start vector of modulus 1.5e308 polishes as a unit one
/// (control: that result with lambda moved by 1e-13 must fail the same check).
#[test]
fn unsolved_scalars_and_extreme_starts_are_reported() {
    let t = Scalar {
        f: |z| add(sub(mul(z, z), (3.0 * z.0, 3.0 * z.1)), (3.0, 0.0)),
        fp: |z| (2.0 * z.0 - 3.0, 2.0 * z.1),
    };
    let e = rii(&t, (0.0, 0.0), &[(1.0, 0.0)], &PolishOpts::default()).unwrap();
    assert!(!e.converged, "{e:?}");
    let nan = Scalar {
        f: |_| (f64::NAN, 0.0),
        fp: |_| (1.0, 0.0),
    };
    let en = newton(&nan, (0.0, 0.0), &[(1.0, 0.0)], &PolishOpts::default()).unwrap();
    assert!(!en.converged && en.residual.is_nan(), "{en:?}");
    let p = planted();
    let mu = INSIDE[3];
    let rep = beyn(
        &p,
        (0.2, 0.0),
        1.0,
        &BeynOpts {
            n_points: 64,
            probes: 8,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    let i = (0..rep.eigenvalues.len())
        .min_by(|&a, &b| {
            abs(sub(rep.eigenvalues[a], mu))
                .partial_cmp(&abs(sub(rep.eigenvalues[b], mu)))
                .unwrap()
        })
        .unwrap();
    let mx = rep.vectors[i].iter().map(|v| abs(*v)).fold(0.0, f64::max);
    let huge: Vec<C64> = rep.vectors[i]
        .iter()
        .map(|v| (v.0 / mx * 1.5e308, v.1 / mx * 1.5e308))
        .collect();
    let o = PolishOpts::default();
    let eh = newton(&p, add(mu, (1e-4, 0.0)), &huge, &o).unwrap();
    let pair_ok = |e: &multisolver::eig::EigPair| e.converged && abs(sub(e.lambda, mu)) < 1e-14;
    assert!(pair_ok(&eh), "{eh:?}");
    let mut wrong = eh.clone();
    wrong.lambda = add(mu, (1e-13, 0.0));
    assert!(!pair_ok(&wrong), "the huge-start control did not fire");
}

/// T(z) = I + z (P - I) with P the cycle e1 -> e2 -> e3 -> e1 (eigenvalues where 1 + z (w - 1) = 0, w the cube roots
/// of unity other than 1: z = 1 / (1 - w); none at 1, where T = P is invertible)
struct Cyclic;

impl Cyclic {
    fn t(z: C64, deriv: bool) -> Vec<C64> {
        // column-major 3 x 3: P e_j = e_(j+1)
        let mut m = vec![(0.0, 0.0); 9];
        for j in 0..3 {
            let (i, k) = ((j + 1) % 3, j);
            m[k * 3 + i] = if deriv { (1.0, 0.0) } else { z };
            m[k * 3 + k] = if deriv { (-1.0, 0.0) } else { sub((1.0, 0.0), z) };
        }
        m
    }
}

impl Nep for Cyclic {
    fn n(&self) -> usize {
        3
    }
    fn solve(&self, z: C64, v: &[C64], p: usize) -> Result<Vec<C64>, String> {
        Ok(lu_solve(&Cyclic::t(z, false), 3, v, p))
    }
    fn apply(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(matvec(&Cyclic::t(z, false), 3, x))
    }
    fn apply_deriv(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(matvec(&Cyclic::t(z, true), 3, x))
    }
}

/// Pass: residual inverse iteration on the cyclic family from lambda0 = 0, x0 = e1 reaches lambda = 1 with a zero
/// eigenvalue step while its vector still moves and T(1) = P is invertible (residual 1): it must not report
/// convergence. Control: the same run with the residual rule off (res_tol infinite) reports convergence, as it did
/// before the rule.
#[test]
fn a_zero_step_is_not_convergence_without_a_small_residual() {
    let o = PolishOpts::default();
    let e = rii(&Cyclic, (0.0, 0.0), &[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)], &o).unwrap();
    assert!(!e.converged && e.rel_residual > 1e-3, "{e:?}");
    let off = PolishOpts {
        res_tol: f64::INFINITY,
        ..o
    };
    let eo = rii(&Cyclic, (0.0, 0.0), &[(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)], &off).unwrap();
    assert!(eo.converged, "the control did not fire: {eo:?}");
}

/// a diagonal family diag(z - mu_1, z - mu_2)
struct Diag2(C64, C64);

impl Nep for Diag2 {
    fn n(&self) -> usize {
        2
    }
    fn solve(&self, z: C64, v: &[C64], p: usize) -> Result<Vec<C64>, String> {
        let d = [sub(z, self.0), sub(z, self.1)];
        Ok((0..2 * p).map(|k| div(v[k], d[k % 2])).collect())
    }
    fn apply(&self, z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(vec![mul(sub(z, self.0), x[0]), mul(sub(z, self.1), x[1])])
    }
    fn apply_deriv(&self, _z: C64, x: &[C64]) -> Result<Vec<C64>, String> {
        Ok(x.to_vec())
    }
}

/// Pass: Beyn on t(z) = z / r - 1/2 with r = 1e-180 around 0 (first-moment terms of order r^2 would underflow)
/// finds r / 2 within 1e-12 of r; on diag(z - (1e6 + 0.3), z - (1e6 - 0.4)) around the far centre 1e6, radius 1,
/// it finds both within 1e-9 (the mapping back lambda = c + r mu; rounding at 1e6 is about 2e-10). Controls: each
/// report with an eigenvalue moved by 0.1 r must fail its check.
#[test]
fn a_tiny_radius_and_a_far_centre() {
    let r = 1e-180;
    let t = Scalar {
        f: |z| (z.0 / 1e-180 - 0.5, z.1 / 1e-180),
        fp: |_| (1e180, 0.0),
    };
    let o = BeynOpts {
        n_points: 32,
        probes: 1,
        ..BeynOpts::default()
    };
    let rep = beyn(&t, (0.0, 0.0), r, &o).unwrap();
    let tiny_ok = |ev: &[C64]| ev.len() == 1 && abs(sub(ev[0], (0.5 * r, 0.0))) < 1e-12 * r;
    assert!(tiny_ok(&rep.eigenvalues), "{rep:?}");
    let wrong = vec![add(rep.eigenvalues[0], (0.1 * r, 0.0))];
    assert!(!tiny_ok(&wrong), "the tiny-radius control did not fire");
    let mus = [(1e6 + 0.3, 0.0), (1e6 - 0.4, 0.0)];
    let far = Diag2(mus[0], mus[1]);
    let rf = beyn(
        &far,
        (1e6, 0.0),
        1.0,
        &BeynOpts {
            n_points: 32,
            probes: 2,
            ..BeynOpts::default()
        },
    )
    .unwrap();
    let far_ok = |ev: &[C64]| ev.len() == 2 && match_err(ev, &mus) < 1e-9;
    assert!(far_ok(&rf.eigenvalues), "{rf:?}");
    let mut wf = rf.eigenvalues.clone();
    wf[0] = add(wf[0], (0.1, 0.0));
    assert!(!far_ok(&wf), "the far-centre control did not fire");
}
