//! The preconditioned Krylov solver `gcr` on a planted linear system. The Newton method it refines (`newton_refined`)
//! is tested in tests/problem.rs, and by the crate multishoot on its multiple-shooting problems.

use multisolver::gcr::{gcr, gcr_in, Coef, GcrOpts};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::convert;
use multisolver::prec::nan_max;
use multisolver::{Double, Native, Octo, Precision, Quad, DD};

const N: usize = 20;

/// A x* = b with A = diag(4 + i / 10) plus off-diagonal entries of size 0.1, every entry a double-double whose lo part
/// is nonzero, x*_i = 1 + sin(i) / 3, and b = A x* formed in P. `perturb` scales entry (3, 5) of the A that `apply`
/// uses by 1 + perturb. Returns (A, b, x*), A by rows.
#[allow(clippy::type_complexity)]
fn system<P: Precision<Native>>() -> (Vec<Vec<P::Scalar>>, Vec<P::Scalar>, Vec<P::Scalar>) {
    let a: Vec<Vec<P::Scalar>> = (0..N)
        .map(|i| {
            (0..N)
                .map(|j| {
                    let v = if i == j {
                        4.0 + i as f64 / 10.0
                    } else {
                        0.1 * ((7 * i + 3 * j) as f64).sin()
                    };
                    P::from_dd(DD::new(v, v * 1e-17 * (1.0 + (i * N + j) as f64 / 400.0)))
                })
                .collect()
        })
        .collect();
    let xs: Vec<P::Scalar> = (0..N)
        .map(|i| P::from_dd(DD::from_f64(1.0 + (i as f64).sin() / 3.0)))
        .collect();
    let b = a
        .iter()
        .map(|row| P::dot(row.iter().copied().zip(xs.iter().copied())))
        .collect();
    (a, b, xs)
}

/// gcr on the planted system in P, preconditioned by A's f64 rounding (its lo parts dropped) factored in P, with the
/// products by A with entry (3, 5) scaled by 1 + perturb: (relative error of x, products, converged)
fn solve<P: Precision<Native>>(coef: Coef, perturb: f64, step_tol: f64) -> (f64, usize, bool) {
    let (a, b, xs) = system::<P>();
    let ld = ld_for(N);
    let mut c = vec![vec![0.0; ld * N]; P::PARTS];
    for (i, row) in a.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            c[0][j * ld + i] = P::part(v, 0);
        }
    }
    let m = P::lu_factor(N, ld, c, false).unwrap();
    let mut ap = a.clone();
    ap[3][5] = ap[3][5] * P::from_dd(DD::new(1.0, perturb));
    let apply = |u: &[P::Scalar]| -> Result<Vec<P::Scalar>, String> {
        Ok(ap
            .iter()
            .map(|row| P::dot(row.iter().copied().zip(u.iter().copied())))
            .collect())
    };
    let precond = |r: &[P::Scalar]| -> Result<Vec<P::Scalar>, String> {
        let mut x = r.to_vec();
        P::lu_solve(&m, &mut x);
        Ok(x)
    };
    let opts = GcrOpts {
        coef,
        step_tol,
        ..Default::default()
    };
    let (x, info) = gcr::<P>(apply, precond, &b, &opts).unwrap();
    let err = x
        .iter()
        .zip(&xs)
        .map(|(&a, &b)| P::to_dd(a - b).hi.abs())
        .fold(0.0, nan_max);
    let scale = xs.iter().map(|&v| P::to_dd(v).hi.abs()).fold(0.0, nan_max);
    (err / scale, info.products, info.converged)
}

/// Pass, written before the first run: preconditioned by A's f64 rounding, gcr with its coefficients in P reaches
/// x* to 1e-29 in double-double within 6 products (step_tol 1e-28) and to 1e-60 in quad-double within 10 (step_tol
/// 1e-62); with f64 coefficients it still gives x* to 1e-12, a Newton step's worth.
#[test]
fn gcr_reaches_the_planted_solution() {
    let (e, p, ok) = solve::<Double>(Coef::Full, 0.0, 1e-28);
    println!("double-double, coefficients in P: error {e:.3e}, {p} products, converged {ok}");
    assert!(ok && e <= 1e-29 && p <= 6);
    let (e, p, ok) = solve::<Quad>(Coef::Full, 0.0, 1e-62);
    println!("quad-double, coefficients in P: error {e:.3e}, {p} products, converged {ok}");
    assert!(ok && e <= 1e-60 && p <= 10);
    let (e, p, _) = solve::<Double>(Coef::F64, 0.0, 1e-28);
    println!("double-double, f64 coefficients: error {e:.3e}, {p} products");
    assert!(e <= 1e-12);
}

/// The control: products by an A with one entry off by 1e-20 relative make gcr solve another system, whose
/// solution misses x* by far more than 1e-29.
#[test]
fn gcr_control_inexact_products_miss() {
    let (e, p, _) = solve::<Double>(Coef::Full, 1e-20, 1e-28);
    println!("control, entry (3, 5) off by 1e-20: error {e:.3e} after {p} products");
    assert!(e > 1e-25, "control did not fire");
}

/// gcr in double-double on the matrix a (by rows) with b, preconditioned by the matrix m (M^-1 by rows):
/// (x, products, converged)
fn dense_m(a: &[Vec<f64>], m: &[Vec<f64>], b: &[f64], nu: f64) -> (Vec<DD>, usize, bool) {
    let mul = |a: &[Vec<f64>], u: &[DD]| -> Vec<DD> {
        a.iter()
            .map(|row| {
                row.iter()
                    .zip(u)
                    .fold(DD::ZERO, |t, (&aij, &uj)| t + DD::from_f64(aij) * uj)
            })
            .collect()
    };
    let apply = |u: &[DD]| -> Result<Vec<DD>, String> { Ok(mul(a, u)) };
    let precond = |r: &[DD]| -> Result<Vec<DD>, String> { Ok(mul(m, r)) };
    let b: Vec<DD> = b.iter().map(|&v| DD::from_f64(v)).collect();
    let opts = GcrOpts {
        nu,
        ..Default::default()
    };
    let (x, info) = gcr::<Double>(apply, precond, &b, &opts).unwrap();
    (x, info.products, info.converged)
}

/// [`dense_m`] preconditioned by the identity
fn dense(a: &[Vec<f64>], b: &[f64], nu: f64) -> (Vec<DD>, usize, bool) {
    let id: Vec<Vec<f64>> = (0..b.len())
        .map(|i| (0..b.len()).map(|j| (i == j) as u8 as f64).collect())
        .collect();
    dense_m(a, &id, b, nu)
}

/// the cyclic shift of size n, A e_j = e_(j+1) and A e_(n-1) = sign e_0, by rows
fn shift(n: usize, sign: f64) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| match (i, j) {
                    (0, j) if j == n - 1 => sign,
                    (i, j) if i == j + 1 => 1.0,
                    _ => 0.0,
                })
                .collect()
        })
        .collect()
}

/// gcr on the shift of size n with b = e_0, whose solution is sign e_(n-1): (x is that exactly, products, converged)
fn on_shift(n: usize, sign: f64, nu: f64) -> (bool, usize, bool) {
    let mut b = vec![0.0; n];
    b[0] = 1.0;
    let (x, p, ok) = dense(&shift(n, sign), &b, nu);
    let exact = (0..n).all(|i| x[i] == DD::from_f64(if i == n - 1 { sign } else { 0.0 }));
    (exact, p, ok)
}

/// Pass, written before the first run: on the rotation [[0, -1], [1, 0]] with b = e_0, where GMRES stagnates at its
/// first step, and on the cyclic shift of size 6 with b = e_0, where it stagnates for five, gcr returns the solution
/// sign e_(n-1) exactly, converged, after n products. The control: with nu infinite (GCR's residual directions only)
/// the second direction's image vanishes on both, and gcr returns x = 0, not converged.
#[test]
fn gcr_does_not_break_down_where_gmres_stagnates() {
    for (n, sign) in [(2, -1.0), (6, 1.0)] {
        let (exact, p, ok) = on_shift(n, sign, 0.9);
        println!("shift of size {n}: exact {exact}, {p} products, converged {ok}");
        assert!(exact && p == n && ok);
        let (exact, p, ok) = on_shift(n, sign, f64::INFINITY);
        println!("control, residual directions only: exact {exact}, {p} products, converged {ok}");
        assert!(!exact && !ok, "control did not fire");
    }
}

/// Pass, written before the first run: with A = I and b = e_0, gcr returns x = e_0, converged, after one product, and
/// with b = 0 it returns x = 0, converged, after none. The control: with the singular A = diag(1, 0) and b = e_1 the
/// first direction's image vanishes while r is nonzero, and gcr reports no convergence.
#[test]
fn gcr_converges_on_an_exact_residual() {
    let id = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let (x, p, ok) = dense(&id, &[1.0, 0.0], 0.9);
    println!(
        "A = I, b = e_0: x = ({}, {}), {p} products, converged {ok}",
        x[0].hi, x[1].hi
    );
    assert!(x == [DD::ONE, DD::ZERO] && p == 1 && ok);
    let (x, p, ok) = dense(&id, &[0.0, 0.0], 0.9);
    println!("A = I, b = 0: {p} products, converged {ok}");
    assert!(x == [DD::ZERO, DD::ZERO] && p == 0 && ok);
    let (_, p, ok) = dense(&[vec![1.0, 0.0], vec![0.0, 0.0]], &[0.0, 1.0], 0.9);
    println!("control, singular A, b = e_1: {p} products, converged {ok}");
    assert!(!ok, "control did not fire");
}

/// Pass, written before the first run: with d = 2^-110, A = [[1, 0, 0], [0, 0, -d], [0, d, 0]], M^-1 = [[1, 0, 0],
/// [-d, 1, 0], [0, 0, 1]] and b = (1, d, 0), the first iteration leaves r = (0, d, 0), far below the rounding floor,
/// with x = (1, 0, 0) off by 1 along the weak direction, and the second takes a zero step. gcr goes on and returns
/// the solution (1, 0, -1) exactly, converged, after three products. The control: with nu infinite (every iteration
/// counts) the zero step ends the loop, converged, with x = (1, 0, 0).
#[test]
fn gcr_does_not_stop_on_a_zero_step_below_the_floor() {
    let d = 2f64.powi(-110);
    let a = vec![vec![1.0, 0.0, 0.0], vec![0.0, 0.0, -d], vec![0.0, d, 0.0]];
    let m = vec![vec![1.0, 0.0, 0.0], vec![-d, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
    let want = [DD::ONE, DD::ZERO, -DD::ONE];
    let (x, p, ok) = dense_m(&a, &m, &[1.0, d, 0.0], 0.9);
    println!(
        "weak block below the floor: x = ({}, {}, {}), {p} products, converged {ok}",
        x[0].hi, x[1].hi, x[2].hi
    );
    assert!(x == want && p == 3 && ok);
    let (x, p, ok) = dense_m(&a, &m, &[1.0, d, 0.0], f64::INFINITY);
    println!(
        "control, every iteration counts: x = ({}, {}, {}), {p} products, converged {ok}",
        x[0].hi, x[1].hi, x[2].hi
    );
    assert!(x != want, "control did not fire");
}

const W: usize = 8;

/// The columns of the dyadic orthogonal matrices R and S, products of reflections I - v v^T / 2 with v of four ones, and
/// sigma = 2^-100, 1, 1.5, ...: A = R diag(sigma) S^T is exact in double-double
fn weak_system() -> ([[f64; W]; W], [[f64; W]; W], [f64; W]) {
    let refl = |ones: [usize; 4], m: [[f64; W]; W]| {
        m.map(|c| {
            let s: f64 = ones.iter().map(|&i| c[i]).sum::<f64>() / 2.0;
            let mut c = c;
            ones.iter().for_each(|&i| c[i] -= s);
            c
        })
    };
    let id = std::array::from_fn(|j| std::array::from_fn(|i| (i == j) as u8 as f64));
    let r = refl([0, 1, 2, 3], refl([2, 3, 4, 5], id));
    let s = refl([1, 2, 5, 6], refl([0, 3, 4, 7], id));
    let sg = std::array::from_fn(|k| if k == 0 { 2f64.powi(-100) } else { 0.5 + 0.5 * k as f64 });
    (r, s, sg)
}

/// sum_k out_k d_k (inn_k . x) in P
fn triple<P: Precision<Native>>(
    out: &[[f64; W]; W],
    d: &[f64; W],
    inn: &[[f64; W]; W],
    x: &[P::Scalar],
) -> Vec<P::Scalar> {
    let f = |v: f64| P::from_dd(DD::from_f64(v));
    let c: Vec<P::Scalar> = (0..W)
        .map(|k| P::dot(inn[k].iter().map(|&v| f(v)).zip(x.iter().copied())) * f(d[k]))
        .collect();
    (0..W)
        .map(|i| P::dot((0..W).map(|k| f(out[k][i])).zip(c.iter().copied())))
        .collect()
}

/// The solve of A x = b for A of condition 2^102 with x and u in P and the residual in double-double, preconditioned by
/// A^-1 with its singular values off by 1 to 8 percent: (|b - A x| / |b| formed in octo-double, whether the loop
/// converged)
fn on_weak<P: Precision<Native>>() -> (f64, bool) {
    let (r, s, sg) = weak_system();
    let off: [f64; W] = std::array::from_fn(|k| (1.0 + 0.01 * (k + 1) as f64) / sg[k]);
    let b: Vec<DD> = (0..W).map(|i| DD::from_f64(1.0 + (i as f64).sin() / 3.0)).collect();
    let up = |v: DD| P::from_dd(v);
    let (x, info) = gcr_in::<P, Double>(
        |u| Ok(triple::<P>(&r, &sg, &s, u).into_iter().map(P::to_dd).collect()),
        |v| Ok(triple::<P>(&s, &off, &r, &v.iter().map(|&a| up(a)).collect::<Vec<_>>())),
        &b,
        &GcrOpts {
            step_tol: 1e-20,
            res_tol: 1e-25,
            ..Default::default()
        },
    )
    .unwrap();
    let wide: Vec<_> = x.iter().map(|&v| convert::<P, Octo>(v)).collect();
    let ax = triple::<Octo>(&r, &sg, &s, &wide);
    let most = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, nan_max);
    let to_dd = <Octo as Precision<Native>>::to_dd;
    let miss = most(&mut ax.iter().zip(&b).map(|(&a, &b)| (to_dd(a) - b).hi.abs()));
    (miss / most(&mut b.iter().map(|v| v.hi.abs())), info.converged)
}

/// Pass, written before the first run: with b along the weak direction of a matrix of condition 2^102 the directions u
/// are 2^100 times their images. With x and u in quad-double and the residual in double-double, `gcr_in` converges and
/// b - A x, formed in octo-double, is at most 1e-24 |b|. Control: with x and u in double-double too, which is
/// `gcr::<Double>`, the residual the loop updates is no longer b - A x, which stays above 1e-12 |b|.
#[test]
fn wide_directions_keep_the_residual_true() {
    let (wide, converged) = on_weak::<Quad>();
    let (narrow, says) = on_weak::<Double>();
    println!(
        "|b - A x| / |b|: u in quad-double {wide:.1e}, in double-double {narrow:.1e} (converged by its own r: {says})"
    );
    assert!(converged && wide <= 1e-24, "{wide:e}, converged {converged}");
    assert!(narrow > 1e-12, "control did not fire: {narrow:e}");
}

/// Pass, written before the first run: with step_tol 1, which any change meets, res_tol 1e-20 keeps the loop going
/// until |b - A x| <= 1e-19 |b|, and more products are spent than without it. Control: without it the loop ends above
/// that residual.
#[test]
fn res_tol_asks_for_the_residual() {
    let run = |res_tol: f64| {
        let (a, b, _) = system::<Double>();
        let ap = |u: &[DD]| -> Vec<DD> {
            a.iter()
                .map(|row| <Double as Precision<Native>>::dot(row.iter().copied().zip(u.iter().copied())))
                .collect()
        };
        let opts = GcrOpts {
            step_tol: 1.0,
            res_tol,
            ..Default::default()
        };
        let diag = |r: &[DD]| Ok(r.iter().enumerate().map(|(i, &v)| v / a[i][i]).collect());
        let (x, info) = gcr::<Double>(|u| Ok(ap(u)), diag, &b, &opts).unwrap();
        let miss = ap(&x)
            .iter()
            .zip(&b)
            .map(|(&p, &q)| (p - q).hi.abs())
            .fold(0.0, nan_max);
        assert!(info.converged);
        (miss / b.iter().map(|v| v.hi.abs()).fold(0.0, nan_max), info.products)
    };
    let (held, n) = run(1e-20);
    let (free, m) = run(f64::INFINITY);
    println!("|b - A x| / |b|: {held:.1e} after {n} products with res_tol, {free:.1e} after {m} without");
    assert!(held <= 1e-19 && n > m, "{held:e} after {n} products");
    assert!(free > 1e-19, "control did not fire: {free:e}");
}

/// The largest relative error of x over diagonal systems of 1 to 6 unknowns, a_i = 3 + i / 7 and x_i = 1 + i / 3, with
/// 1 / (2 a_i + i) as the preconditioner, and whether every solve converged. n steps exhaust the Krylov space.
fn exhausted<P: Precision<Native>>(coef: Coef) -> (f64, bool) {
    let f = |v: f64| P::from_dd(DD::from_f64(v));
    let (mut worst, mut all) = (0.0, true);
    for n in 1..=6 {
        let a: Vec<P::Scalar> = (0..n).map(|i| f(3.0 + i as f64 / 7.0)).collect();
        let x: Vec<P::Scalar> = (0..n).map(|i| f(1.0 + i as f64 / 3.0)).collect();
        let times = |u: &[P::Scalar]| -> Vec<P::Scalar> { u.iter().zip(&a).map(|(&u, &a)| u * a).collect() };
        let near = |r: &[P::Scalar]| {
            let m = (0..n).map(|i| f(1.0 / (6.0 + 9.0 * i as f64 / 7.0)));
            Ok(r.iter().zip(m).map(|(&r, m)| r * m).collect())
        };
        let opts = GcrOpts {
            coef,
            step_tol: 1e-12,
            ..Default::default()
        };
        let (y, info) = gcr::<P>(|u| Ok(times(u)), near, &times(&x), &opts).unwrap();
        all &= info.converged && info.products <= n + 1;
        for (&y, &x) in y.iter().zip(&x) {
            worst = nan_max(worst, (P::to_dd(y - x).hi / P::to_dd(x).hi).abs());
        }
    }
    (worst, all)
}

/// Pass, written before the first run: on systems of 1 to 6 unknowns the loop ends converged once the Krylov space is
/// exhausted, after at most one product more than unknowns, with x to 1e-28 in double-double, 1e-58 in quad-double
/// and 1e-14 with f64 coefficients. Control: a singular system, whose space ends before r is small, is not converged.
#[test]
fn an_exhausted_space_ends_the_loop() {
    let (d, q, c) = (
        exhausted::<Double>(Coef::Full),
        exhausted::<Quad>(Coef::Full),
        exhausted::<Double>(Coef::F64),
    );
    println!(
        "largest error: double-double {:.1e}, quad-double {:.1e}, f64 coefficients {:.1e}",
        d.0, q.0, c.0
    );
    assert!(d.1 && d.0 <= 1e-28, "{d:?}");
    assert!(q.1 && q.0 <= 1e-58, "{q:?}");
    assert!(c.1 && c.0 <= 1e-14, "{c:?}");
    let singular = |u: &[DD]| Ok(vec![u[0] * DD::from_f64(3.0), DD::ZERO]);
    let b = [DD::ONE, DD::ONE];
    let (_, info) = gcr::<Double>(singular, |r| Ok(r.to_vec()), &b, &GcrOpts::default()).unwrap();
    assert!(!info.converged, "control did not fire");
}
