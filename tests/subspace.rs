//! The weak subspace, the sensitivities and Newton with a subspace removed, on a linear problem with a planted singular
//! value decomposition: A = R diag(sigma) S^T with R and S products of Householder reflections I - v v^T / 2 (v of
//! four ones, so every entry is dyadic and A is exact in double-double) and sigma = 2^-40, 2^-30, 1, 1.5, ...: its
//! weakest right singular directions are the first two columns of S, with singular values 2^-40 and 2^-30, and its
//! weakest left ones the first two columns of R.

use multisolver::multidouble::linalg::ld_for;
use multisolver::multidouble::precision::TransposeSolve;
use multisolver::newton::NewtonOpts;
use multisolver::prec::{nan_max, parts};
use multisolver::subspace::{newton_deflated, weak_pairs, weak_subspace, Factors, WeakPairs};
use multisolver::{Double, Native, Octo, Precision, Problem, Quad, DD};

const N: usize = 8;

/// I - v v^T / 2 for v with ones at the four indices given
fn householder(ones: [usize; 4]) -> Vec<Vec<DD>> {
    (0..N)
        .map(|i| {
            (0..N)
                .map(|j| {
                    let id = if i == j { 1.0 } else { 0.0 };
                    let vv = if ones.contains(&i) && ones.contains(&j) {
                        0.5
                    } else {
                        0.0
                    };
                    DD::from_f64(id - vv)
                })
                .collect()
        })
        .collect()
}

fn mul(a: &[Vec<DD>], b: &[Vec<DD>]) -> Vec<Vec<DD>> {
    (0..N)
        .map(|i| {
            (0..N)
                .map(|j| (0..N).fold(DD::ZERO, |t, k| t + a[i][k] * b[k][j]))
                .collect()
        })
        .collect()
}

fn sigma() -> Vec<f64> {
    (0..N)
        .map(|i| match i {
            0 => 2f64.powi(-40),
            1 => 2f64.powi(-30),
            _ => 1.0 + 0.5 * (i - 2) as f64,
        })
        .collect()
}

/// (A, S): A = R diag(sigma) S^T by rows, and S whose columns are A's right singular directions
fn planted() -> (Vec<Vec<DD>>, Vec<Vec<DD>>) {
    let r = mul(&householder([0, 1, 2, 3]), &householder([2, 3, 4, 5]));
    let s = mul(&householder([1, 2, 5, 6]), &householder([0, 3, 4, 7]));
    let sg = sigma();
    let a = (0..N)
        .map(|i| {
            (0..N)
                .map(|j| (0..N).fold(DD::ZERO, |t, k| t + r[i][k] * DD::from_f64(sg[k]) * s[j][k]))
                .collect()
        })
        .collect();
    (a, s)
}

/// F(z) = A z - b
struct Lin {
    a: Vec<Vec<DD>>,
    b: Vec<DD>,
}

impl Problem<Double> for Lin {
    fn len(&self) -> usize {
        N
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        Ok((0..N)
            .map(|i| (0..N).fold(DD::ZERO, |t, j| t + self.a[i][j] * DD::new(z[0][j], z[1][j])) - self.b[i])
            .collect())
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(N);
        let mut c = vec![vec![0.0; ld * N]; 2];
        for (i, row) in self.a.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                (c[0][j * ld + i], c[1][j * ld + i]) = (v.hi, v.lo);
            }
        }
        Ok((c, ld))
    }
}

/// the planted problem with root z*_i = 1 + i / 8, and z*'s parts
fn lin() -> (Lin, Vec<Vec<f64>>) {
    let (a, _) = planted();
    let zs: Vec<DD> = (0..N).map(|i| DD::from_f64(1.0 + i as f64 / 8.0)).collect();
    let b = (0..N)
        .map(|i| (0..N).fold(DD::ZERO, |t, j| t + a[i][j] * zs[j]))
        .collect();
    (
        Lin { a, b },
        vec![zs.iter().map(|v| v.hi).collect(), zs.iter().map(|v| v.lo).collect()],
    )
}

/// the distance of the unit vector x from the span of S's first two columns
fn off_span(x: &[f64], s: &[Vec<DD>]) -> f64 {
    let cols: Vec<Vec<f64>> = (0..2).map(|k| (0..N).map(|i| s[i][k].hi).collect()).collect();
    let mut r = x.to_vec();
    for col in &cols {
        let c: f64 = col.iter().zip(x).map(|(a, b)| a * b).sum();
        r.iter_mut().zip(col).for_each(|(ri, ci)| *ri -= c * ci);
    }
    r.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// weak_subspace of width 2 after `iters` products: (its basis, its singular values)
fn weak(iters: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let (pr, zs) = lin();
    let f = Factors::<Double>::new(&pr, &parts(&zs), false).unwrap();
    weak_subspace::<Double>(&f, 2, iters, 7)
}

/// (largest distance of the basis from the planted span, the relative errors of the two singular values)
fn weak_errors(basis: &[Vec<f64>], sg: &[f64]) -> (f64, f64, f64) {
    let (_, s) = planted();
    let d = basis.iter().map(|b| off_span(b, &s)).fold(0.0, nan_max);
    let want = sigma();
    (d, (sg[0] / want[0] - 1.0).abs(), (sg[1] / want[1] - 1.0).abs())
}

/// the checks of a weak subspace: [its vectors in the planted span to 1e-12, each singular value to 1e-10 relative]
fn weak_checks((d, e0, e1): (f64, f64, f64)) -> [bool; 3] {
    [d <= 1e-12, e0 <= 1e-10, e1 <= 1e-10]
}

/// Pass, written before the first run: after 4 inverse iterations the subspace's vectors lie in the planted span to
/// 1e-12 and its singular values match 2^-40 and 2^-30 to 1e-10 relative. The controls: without iterations the
/// random start lies far from the span (more than 1e-2), and the converged singular values off by 1e-8 relative fail
/// both of their checks.
#[test]
fn weak_subspace_finds_the_planted_directions() {
    let (basis, sg) = weak(4);
    let (d, e0, e1) = weak_errors(&basis, &sg);
    println!("weak subspace: off the span {d:.3e}, sigma errors {e0:.3e} {e1:.3e}");
    assert_eq!(weak_checks((d, e0, e1)), [true; 3]);
    let (b0, sg0) = weak(0);
    let (d, _, _) = weak_errors(&b0, &sg0);
    println!("control, no iterations: off the span {d:.3e}");
    assert!(
        d > 1e-2 && !weak_checks(weak_errors(&b0, &sg0))[0],
        "control did not fire"
    );
    let off: Vec<f64> = sg.iter().map(|v| v * (1.0 + 1e-8)).collect();
    let e = weak_errors(&basis, &off);
    println!(
        "control, singular values off by 1e-8: sigma errors {:.3e} {:.3e}",
        e.1, e.2
    );
    assert_eq!(weak_checks(e), [true, false, false], "control did not fire");
}

/// the diagonal of [`Scaled`]'s Jacobian over s: the weak pair 1, 2 well apart from the rest, so that 4 inverse
/// iterations resolve it
const SCALED: [f64; N] = [1.0, 2.0, 1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0];

/// F(z) = s diag(SCALED) (z - 1): a uniformly scaled Jacobian whose weakest directions are e_0 and e_1, with
/// singular values s and 2 s
struct Scaled(f64);

impl Problem<Double> for Scaled {
    fn len(&self) -> usize {
        N
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        Ok((0..N)
            .map(|i| DD::from_f64(self.0 * SCALED[i]) * (DD::new(z[0][i], z[1][i]) - DD::ONE))
            .collect())
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(N);
        let mut c = vec![vec![0.0; ld * N]; 2];
        for i in 0..N {
            c[0][i * ld + i] = self.0 * SCALED[i];
        }
        Ok((c, ld))
    }
}

/// Pass: at s = 1e-100 and 1e100, where (J^T J)^-1 reaches 1e200 and 1e-200 and the
/// squares of the subspace's entries overflow and underflow, weak_subspace of width 2 after 4 iterations gives
/// vectors within 1e-12 of span(e_0, e_1) and singular values s and 2 s to 1e-10 relative. The control: without
/// iterations the random start lies far from that span (more than 1e-2).
#[test]
fn weak_subspace_at_extreme_scales() {
    let zero = vec![vec![0.0; N]; 2];
    for scale in [1e-100, 1e100] {
        let f = Factors::<Double>::new(&Scaled(scale), &parts(&zero), false).unwrap();
        let run = |iters: usize| {
            let (basis, sg) = weak_subspace::<Double>(&f, 2, iters, 7);
            let d = basis
                .iter()
                .map(|b| b[2..].iter().map(|v| v * v).sum::<f64>().sqrt())
                .fold(0.0, nan_max);
            (d, (sg[0] / scale - 1.0).abs(), (sg[1] / (2.0 * scale) - 1.0).abs())
        };
        let (d, e0, e1) = run(4);
        println!("s {scale:e}: off the span {d:.3e}, sigma errors {e0:.3e} {e1:.3e}");
        assert_eq!(weak_checks((d, e0, e1)), [true; 3]);
        let (d, _, _) = run(0);
        println!("control, no iterations: off the span {d:.3e}");
        assert!(d > 1e-2, "control did not fire");
    }
}

/// |A^T y - e_k| / (|A| |y|), NaN where any entry is
fn transpose_residual(a: &[Vec<DD>], y: &[DD], k: usize) -> f64 {
    let amax = a.iter().flatten().map(|v| v.hi.abs()).fold(0.0, nan_max);
    let ymax = y.iter().map(|v| v.hi.abs()).fold(0.0, nan_max);
    (0..N)
        .map(|j| {
            let aty = (0..N).fold(DD::ZERO, |t, i| t + a[i][j] * y[i]);
            (aty - if j == k { DD::ONE } else { DD::ZERO }).hi.abs()
        })
        .fold(0.0, nan_max)
        / (amax * ymax)
}

/// y = the sensitivity of unknown k, or (control) J^-1 e_k in its place
fn sensitivity(k: usize, transpose: bool) -> (Lin, Vec<DD>) {
    let (pr, zs) = lin();
    let f = Factors::<Double>::new(&pr, &parts(&zs), false).unwrap();
    let y = if transpose {
        f.sensitivity(k)
    } else {
        let mut e = vec![DD::ZERO; N];
        e[k] = DD::ONE;
        f.solve(&e)
    };
    (pr, y)
}

/// Pass, written before the first run: the sensitivity y = J^-T e_k solves A^T y = e_k to 1e-30 relative to |A| |y|,
/// for every k. The controls: J^-1 e_k, the solve without the transpose, misses for this unsymmetric A by more than
/// 1e-3, and a sensitivity with one entry NaN fails the check.
#[test]
fn sensitivity_solves_the_transpose() {
    let accurate = |e: f64| e <= 1e-30;
    let e = (0..N)
        .map(|k| {
            let (pr, y) = sensitivity(k, true);
            transpose_residual(&pr.a, &y, k)
        })
        .fold(0.0, nan_max);
    let (pr, y) = sensitivity(3, false);
    let c = transpose_residual(&pr.a, &y, 3);
    println!("sensitivity: residual {e:.3e}; control, J^-1 e_k {c:.3e}");
    assert!(accurate(e));
    assert!(c > 1e-3, "control did not fire");
    let (pr, mut y) = sensitivity(3, true);
    y[5] = DD::from_f64(f64::NAN);
    let n = transpose_residual(&pr.a, &y, 3);
    println!("control, one entry NaN: {n:.3e}");
    assert!(!accurate(n), "NaN control did not fire");
}

/// Pass, written before the first run: Newton from z* + delta with the planted weak span removed from its steps leaves
/// delta's component along the span unchanged (to 1e-25) and removes the rest (to 1e-25). The control: plain Newton
/// moves along the span, by more than 1e-6.
#[test]
fn deflated_newton_never_moves_along_the_subspace() {
    let (pr, zs) = lin();
    let (_, s) = planted();
    let f = Factors::<Double>::new(&pr, &parts(&zs), false).unwrap();
    let (basis, _) = weak_subspace::<Double>(&f, 2, 6, 7);
    let start: Vec<Vec<f64>> = vec![
        zs[0]
            .iter()
            .enumerate()
            .map(|(i, v)| v + 1e-3 * (1.0 + i as f64 / 3.0))
            .collect(),
        zs[1].clone(),
    ];
    // (|component of z - start along the span|, |component of z - z* off the span|)
    let measure = |z: &[Vec<f64>]| {
        let dz: Vec<f64> = (0..N)
            .map(|i| (DD::new(z[0][i], z[1][i]) - DD::new(start[0][i], start[1][i])).hi)
            .collect();
        let de: Vec<f64> = (0..N)
            .map(|i| (DD::new(z[0][i], z[1][i]) - DD::new(zs[0][i], zs[1][i])).hi)
            .collect();
        let along: f64 = (0..2)
            .map(|k| (0..N).map(|i| s[i][k].hi * dz[i]).sum::<f64>().abs())
            .fold(0.0, nan_max);
        (along, off_span(&de, &s))
    };
    // [unmoved along the span to 1e-25, converged off it to 1e-25]
    let checks = |(along, off): (f64, f64)| [along <= 1e-25, off <= 1e-25];
    let opts = NewtonOpts {
        tol: 1e-28,
        max_iter: 3,
        ..Default::default()
    };
    let mut z = start.clone();
    newton_deflated::<Double, _>(&pr, &mut z, &opts, &basis).unwrap();
    let (along, off) = measure(&z);
    println!("deflated Newton: moved along the span {along:.3e}, left off the span {off:.3e}");
    assert_eq!(checks((along, off)), [true; 2]);
    let mut z = start.clone();
    multisolver::newton::newton::<Double, _>(&pr, &mut z, &opts).unwrap();
    let (along, off) = measure(&z);
    println!("control, plain Newton: moved along the span {along:.3e}, left off it {off:.3e}");
    assert!(
        along > 1e-6 && checks((along, off)) == [false, true],
        "control did not fire"
    );
    let (along, off) = measure(&start);
    println!("control, the start: moved along the span {along:.3e}, left off it {off:.3e}");
    assert_eq!(checks((along, off)), [true, false], "control did not fire");
}

/// Pass, written before the first run: on the planted matrix, whose smallest singular value is 2^-40, ||A||_1 from
/// the factors equals the largest column sum of |A| to 1e-15, and the estimate of ||A^-1||_1 lies between a third of
/// its exact value (the largest column sum of |A^-1|, from the solves of the unit vectors) and that value times
/// 1 + 1e-12. The controls: estimates four times too large and four times too small fail the check, and twice ||A||_1
/// fails the norm's.
#[test]
fn condition_estimate_of_the_planted_matrix() {
    let (pr, zs) = lin();
    let f = Factors::<Double>::new(&pr, &parts(&zs), false).unwrap();
    let norm1 = (0..N)
        .map(|j| (0..N).map(|i| pr.a[i][j].hi.abs()).sum::<f64>())
        .fold(0.0, nan_max);
    let exact = (0..N)
        .map(|k| {
            let mut e = vec![DD::ZERO; N];
            e[k] = DD::ONE;
            f.solve(&e).iter().map(|v| v.hi.abs()).sum::<f64>()
        })
        .fold(0.0, nan_max);
    let est = f.inv_norm1();
    let ok = |e: f64| e >= exact / 3.0 && e <= exact * (1.0 + 1e-12);
    let norm_ok = |x: f64| (x / norm1 - 1.0).abs() <= 1e-15;
    println!(
        "||A||_1 {:.6e} (factors {:.6e}); ||A^-1||_1 {exact:.6e}, estimate {est:.6e}; cond1 {:.3e}",
        norm1,
        f.norm1,
        f.cond1()
    );
    assert!(norm_ok(f.norm1) && ok(est));
    assert!(!ok(4.0 * est) && !ok(est / 4.0), "control did not fire");
    assert!(!norm_ok(2.0 * f.norm1), "norm control did not fire");
}

/// F(z) = d (z - 1) in n unknowns: the Jacobian d I
struct Diag {
    d: f64,
    n: usize,
}

impl Problem<Double> for Diag {
    fn len(&self) -> usize {
        self.n
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        Ok((0..self.n)
            .map(|i| DD::from_f64(self.d) * (DD::new(z[0][i], z[1][i]) - DD::ONE))
            .collect())
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(self.n);
        let mut c = vec![vec![0.0; ld * self.n]; 2];
        for i in 0..self.n {
            c[0][i * ld + i] = self.d;
        }
        Ok((c, ld))
    }
}

/// Pass, written before the first run: for J = 2^-1018 I in 32 unknowns, where ||J^-1||_1 = 2^1018 is finite but
/// twice the alternating vector's solve would overflow, the estimate is 2^1018 and the condition number 1, both to
/// 1e-15 relative. The controls: an infinite estimate of either, what the unscaled fallback gave, fails the check
/// with the other right.
#[test]
fn condition_estimate_near_overflow() {
    let pr = Diag {
        d: 2f64.powi(-1018),
        n: 32,
    };
    let z = vec![vec![1.0; 32], vec![0.0; 32]];
    let f = Factors::<Double>::new(&pr, &parts(&z), false).unwrap();
    let ok = |inv: f64, cond: f64| (inv / 2f64.powi(1018) - 1.0).abs() <= 1e-15 && (cond - 1.0).abs() <= 1e-15;
    let (inv, cond) = (f.inv_norm1(), f.cond1());
    println!("2^-1018 I: ||J^-1||_1 {inv:e}, cond1 {cond}");
    assert!(ok(inv, cond));
    assert!(!ok(f64::INFINITY, cond), "inverse-norm control did not fire");
    assert!(!ok(inv, f64::INFINITY), "condition control did not fire");
}

/// the factors in P of the planted matrix times 2^e
fn factors<P: TransposeSolve<Native>>(e: i32) -> Factors<P> {
    let (a, _) = planted();
    let ld = ld_for(N);
    let mut c = vec![vec![0.0; ld * N]; P::PARTS];
    for (i, row) in a.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            (c[0][j * ld + i], c[1][j * ld + i]) = (v.hi * 2f64.powi(e), v.lo * 2f64.powi(e));
        }
    }
    Factors {
        n: N,
        lu: P::lu_factor(N, ld, c, false).unwrap(),
        norm1: 0.0,
    }
}

/// log2 of the largest errors of the two weakest pairs: [the right directions against S's columns, the left against
/// R's, the singular values relative to 2^-40 and 2^-30], each pair's common sign taken from its right direction
fn pair_errors<P: TransposeSolve<Native>>(p: &WeakPairs<P>) -> [f64; 3] {
    let r = mul(&householder([0, 1, 2, 3]), &householder([2, 3, 4, 5]));
    let (_, s) = planted();
    let hi = |x: P::Scalar| P::to_dd(x).hi;
    let mut e = [0.0f64; 3];
    for k in 0..2 {
        let i = (0..N)
            .max_by(|&a, &b| s[a][k].hi.abs().total_cmp(&s[b][k].hi.abs()))
            .unwrap();
        let sign = P::from_dd(DD::from_f64((hi(p.right[k][i]) * s[i][k].hi).signum()));
        for i in 0..N {
            e[0] = nan_max(e[0], hi(p.right[k][i] * sign - P::from_dd(s[i][k])).abs());
            e[1] = nan_max(e[1], hi(p.left[k][i] * sign - P::from_dd(r[i][k])).abs());
        }
        let want = P::from_dd(DD::from_f64(1.0 / sigma()[k]));
        e[2] = nan_max(e[2], hi(p.sigma[k] * want - P::ONE).abs());
    }
    e.map(f64::log2)
}

/// Pass, written before the first run: from a random start, after 2, 4 and 8 rounds in double-, quad- and octo-double,
/// the two weakest pairs' right directions, left directions and singular values are the planted ones to 2^(48 - 52
/// parts), the solves' rounding times the condition number 2^43 and 2^5 of slack; continued from there at the same
/// factors by one round they still are. Controls: without a round no error meets the bound; with the left and right
/// directions exchanged the directions fail; and the f64 right directions of `weak_subspace`, taken to octo-double,
/// miss its bound.
#[test]
fn weak_pairs_are_the_planted_ones_in_the_solves_precision() {
    fn run<P: TransposeSolve<Native>>(name: &str, iters: usize) {
        let f = factors::<P>(0);
        let bound = 48.0 - 52.0 * P::PARTS as f64;
        let ok = |e: [f64; 3]| e.map(|x| x <= bound);
        let p = weak_pairs(&f, 2, iters, 7);
        let e = pair_errors(&p);
        let next = pair_errors(&p.at(&f, 1));
        let raw = pair_errors(&weak_pairs(&f, 2, 0, 7));
        println!("{name}: log2 of the errors (right, left, sigma) {e:.0?}, bound {bound}; without a round {raw:.0?}");
        assert_eq!(
            (ok(e), ok(next)),
            ([true; 3], [true; 3]),
            "{name}: {e:?}, continued {next:?}"
        );
        assert!(ok(raw) == [false; 3], "{name}: control without a round: {raw:?}");
        let swapped = WeakPairs::<P> {
            right: p.left,
            left: p.right,
            sigma: p.sigma,
        };
        assert_eq!(
            ok(pair_errors(&swapped)),
            [false, false, true],
            "{name}: control, sides exchanged"
        );
    }
    run::<Double>("double", 2);
    run::<Quad>("quad", 4);
    run::<Octo>("octo", 8);
    let f = factors::<Octo>(0);
    let mut p = weak_pairs(&f, 2, 8, 7);
    let octo = |v: &Vec<f64>| {
        v.iter()
            .map(|&x| <Octo as Precision<Native>>::from_dd(DD::from_f64(x)))
            .collect()
    };
    p.right = weak_subspace(&f, 2, 8, 7).0.iter().map(octo).collect();
    let e = pair_errors(&p)[0];
    assert!(
        e > 48.0 - 52.0 * 8.0,
        "control: f64 directions passed in octo-double, 2^{e:.0}"
    );
}

/// Pass, written before the first run: with the planted matrix times 2^600 and 2^-600, where the squares of J^-T's
/// columns underflow and overflow, the pairs in double-, quad- and octo-double are the planted ones to the bound of
/// `weak_pairs_are_the_planted_ones_in_the_solves_precision`, the singular values times 2^600 and 2^-600. Control: read
/// without that factor the singular values fail, and the directions do not.
#[test]
fn weak_pairs_at_extreme_scales() {
    fn run<P: TransposeSolve<Native>>(name: &str, iters: usize) {
        let ok = |p: &WeakPairs<P>| pair_errors(p).map(|x| x <= 48.0 - 52.0 * P::PARTS as f64);
        for e in [600, -600] {
            let mut p = weak_pairs(&factors::<P>(e), 2, iters, 7);
            assert_eq!(ok(&p), [true, true, false], "{name}, 2^{e}: control, unscaled");
            let back = P::from_dd(DD::from_f64(2f64.powi(-e)));
            p.sigma.iter_mut().for_each(|s| *s = *s * back);
            println!("{name}, 2^{e}: log2 of the errors {:.0?}", pair_errors(&p));
            assert_eq!(ok(&p), [true; 3], "{name}, 2^{e}: {:?}", pair_errors(&p));
        }
    }
    run::<Double>("double", 2);
    run::<Quad>("quad", 4);
    run::<Octo>("octo", 8);
}

/// Pass, written before the first run: of J = diag(1 + 2^-60, 1) from the unit vectors, and of J = diag(1, 1 + 2^-70)
/// from the unit vectors turned by the angle of (3, 4) / 5, no iterations in double-double give the singular value 1
/// first, the difference of the two to 2^-95 and the unit vectors to 2^-28 (the rotations end at 2^-100 of the columns'
/// norms, which the relative gap 2^-69 of their squares turns into 2^-31). Controls: the pairs in the other order fail
/// the order, and the turned start fails the directions.
#[test]
fn pairs_closer_than_an_f64_are_told_apart() {
    let two = |d: [DD; 2]| {
        let ld = ld_for(2);
        let mut c = vec![vec![0.0; ld * 2]; 2];
        for (j, v) in d.iter().enumerate() {
            (c[0][j * ld + j], c[1][j * ld + j]) = (v.hi, v.lo);
        }
        Factors::<Double> {
            n: 2,
            lu: <Double as Precision<Native>>::lu_factor(2, ld, c, false).unwrap(),
            norm1: 0.0,
        }
    };
    // (the weakest first, by the gap; the largest error of the directions, weakest k)
    let read = |p: &WeakPairs<Double>, k: usize, gap: f64| {
        let first = ((p.sigma[1] - p.sigma[0]) - DD::from_f64(gap)).hi.abs() <= 2f64.powi(-95);
        let off = |v: &[DD], k: usize| nan_max((v[k].hi.abs() - 1.0).abs(), v[1 - k].hi.abs());
        let e = [&p.right, &p.left].map(|m| nan_max(off(&m[0], k), off(&m[1], 1 - k)));
        (first, nan_max(e[0], e[1]))
    };
    let f = DD::from_f64;
    let from = |right: Vec<Vec<DD>>| WeakPairs::<Double> {
        left: right.clone(),
        right,
        sigma: vec![DD::ONE; 2],
    };
    let small = 2f64.powi(-28);
    let units = from(vec![vec![DD::ONE, DD::ZERO], vec![DD::ZERO, DD::ONE]]);
    let mut p = units.at(&two([DD::ONE + f(2f64.powi(-60)), DD::ONE]), 0);
    let (first, off) = read(&p, 1, 2f64.powi(-60));
    println!("diag(1 + 2^-60, 1): weakest first {first}, directions off by {off:.1e}");
    assert!(first && off <= small);
    p.sigma.reverse();
    assert!(!read(&p, 1, 2f64.powi(-60)).0, "control, the other order");
    let turned = from(vec![vec![f(0.6), f(0.8)], vec![f(-0.8), f(0.6)]]);
    let p = turned.at(&two([DD::ONE, DD::ONE + f(2f64.powi(-70))]), 0);
    let (first, off) = read(&p, 0, 2f64.powi(-70));
    println!("diag(1, 1 + 2^-70), turned: weakest first {first}, directions off by {off:.1e}");
    assert!(first && off <= small);
    assert!(read(&turned, 0, 0.0).1 > small, "control, the turned start");
}

/// Pass criteria: of each unknown k, at the planted A with its two weakest triples, `along` is |S_k0| 2^40 and
/// |S_k1| 2^30, `rest` the root of the sum of (S_ki / sigma_i)^2 over the others and `most` that over all, each to
/// 1e-13 of `most`, in all three precisions; and to 1e-13 of itself for `rest`, which is 1e-12 of `most`. Moving b by
/// 2^-60 along left\[0\] moves the unknown by 2^-60 `along`\[0\] to 1e-13 of that. Of triples taken without a round the
/// squares of `along` and `rest` add up to that of `most` to 1e-13 all the same. Controls: the number's row of S
/// read one row off, and the residual put along right\[0\], must miss.
#[test]
fn drift_is_the_planted_one() {
    fn run<P: TransposeSolve<Native>>(name: &str) {
        let (f, s, sg) = (factors::<P>(0), planted().1, sigma());
        let p = weak_pairs(&f, 2, 8, 7);
        let unit = |k: usize| -> Vec<P::Scalar> { (0..N).map(|i| if i == k { P::ONE } else { P::ZERO }).collect() };
        let root = |k: usize, from: usize| (from..N).map(|i| (s[k][i].hi / sg[i]).powi(2)).sum::<f64>().sqrt();
        let miss = |k: usize, at: usize| {
            let d = p.drift(&f, &unit(k));
            let want = [s[at][0].hi.abs() / sg[0], s[at][1].hi.abs() / sg[1], root(at, 0)];
            let got = [d.along[0], d.along[1], d.most];
            let off = got
                .iter()
                .zip(want)
                .map(|(g, w)| (g - w).abs() / d.most)
                .fold(0.0, nan_max);
            (off, (d.rest - root(at, 2)).abs() / root(at, 2))
        };
        // the unknowns that the weakest direction moves
        let moved: Vec<usize> = (0..N).filter(|&k| s[k][0].hi != 0.0).collect();
        let step = DD::from_f64(2f64.powi(-60));
        let shift = |k: usize, by: &[P::Scalar]| {
            let db: Vec<P::Scalar> = by.iter().map(|&x| x * P::from_dd(step)).collect();
            let want = 2f64.powi(-60) * p.drift(&f, &unit(k)).along[0];
            (P::to_dd(f.solve(&db)[k]).hi.abs() - want).abs() / want
        };
        let off = (0..N)
            .map(|k| miss(k, k))
            .fold((0.0, 0.0), |a, b| (nan_max(a.0, b.0), nan_max(a.1, b.1)));
        let moves = moved.iter().map(|&k| shift(k, &p.left[0])).fold(0.0, nan_max);
        println!(
            "{name}: off by {:.1e}, rest by {:.1e}, a real shift by {moves:.1e}",
            off.0, off.1
        );
        assert!(off.0 <= 1e-13 && off.1 <= 1e-13 && moves <= 1e-13);
        // triples far from converged still split the whole into parts that add up
        let raw = weak_pairs(&f, 2, 0, 7);
        for k in 0..N {
            let d = raw.drift(&f, &unit(k));
            let sum = d
                .along
                .iter()
                .chain([&d.rest])
                .map(|x| (x / d.most).powi(2))
                .sum::<f64>();
            assert!((sum - 1.0).abs() <= 1e-13, "{name}, unknown {k}: {sum}");
        }
        assert!((0..N).any(|k| miss(k, (k + 1) % N).0 > 1e-13));
        assert!(moved.iter().any(|&k| shift(k, &p.right[0]) > 1e-13));
    }
    run::<Double>("Double");
    run::<Quad>("Quad");
    run::<Octo>("Octo");
}
