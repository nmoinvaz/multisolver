//! The test of a solve by three solves, on problems whose answers and errors are known: the integral of cos over
//! [0, x] by the midpoint rule on n cells is sin(x) (h / 2) / sin(h / 2), h = x / n, so the x where it is 1/2 misses
//! pi / 6 by tan(x) x^2 / (24 n^2) to leading order; and the pair x + y = 1, 1e-14 (x - 0.3) = 0, which a solve to a
//! residual of 1e-10 leaves free along x.

use multisolver::confirm::{confirm, ConfirmOpts, Resolve};
use multisolver::DD;

/// x with the midpoint rule's integral of cos over [0, x] at 1/2, by Newton's method
struct Midpoint {
    cells: usize,
    steps: usize,
    solves: usize,
}

impl Resolve for Midpoint {
    type State = DD;
    fn number(&self, at: &DD) -> DD {
        *at
    }
    fn moved(&self, _at: &DD, to: DD) -> DD {
        to
    }
    fn solve(&mut self, start: &DD, finer: bool) -> Result<DD, String> {
        self.solves += 1;
        let n = if finer { 2 * self.cells } else { self.cells };
        let mut x = *start;
        for _ in 0..self.steps {
            let h = x / DD::from_f64(n as f64);
            let (mut f, mut df) = (DD::from_f64(-0.5), DD::ZERO);
            for i in 0..n {
                let c = DD::from_f64(i as f64 + 0.5);
                let (s, co) = (c * h).sin_cos();
                f = f + h * co;
                df = df + (co - h * c * s) / DD::from_f64(n as f64);
            }
            let dx = f / df;
            x = x - dx;
            if dx.hi.abs() <= 1e-28 {
                return Ok(x);
            }
        }
        Err(format!("{} steps", self.steps))
    }
}

/// Pass criteria: at 64 cells, from a guess 1 % off, the starts leave at most 1e-28 in the answers, and the grids
/// differ by 3/4 of tan(x) x^2 / (24 n^2), 1.2e-6, to 1e-3 of that. So the number is accepted at a tolerance of 1e-5,
/// with the finer grid's answer closer to pi / 6 than that, and refused at 1e-6. Three solves are made.
#[test]
fn a_grid_error_is_measured() {
    let x = std::f64::consts::FRAC_PI_6;
    let mut p = Midpoint {
        cells: 64,
        steps: 20,
        solves: 0,
    };
    let run = |p: &mut Midpoint, tol| {
        confirm(
            p,
            &DD::from_f64(1.01 * x),
            &ConfirmOpts {
                tol,
                ..ConfirmOpts::default()
            },
        )
        .unwrap()
    };
    let c = run(&mut p, 1e-5);
    let want = 0.75 * x.tan() * x * x / (24.0 * 64.0 * 64.0);
    println!("by start {:.1e}, by grid {:.4e} for {want:.4e}", c.by_start, c.by_grid);
    assert!(c.accepted && c.by_start <= 1e-28 && (c.by_grid / want - 1.0).abs() <= 1e-3);
    assert_eq!((p.solves, c.trials.len(), c.spread()), (3, 3, c.by_grid));
    assert!((c.state.unwrap().hi - x).abs() < c.by_grid);
    assert!(!run(&mut p, 1e-6).accepted);
}

/// A solve that ends at a residual of 1e-10
struct Loose {
    eps: f64,
}

impl Loose {
    fn residual(&self, (x, y): (DD, DD)) -> f64 {
        let free = (x - DD::from_f64(0.3)).hi * self.eps;
        (x + y - DD::ONE).hi.abs().max(free.abs())
    }
}

impl Resolve for Loose {
    type State = (DD, DD);
    fn number(&self, at: &(DD, DD)) -> DD {
        at.0
    }
    fn moved(&self, at: &(DD, DD), to: DD) -> (DD, DD) {
        (to, at.1)
    }
    fn solve(&mut self, start: &(DD, DD), _finer: bool) -> Result<(DD, DD), String> {
        let mut z = (start.0, DD::ONE - start.0);
        if self.residual(z) > 1e-10 {
            z = (DD::from_f64(0.3), DD::from_f64(0.7));
        }
        Ok(z)
    }
}

/// Pass criteria: with the second equation times 1e-14 every solve ends at a residual below 1e-10 and the number is
/// refused, the two starts 2e-3 of it apart in the answers; times 1 the same solve is accepted.
#[test]
fn a_number_that_the_equations_leave_free_is_refused() {
    let at = (DD::from_f64(0.31), DD::from_f64(0.69));
    let mut free = Loose { eps: 1e-14 };
    let c = confirm(&mut free, &at, &ConfirmOpts::default()).unwrap();
    let small = free.residual(c.state.unwrap()) <= 1e-10;
    println!(
        "free: accepted {}, by start {:.2e}, residual small {small}",
        c.accepted, c.by_start
    );
    assert!(small && !c.accepted && (c.by_start / (2e-3 * 0.31) - 1.0).abs() <= 1e-12);
    assert!(
        confirm(&mut Loose { eps: 1.0 }, &at, &ConfirmOpts::default())
            .unwrap()
            .accepted
    );
}

/// A solve that fails at the calls given, or returns what it is told
struct Scripted {
    ends: Vec<Result<f64, String>>,
    stuck: bool,
}

impl Resolve for Scripted {
    type State = DD;
    fn number(&self, at: &DD) -> DD {
        *at
    }
    fn moved(&self, at: &DD, to: DD) -> DD {
        if self.stuck {
            *at
        } else {
            to
        }
    }
    fn solve(&mut self, _start: &DD, _finer: bool) -> Result<DD, String> {
        self.ends.remove(0).map(DD::from_f64)
    }
}

/// Pass criteria: three answers of 2 are accepted; one that fails or is NaN, in any of the three places, refuses the
/// number with an infinite spread, and its reason is kept, and so do answers whose difference overflows. Settings that
/// a returned start would pass, a number that is not moved, also by a push that underflows, and one of zero without a
/// scale are errors.
#[test]
fn a_test_that_cannot_fail_is_an_error() {
    let two = DD::from_f64(2.0);
    let run = |ends: [Result<f64, String>; 3], stuck, at: DD, o: ConfirmOpts| {
        confirm(
            &mut Scripted {
                ends: ends.to_vec(),
                stuck,
            },
            &at,
            &o,
        )
    };
    let good = || [Ok(2.0), Ok(2.0), Ok(2.0)];
    let usual = ConfirmOpts::default();
    assert!(run(good(), false, two, usual).unwrap().accepted);
    for i in 0..3 {
        for bad in [Err("no luck".to_string()), Ok(f64::NAN)] {
            let mut ends = good();
            ends[i] = bad.clone();
            let c = run(ends, false, two, usual).unwrap();
            assert!(!c.accepted && c.spread() == f64::INFINITY, "trial {i}: {bad:?}");
            assert_eq!(c.trials[i].end.clone().err(), bad.err());
        }
    }
    let huge = run([Ok(f64::MAX), Ok(-f64::MAX), Ok(0.0)], false, two, usual).unwrap();
    assert!(!huge.accepted && huge.by_start == f64::INFINITY);
    let tiny = ConfirmOpts {
        scale: f64::from_bits(1),
        ..usual
    };
    assert!(run([Ok(0.0), Ok(0.0), Ok(0.0)], false, DD::ZERO, tiny).is_err());
    let wide = ConfirmOpts { tol: 1e-3, ..usual };
    assert!(run(good(), false, two, wide).is_err());
    assert!(run(good(), true, two, usual).is_err());
    let none = [Ok(0.0), Ok(0.0), Ok(0.0)];
    assert!(run(none.clone(), false, DD::ZERO, usual).is_err());
    assert!(
        run(none, false, DD::ZERO, ConfirmOpts { scale: 1.0, ..usual })
            .unwrap()
            .accepted
    );
}
