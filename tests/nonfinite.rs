//! Where a residual went non-finite: `NewtonReport::non_finite_row` on a planted problem, F_i(z) = z_i - 1 (the Jacobian
//! is the identity, the root is all ones, the start is zero) with a NaN or an infinity planted in chosen rows.
//!
//! Pass criteria, fixed before the first run. n = 6 rows, in `Double`, `Quad` and `Octo`:
//! - every row k with a NaN planted in the residual at the start: `newton` with either damping rule and `newton_quasi`
//!   stop with `Stop::NotFinite`, not converged, `non_finite_row == Some(k)` and a last `fnorm` that is not finite; the
//!   same with an infinity; the last stage of `newton_ladder` carries the same row and the ladder ends there;
//! - rows 4 and 2 non-finite together: the row is 2, the first in `Problem::residual`'s order, not the largest;
//! - a NaN planted in row k only once the state has left the start (every trial of the first step): the residual rule
//!   stops with `Stop::NotFinite` and `Some(k)` after its halvings (site of the trial residual); the correction rule
//!   refuses such a trial and ends with `Stop::Refused`;
//! - `non_finite_row` is `Some` exactly when the stop is `Stop::NotFinite`: a converged run, a refused run and a run
//!   that ends at `max_iter` have `None`.
//!
//! Controls: each check is fed a wrong report and must fail (a wrong row, the last non-finite row for the first, a
//! converged report, a refused report).
use multisolver::ladder::{jacobian_ladder, newton_ladder, Prec};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{exact, newton, Damping, NewtonOpts, Stop};
use multisolver::quasi::{newton_quasi, QuasiOpts};
use multisolver::{Double, Native, NewtonReport, Octo, Precision, Problem, Quad, DD};

const N: usize = 6;

/// F_i = z_i - 1 with `bad` rows replaced by their value: always, or once z_i has left 0 (`after_start`)
struct Planted {
    bad: Vec<(usize, f64)>,
    after_start: bool,
}

impl Planted {
    fn at(row: usize, value: f64) -> Self {
        Planted {
            bad: vec![(row, value)],
            after_start: false,
        }
    }

    fn none() -> Self {
        Planted {
            bad: Vec::new(),
            after_start: false,
        }
    }
}

impl<P: Precision<Native>> Problem<P> for Planted {
    fn len(&self) -> usize {
        N
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        Ok((0..N)
            .map(|i| {
                let planted = self
                    .bad
                    .iter()
                    .find(|b| b.0 == i)
                    .filter(|_| !self.after_start || z[0][i] != 0.0);
                match planted {
                    Some(&(_, v)) => P::from_dd(DD::from_f64(v)),
                    None => P::from_raw(&z.iter().map(|p| p[i]).collect::<Vec<_>>()) - P::ONE,
                }
            })
            .collect())
    }
    fn jacobian(&self, _z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let ld = ld_for(N);
        let mut c = vec![vec![0.0; ld * N]; P::PARTS];
        for i in 0..N {
            for (q, cq) in c.iter_mut().enumerate() {
                cq[i * ld + i] = P::part(P::ONE, q);
            }
        }
        Ok((c, ld))
    }
}

#[derive(Clone, Copy, Debug)]
enum How {
    Correction,
    Residual,
    Quasi,
}

const HOWS: [How; 3] = [How::Correction, How::Residual, How::Quasi];

fn solve<P: Precision<Native>>(pr: &Planted, how: How) -> NewtonReport {
    let mut z = vec![vec![0.0; N]; P::PARTS];
    let o = NewtonOpts {
        damping: if matches!(how, How::Residual) {
            Damping::Residual
        } else {
            Damping::Correction
        },
        par: false,
        ..Default::default()
    };
    match how {
        How::Quasi => {
            let f = |z: &[&[f64]]| exact::<P, _>(pr, z, false);
            newton_quasi::<P, _, _>(pr, &mut z, &o, &QuasiOpts::default(), f)
                .unwrap()
                .0
        }
        _ => newton::<P, _>(pr, &mut z, &o).unwrap(),
    }
}

/// the check: stopped on a non-finite residual at row `k`, with the last max |F| not finite
fn reports(rep: &NewtonReport, k: usize) -> bool {
    rep.stop == Stop::NotFinite
        && !rep.converged
        && rep.non_finite_row == Some(k)
        && rep.fnorm.last().is_some_and(|f| !f.is_finite())
}

/// the check: a row is reported exactly when the stop is `Stop::NotFinite`
fn consistent(rep: &NewtonReport) -> bool {
    rep.non_finite_row.is_some() == (rep.stop == Stop::NotFinite)
}

/// every row k, a NaN and an infinity planted at the start, through every solver and precision
fn every_row<P: Precision<Native>>() -> bool {
    HOWS.iter().all(|&how| {
        (0..N).all(|k| {
            [f64::NAN, f64::INFINITY, f64::NEG_INFINITY].iter().all(|&v| {
                let rep = solve::<P>(&Planted::at(k, v), how);
                let ok = reports(&rep, k);
                if !ok {
                    println!("{how:?} row {k} value {v}: {:?} row {:?}", rep.stop, rep.non_finite_row);
                }
                ok
            })
        })
    })
}

#[test]
fn start_row_is_reported() {
    let (d, q, o) = (every_row::<Double>(), every_row::<Quad>(), every_row::<Octo>());
    println!("every row, NaN and infinities: double {d}, quad {q}, octo {o}");
    assert!(d && q && o);
}

/// the check on a wrong report: the row off by one, a converged run, a refused run
#[test]
fn control_wrong_report_fails_the_check() {
    let good = solve::<Double>(&Planted::at(3, f64::NAN), How::Correction);
    assert!(reports(&good, 3), "the planted report must pass first");
    let wrong_row = reports(&good, 4);
    let converged = solve::<Double>(&Planted::none(), How::Correction);
    let wrong_stop = reports(&converged, 3);
    let mut missing = good.clone();
    missing.non_finite_row = None;
    let no_row = reports(&missing, 3);
    let mut empty = good.clone();
    empty.fnorm.clear();
    let no_norm = reports(&empty, 3);
    println!(
        "control: wrong row {wrong_row}, converged run {wrong_stop}, row removed {no_row}, fnorm cleared {no_norm}"
    );
    assert!(!wrong_row && !wrong_stop && !no_row && !no_norm, "control did not fire");
}

/// rows 4 and 2 together: the first in residual order
#[test]
fn first_row_wins() {
    let two = Planted {
        bad: vec![(4, f64::NAN), (2, f64::INFINITY)],
        after_start: false,
    };
    let rows: Vec<bool> = HOWS.iter().map(|&h| reports(&solve::<Double>(&two, h), 2)).collect();
    // the control: the same runs against the largest row must fail
    let last: Vec<bool> = HOWS.iter().map(|&h| reports(&solve::<Double>(&two, h), 4)).collect();
    println!("first of rows 4 and 2: reported {rows:?}; control, row 4 expected {last:?}");
    assert!(rows.iter().all(|&b| b));
    assert!(last.iter().all(|&b| !b), "control did not fire");
}

/// a NaN once the state has left the start: the residual rule's trial, the correction rule's refusal
#[test]
fn trial_row_is_reported() {
    let mut residual_ok = true;
    let mut correction_ok = true;
    for k in 0..N {
        let pr = Planted {
            bad: vec![(k, f64::NAN)],
            after_start: true,
        };
        let res = solve::<Double>(&pr, How::Residual);
        let cor = solve::<Double>(&pr, How::Correction);
        println!(
            "row {k}: residual rule {:?} row {:?}; correction rule {:?} row {:?}",
            res.stop, res.non_finite_row, cor.stop, cor.non_finite_row
        );
        residual_ok &= reports(&res, k) && res.fnorm.len() == 2;
        correction_ok &= cor.stop == Stop::Refused && cor.non_finite_row.is_none();
    }
    // the control: the correction rule's refusal is not a report of a row
    let refused = solve::<Double>(
        &Planted {
            bad: vec![(1, f64::NAN)],
            after_start: true,
        },
        How::Correction,
    );
    let control = reports(&refused, 1);
    println!("trial rows: residual rule {residual_ok}, correction rule refuses {correction_ok}; control {control}");
    assert!(residual_ok && correction_ok);
    assert!(!control, "control did not fire");
}

/// the row only with `Stop::NotFinite`
#[test]
fn row_only_with_not_finite() {
    let converged = solve::<Double>(&Planted::none(), How::Correction);
    let converged_res = solve::<Double>(&Planted::none(), How::Residual);
    let refused = solve::<Double>(
        &Planted {
            bad: vec![(0, f64::NAN)],
            after_start: true,
        },
        How::Correction,
    );
    let mut z = vec![vec![0.0; N]; 2];
    let o = NewtonOpts {
        max_iter: 0,
        par: false,
        ..Default::default()
    };
    let capped = newton::<Double, _>(&Planted::none(), &mut z, &o).unwrap();
    println!(
        "stops {:?} {:?} {:?} {:?}",
        converged.stop, converged_res.stop, refused.stop, capped.stop
    );
    assert!(converged.stop == Stop::Tol && converged_res.stop == Stop::Tol);
    assert!(refused.stop == Stop::Refused && capped.stop == Stop::MaxIter);
    for rep in [&converged, &converged_res, &refused, &capped] {
        assert!(consistent(rep) && rep.non_finite_row.is_none());
    }
    // the control: a converged report given a row, and a non-finite one without, must fail the check
    let mut lying = converged.clone();
    lying.non_finite_row = Some(0);
    let mut missing = solve::<Double>(&Planted::at(0, f64::NAN), How::Correction);
    missing.non_finite_row = None;
    println!(
        "control: row on a converged report {}, row missing on a non-finite one {}",
        consistent(&lying),
        consistent(&missing)
    );
    assert!(!consistent(&lying) && !consistent(&missing), "control did not fire");
}

/// the ladder ends at the stage whose residual is not finite, and that stage's report has the row
#[test]
fn ladder_stage_has_the_row() {
    let mut all = true;
    for k in 0..N {
        let pr = Planted::at(k, f64::NAN);
        let mut z = vec![vec![0.0; N]; 2];
        let o = NewtonOpts {
            par: false,
            ..Default::default()
        };
        let rep = newton_ladder(&pr, &mut z, &jacobian_ladder(Prec::Double, 5), &o).unwrap();
        let (_, last) = rep.stages.last().unwrap();
        let ok = rep.stages.len() == 1 && !rep.converged && reports(last, k);
        println!(
            "ladder row {k}: {} stage(s), {:?} row {:?}",
            rep.stages.len(),
            last.stop,
            last.non_finite_row
        );
        all &= ok;
    }
    assert!(all);
}
