//! `newton_ladder_with`: the caller's factors for a stage and the caller's observer of the steps, on the planted
//! problem x^2 = 2 (root sqrt 2) in every precision.
use multisolver::ladder::{newton_ladder, newton_ladder_with, LadderHooks, LadderStep, Prec, Solve, Stage};
use multisolver::multidouble::linalg::ld_for;
use multisolver::newton::{Damping, FactorsIn, NewtonOpts, Stop};
use multisolver::{Native, Precision, Problem, Quad, DD};

/// x^2 - 2 in any precision
struct Sqrt2;

impl<P: Precision<Native>> Problem<P> for Sqrt2 {
    fn len(&self) -> usize {
        1
    }
    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<P::Scalar>, String> {
        let x = P::from_raw(&z.iter().map(|p| p[0]).collect::<Vec<_>>());
        Ok(vec![x * x - P::from_dd(DD::from_f64(2.0))])
    }
    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let x = P::from_raw(&z.iter().map(|p| p[0]).collect::<Vec<_>>());
        let d = x + x;
        let ld = ld_for(1);
        Ok((
            (0..P::PARTS)
                .map(|q| {
                    let mut c = vec![0.0; ld];
                    c[0] = P::part(d, q);
                    c
                })
                .collect(),
            ld,
        ))
    }
}

fn opts(tol: f64) -> NewtonOpts {
    NewtonOpts {
        tol,
        max_iter: 20,
        damping: Damping::Correction,
        par: false,
        ..NewtonOpts::default()
    }
}

/// the quad-double factors of the Jacobian at z (its leading four parts), its entry scaled by `scale`
fn quad_factors(z: &[&[f64]], scale: f64) -> Result<FactorsIn<Quad>, String> {
    let zq: Vec<&[f64]> = (0..4).map(|q| z.get(q).copied().unwrap_or(&[0.0])).collect();
    let (mut c, ld) = Problem::<Quad>::jacobian(&Sqrt2, &zq, false)?;
    if scale != 1.0 {
        for p in c.iter_mut() {
            p[0] *= scale;
        }
    }
    FactorsIn::<Quad>::factor(1, ld, c, false)
}

/// the bits of every part of z and of every max |F| a ladder's stages recorded
fn bits(z: &[Vec<f64>], fnorm: impl Iterator<Item = f64>) -> Vec<u64> {
    z.iter()
        .flatten()
        .map(|v| v.to_bits())
        .chain(fnorm.map(f64::to_bits))
        .collect()
}

/// Pass, written before the first run: a ladder of one quad-double stage (residual, Jacobian and solve) from x = 1.5
/// to tol 1e-60 converges, and the same ladder given the caller's factors, the quad-double LU of the same Jacobian
/// formed by the caller, takes the same steps to the same state, bit for bit (state and every max |F|), with the
/// caller asked once per step for stage 0. The control: the caller's factors of the Jacobian scaled by 1 + 2^-20
/// change the bits (a chord-like contraction of 2^-20 per step, more steps).
#[test]
fn caller_factors_of_the_stages_own_jacobian_are_its_own() {
    let st = [Stage::new(Prec::Quad, Prec::Quad, Solve::Quad, 20)];
    let mut z = vec![vec![1.5], vec![0.0]];
    let own = newton_ladder(&Sqrt2, &mut z, &st, &opts(1e-60)).unwrap();
    let want = bits(&z, own.stages.iter().flat_map(|s| s.1.fnorm.clone()));
    let run = |scale: f64| {
        let mut asked = Vec::new();
        let mut f = |s: usize, z: &[&[f64]]| -> Result<Option<(FactorsIn<Quad>, bool)>, String> {
            asked.push(s);
            Ok(Some((quad_factors(z, scale)?, true)))
        };
        let hooks = LadderHooks {
            factors: Some(&mut f),
            observe: None,
        };
        let mut z = vec![vec![1.5], vec![0.0]];
        let rep = newton_ladder_with(&Sqrt2, &mut z, &st, &opts(1e-60), hooks).unwrap();
        let steps = rep.stages[0].1.scale.len();
        (
            bits(&z, rep.stages.iter().flat_map(|s| s.1.fnorm.clone())),
            rep.converged,
            steps,
            asked,
        )
    };
    let (got, conv, steps, asked) = run(1.0);
    println!(
        "own: converged {}, {} steps; caller's: converged {conv}, {steps} steps, asked {asked:?}",
        own.converged,
        own.stages[0].1.scale.len()
    );
    assert!(own.converged && conv);
    assert_eq!(got, want, "the caller's factors changed the bits");
    assert!(
        asked.len() == steps && asked.iter().all(|&s| s == 0),
        "asked {asked:?} for {steps} steps"
    );
    let (ctl, _, cs, _) = run(1.0 + 2f64.powi(-20));
    println!("control: {cs} steps");
    assert_ne!(ctl, want, "control did not fire");
}

/// Pass, written before the first run: a double-double stage then a quad-double one from x = 1.5 to tol 1e-60
/// (beyond double-double, floor rule off), with an observer that ends stage 0 after its second step: stage 0 stops
/// with Stop::Observer after 2 steps, the quad-double stage converges, the observer sees stages 0, 0, then only 1,
/// and each step it sees has a finite max |dz| and lambda in (0, 1]. The control: an observer that never ends a stage
/// leaves stage 0 to stop otherwise (not Stop::Observer, more than 2 steps).
#[test]
fn the_observer_ends_a_stage_and_the_next_goes_on() {
    let st = [
        Stage::new(Prec::Double, Prec::Double, Solve::Double, 20),
        Stage::new(Prec::Quad, Prec::Quad, Solve::Quad, 20),
    ];
    let run = |cut: bool| {
        let mut seen: Vec<(usize, f64, f64)> = Vec::new();
        let mut obs = |s: &LadderStep| {
            seen.push((s.stage, s.lam, s.dz));
            !(cut && s.stage == 0 && s.it == 1)
        };
        let hooks = LadderHooks::<FactorsIn<Quad>> {
            factors: None,
            observe: Some(&mut obs),
        };
        let mut z = vec![vec![1.5], vec![0.0]];
        let rep = newton_ladder_with(&Sqrt2, &mut z, &st, &opts(1e-60), hooks).unwrap();
        (rep, seen)
    };
    let (rep, seen) = run(true);
    let s0 = &rep.stages[0].1;
    println!(
        "cut: stage 0 {:?} after {} steps, converged {}, seen {:?}",
        s0.stop,
        s0.scale.len(),
        rep.converged,
        seen.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    assert_eq!(s0.stop, Stop::Observer);
    assert_eq!(s0.scale.len(), 2);
    assert!(rep.converged && rep.stages.len() == 2);
    assert!(seen[..2].iter().all(|s| s.0 == 0) && seen[2..].iter().all(|s| s.0 == 1) && seen.len() > 2);
    assert!(seen.iter().all(|s| s.1 > 0.0 && s.1 <= 1.0 && s.2.is_finite()));
    let (ctl, _) = run(false);
    let c0 = &ctl.stages[0].1;
    println!("control: stage 0 {:?} after {} steps", c0.stop, c0.scale.len());
    assert!(c0.stop != Stop::Observer && c0.scale.len() > 2, "control did not fire");
}

/// Pass, written before the first run: a quad-double stage with the trial's own correction rule (`Damping::Own`)
/// from x = 1/8, where the full step lands at 8.0625 and raises max |F| from 1.98 to 63, converges to tol 1e-60
/// taking every step at lambda 1, where the same stage with the correction rule takes its first step at a lambda
/// below 1. Given the caller's quad-double LU of the same Jacobian it takes the same steps to the same state, bit for
/// bit, the caller asked at least once per step (the rule asks for factors at each trial). The control: the caller's
/// factors scaled by 1 + 2^-20 change the bits.
#[test]
fn the_trials_own_correction_runs_in_a_stage_on_the_callers_factors() {
    let st = [Stage::new(Prec::Quad, Prec::Quad, Solve::Quad, 40)];
    let o = |damping| NewtonOpts { damping, ..opts(1e-60) };
    let mut z = vec![vec![0.125], vec![0.0]];
    let own = newton_ladder(&Sqrt2, &mut z, &st, &o(Damping::Own)).unwrap();
    let want = bits(&z, own.stages.iter().flat_map(|s| s.1.fnorm.clone()));
    let mut zc = vec![vec![0.125], vec![0.0]];
    let corr = newton_ladder(&Sqrt2, &mut zc, &st, &o(Damping::Correction)).unwrap();
    let run = |scale: f64| {
        let mut asked = 0usize;
        let mut f = |_: usize, z: &[&[f64]]| -> Result<Option<(FactorsIn<Quad>, bool)>, String> {
            asked += 1;
            Ok(Some((quad_factors(z, scale)?, true)))
        };
        let hooks = LadderHooks {
            factors: Some(&mut f),
            observe: None,
        };
        let mut z = vec![vec![0.125], vec![0.0]];
        let rep = newton_ladder_with(&Sqrt2, &mut z, &st, &o(Damping::Own), hooks).unwrap();
        let steps = rep.stages[0].1.scale.len();
        (
            bits(&z, rep.stages.iter().flat_map(|s| s.1.fnorm.clone())),
            rep.converged,
            steps,
            asked,
        )
    };
    let (got, conv, steps, asked) = run(1.0);
    let lams = &own.stages[0].1.scale;
    println!(
        "own rule: converged {}, lambdas {lams:?}; correction rule: first lambda {:?}; caller's: converged {conv}, \
         {steps} steps, asked {asked}",
        own.converged,
        corr.stages[0].1.scale.first()
    );
    assert!(own.converged && conv && lams.iter().all(|&l| l == 1.0));
    assert!(corr.stages[0].1.scale.first().is_some_and(|&l| l < 1.0));
    assert_eq!(got, want, "the caller's factors changed the bits");
    assert!(asked >= steps, "asked {asked} for {steps} steps");
    let (ctl, _, cs, _) = run(1.0 + 2f64.powi(-20));
    println!("control: {cs} steps");
    assert_ne!(ctl, want, "control did not fire");
}
