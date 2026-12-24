//! `locate` on series whose noise is relative to each coefficient, c_k (1 + delta xi_k): the rounding noise of a walker,
//! on the weak singularities of #206, the entire functions and a series of noise only. The design (series, amplitudes,
//! definitions, pass rules, controls) was written before the first run of record (negative-mass notes/warp/
//! locate_rounding.md, section 0, issue #252).
//!
//! Lanes as in tests/locate.rs: f64 (K = 30 orders), double-double (60), quad-double (120). Series types (index = the
//! `SERIES` order): W1p, W1d, W2p, W2d, W3p, W3d (the weak singularities of #206, pure and dressed by 1 / (1 + (u / tau)^2),
//! tau = 4 |s|), E1, E2, E3 (exp(u), exp(-3u), sin(sqrt v) / sqrt v) and N0 (white coefficients). xi_k is standard normal
//! (xorshift64 and Box-Muller), seeds 1 ... 100.
//!
//! A result is *resolved* when its kind is `Real` or `Pair`, *right* when it is a `Real` whose error of s is within the
//! bar of s, and *confidently wrong* when it is resolved and not right (a series with no singularity has no truth: every
//! resolved result is wrong). The rule: in every gated cell 100 x wrong <= resolved.
//!
//! The mutations, `LOCATE_ROUNDING_MUTATE=<name>`: `shift-s`, `flip-sign`, `shrink-bar`, `loose-bar`, `xi-scaled`,
//! `drop-noise`, `rate-loose`. Each makes the test that checks what it breaks exit non-zero; `controls_fire` runs them all
//! in one process and passes only when each fires.
//!
//! The sweep: `LOCATE_ROUNDING_SHARD=i/n` (cells with index mod n = i), `LOCATE_ROUNDING_SERIES=W1d,E1`,
//! `LOCATE_ROUNDING_LANES=F64,Qd`, `LOCATE_ROUNDING_COLS=j2,a` restrict the cells:
//! `cargo test --release --test locate_rounding rounding_sweep -- --ignored --nocapture --test-threads 1`.
use multisolver::locate::{locate, Kind, Location, Model, Opts, Real};
use multisolver::multidouble::{dd::DD, qd::QD};
use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Lane {
    F64,
    Dd,
    Qd,
}

const LANES: [Lane; 3] = [Lane::F64, Lane::Dd, Lane::Qd];

impl Lane {
    /// the highest order K
    fn k(self) -> usize {
        match self {
            Lane::F64 => 30,
            Lane::Dd => 60,
            Lane::Qd => 120,
        }
    }
    /// the rounding unit 2^(-52 n)
    fn unit(self) -> f64 {
        match self {
            Lane::F64 => <f64 as Real>::UNIT,
            Lane::Dd => <DD as Real>::UNIT,
            Lane::Qd => <QD as Real>::UNIT,
        }
    }
    /// the noise of #191's cases and of #206
    fn anchor(self) -> f64 {
        match self {
            Lane::F64 => 1e-10,
            Lane::Dd => 1e-19,
            Lane::Qd => 1e-38,
        }
    }
    fn index(self) -> u64 {
        match self {
            Lane::F64 => 0,
            Lane::Dd => 1,
            Lane::Qd => 2,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Lane::F64 => "F64",
            Lane::Dd => "Dd",
            Lane::Qd => "Qd",
        }
    }
}

macro_rules! in_lane {
    ($lane:expr, $f:ident($($arg:expr),*)) => {
        match $lane {
            Lane::F64 => $f::<f64>($($arg),*),
            Lane::Dd => $f::<DD>($($arg),*),
            Lane::Qd => $f::<QD>($($arg),*),
        }
    };
}

/// the mutations of the controls
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mutation {
    None,
    ShiftS,
    FlipSign,
    ShrinkBar,
    LooseBar,
    XiScaled,
    DropNoise,
    RateLoose,
}

const MUTATIONS: [(&str, Mutation); 7] = [
    ("shift-s", Mutation::ShiftS),
    ("flip-sign", Mutation::FlipSign),
    ("shrink-bar", Mutation::ShrinkBar),
    ("loose-bar", Mutation::LooseBar),
    ("xi-scaled", Mutation::XiScaled),
    ("drop-noise", Mutation::DropNoise),
    ("rate-loose", Mutation::RateLoose),
];

/// the mutation named by LOCATE_ROUNDING_MUTATE (none when unset); an unknown name panics
fn env_mutation() -> Mutation {
    match std::env::var("LOCATE_ROUNDING_MUTATE") {
        Err(_) => Mutation::None,
        Ok(v) if v.is_empty() => Mutation::None,
        Ok(v) => {
            MUTATIONS
                .iter()
                .find(|(n, _)| *n == v)
                .unwrap_or_else(|| panic!("unknown LOCATE_ROUNDING_MUTATE {v}"))
                .1
        }
    }
}

// ---- the generator (the first lines are those of tests/locate.rs, so that the states are #206's) ----

/// a deterministic sequence of unit variance (xorshift, uniform on [-sqrt 3, sqrt 3)): only for the 16 draws that
/// discard the start of a stream
fn noise(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 3f64.sqrt()
}

/// the state of a seed and a tag: a fixed mix of the two, then the first 16 draws discarded
fn noise_state(seed: u64, tag: u64) -> u64 {
    let mut st =
        0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ tag.wrapping_mul(0xA24B_AED4_963E_E407);
    assert!(st != 0);
    for _ in 0..16 {
        noise(&mut st);
    }
    st
}

/// a uniform on (0, 1)
fn uniform(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// a standard normal from two uniforms (Box-Muller, the cosine branch)
fn normal(state: &mut u64) -> f64 {
    let a = uniform(state);
    let b = uniform(state);
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

// ---- the series ----

#[derive(Clone, Copy, Debug)]
enum Base {
    /// (1 - u / s)^alpha, dressed or not
    Weak { alpha: f64, s: f64, dressed: bool },
    /// exp(u), exp(-3u), sin(sqrt v) / sqrt v
    Entire(usize),
    /// white coefficients of unit variance
    White,
}

#[derive(Clone, Copy, Debug)]
struct Series {
    id: &'static str,
    base: Base,
}

const SERIES: [Series; 10] = [
    Series {
        id: "W1p",
        base: Base::Weak {
            alpha: -1.0,
            s: 1.25,
            dressed: false,
        },
    },
    Series {
        id: "W1d",
        base: Base::Weak {
            alpha: -1.0,
            s: 1.25,
            dressed: true,
        },
    },
    Series {
        id: "W2p",
        base: Base::Weak {
            alpha: -0.5,
            s: -0.8,
            dressed: false,
        },
    },
    Series {
        id: "W2d",
        base: Base::Weak {
            alpha: -0.5,
            s: -0.8,
            dressed: true,
        },
    },
    Series {
        id: "W3p",
        base: Base::Weak {
            alpha: 0.5,
            s: 1.0,
            dressed: false,
        },
    },
    Series {
        id: "W3d",
        base: Base::Weak {
            alpha: 0.5,
            s: 1.0,
            dressed: true,
        },
    },
    Series {
        id: "E1",
        base: Base::Entire(0),
    },
    Series {
        id: "E2",
        base: Base::Entire(1),
    },
    Series {
        id: "E3",
        base: Base::Entire(2),
    },
    Series {
        id: "N0",
        base: Base::White,
    },
];

/// the planted singularity of a mutation: the scale of s (1 + sigma_scale)
fn sigma_scale(mu: Mutation) -> f64 {
    match mu {
        Mutation::ShiftS => 0.1,
        Mutation::FlipSign => -2.0,
        _ => 0.0,
    }
}

/// the coefficients c_0 ... c_k of (1 - u / s')^alpha, s' = s (1 + sigma_scale), by the recurrence
/// c_j = c_(j-1) (j - 1 - alpha) / (j s'), formed in T (as `part_series` of tests/locate.rs)
fn weak_series<T: Real>(alpha: f64, s: f64, sigma_scale: f64, k: usize) -> Vec<T> {
    let a = T::from_f64(s) * (T::from_f64(1.0) + T::from_f64(sigma_scale));
    let inv = T::from_f64(1.0) / a;
    let alpha = T::from_f64(alpha);
    let mut c = vec![T::from_f64(1.0)];
    for j in 1..=k {
        let f = (T::from_f64((j - 1) as f64) - alpha) / T::from_f64(j as f64);
        c.push(c[j - 1] * f * inv);
    }
    c
}

/// c times 1 / (1 + (u / tau)^2), the Cauchy product with sum_i (-1)^i (u / tau)^(2 i), formed in T
fn dress<T: Real>(c: &[T], tau: f64) -> Vec<T> {
    let k = c.len() - 1;
    let tau = T::from_f64(tau);
    let m = -(T::from_f64(1.0) / (tau * tau));
    let mut h = vec![T::from_f64(0.0); k + 1];
    let mut pw = T::from_f64(1.0);
    for i in (0..=k).step_by(2) {
        h[i] = pw;
        pw = pw * m;
    }
    (0..=k)
        .map(|n| (0..=n).fold(T::from_f64(0.0), |s, i| s + c[i] * h[n - i]))
        .collect()
}

/// the entire functions of the criterion of #206, c_0 ... c_K
fn entire_series<T: Real>(which: usize, k: usize) -> Vec<T> {
    let mut c = vec![T::from_f64(1.0)];
    for j in 1..=k {
        let prev = c[j - 1];
        c.push(match which {
            0 => prev / T::from_f64(j as f64),
            1 => (prev * T::from_f64(-3.0)) / T::from_f64(j as f64),
            _ => -prev / (T::from_f64((2 * j) as f64) * T::from_f64((2 * j + 1) as f64)),
        });
    }
    c
}

fn series_index(ser: &Series) -> u64 {
    SERIES.iter().position(|s| s.id == ser.id).unwrap() as u64
}

/// the standard normal draws of one stream (10000 + 100 series + lane: xi; 20000 + ...: the white base)
fn draws(seed: u64, family: u64, ser: &Series, lane: Lane) -> Vec<f64> {
    let mut st = noise_state(seed, family + 100 * series_index(ser) + lane.index());
    (0..=lane.k()).map(|_| normal(&mut st)).collect()
}

/// the series before noise, in the lane's arithmetic; the singularity of a weak series moved by the mutation
fn clean_series<T: Real>(ser: &Series, lane: Lane, seed: u64, mu: Mutation) -> Vec<T> {
    let k = lane.k();
    match ser.base {
        Base::Weak { alpha, s, dressed } => {
            let c = weak_series::<T>(alpha, s, sigma_scale(mu), k);
            if dressed {
                dress(&c, 4.0 * s.abs())
            } else {
                c
            }
        }
        Base::Entire(which) => entire_series::<T>(which, k),
        Base::White => draws(seed, 20000, ser, lane).into_iter().map(T::from_f64).collect(),
    }
}

/// c_k (1 + delta xi_k), the product formed in T; xi_k from the seed's stream
fn noisy_series<T: Real>(ser: &Series, lane: Lane, seed: u64, delta: f64, mu: Mutation) -> Vec<T> {
    let c = clean_series::<T>(ser, lane, seed, mu);
    let xi = draws(seed, 10000, ser, lane);
    let scale = match mu {
        Mutation::XiScaled => 1.1,
        Mutation::DropNoise => 0.0,
        _ => 1.0,
    };
    let one = T::from_f64(1.0);
    let d = T::from_f64(delta);
    c.iter()
        .zip(&xi)
        .map(|(&x, &z)| x * (one + d * T::from_f64(z * scale)))
        .collect()
}

// ---- the results ----

/// the result of one locate, in f64 (the errors NaN where there is no truth)
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct Out {
    kind: Kind,
    model: Model,
    first: usize,
    degree: usize,
    err_s: f64,
    err_a: f64,
    bar_s: f64,
    bar_a: f64,
    radius: f64,
}

fn out<T: Real>(loc: Option<Location<T>>, truth: Option<(f64, f64)>) -> Option<Out> {
    let l = loc?;
    let n = &l.nearest;
    let (err_s, err_a) = truth.map_or((f64::NAN, f64::NAN), |(s, alpha)| {
        (
            (n.re - T::from_f64(s)).to_f64().hypot(n.im.to_f64()),
            (n.alpha - T::from_f64(alpha)).to_f64().abs(),
        )
    });
    Some(Out {
        kind: l.kind,
        model: l.model,
        first: l.first,
        degree: l.degree,
        err_s,
        err_a,
        bar_s: n.bar,
        bar_a: n.alpha_bar,
        radius: n.radius(),
    })
}

fn options(mu: Mutation) -> Opts {
    match mu {
        Mutation::LooseBar => Opts {
            max_rel_bar: 1e300,
            noise_factor: 0.0,
            ..Opts::default()
        },
        _ => Opts::default(),
    }
}

/// locate on the series of a seed: the truth of a weak series is its (unmutated) s and alpha
fn run_one<T: Real>(ser: &Series, lane: Lane, seed: u64, delta: f64, mu: Mutation) -> Option<Out> {
    let c = noisy_series::<T>(ser, lane, seed, delta, mu);
    let truth = match ser.base {
        Base::Weak { alpha, s, .. } => Some((s, alpha)),
        _ => None,
    };
    out(locate(&c, &options(mu)), truth)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    NoLocation,
    Unresolved,
    Right,
    ConfidentlyWrong,
}

/// the verdict on one result, its bars times `bar_scale`; a NaN error is wrong
fn verdict(o: Option<Out>, bar_scale: f64) -> Verdict {
    match o {
        None => Verdict::NoLocation,
        Some(o) => match o.kind {
            Kind::Unresolved => Verdict::Unresolved,
            Kind::Pair => Verdict::ConfidentlyWrong,
            Kind::Real if o.err_s <= o.bar_s * bar_scale => Verdict::Right,
            Kind::Real => Verdict::ConfidentlyWrong,
        },
    }
}

fn bar_scale(mu: Mutation) -> f64 {
    if mu == Mutation::ShrinkBar {
        1e-3
    } else {
        1.0
    }
}

/// the rule: at most 1 confidently wrong per 100 resolved (10 per 100 under `rate-loose`)
fn rate_ok(wrong: usize, resolved: usize, mu: Mutation) -> bool {
    let per = if mu == Mutation::RateLoose { 10 } else { 1 };
    wrong * 100 <= resolved * per
}

#[derive(Clone, Debug, Default)]
struct Counts {
    none: usize,
    unresolved: usize,
    right: usize,
    wrong: usize,
    alpha_covered: usize,
    wrong_seeds: Vec<u64>,
    wrong_detail: Vec<String>,
    /// the median of the bar of s over |s| over the results, and of the error of s over the resolved ones
    med_rel_bar: f64,
    med_err: f64,
}

impl Counts {
    fn resolved(&self) -> usize {
        self.right + self.wrong
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| !x.is_nan());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// the seeds of the sweep: 1 ... 100, or LOCATE_ROUNDING_SEEDS=a..b (a diagnostic with more seeds; the checks of the
/// controls always use 1 ... 100)
fn sweep_seeds() -> (u64, u64) {
    std::env::var("LOCATE_ROUNDING_SEEDS")
        .ok()
        .filter(|v| !v.is_empty())
        .map_or((1, 100), |v| {
            let (a, b) = v.split_once("..").expect("LOCATE_ROUNDING_SEEDS=a..b");
            let (a, b): (u64, u64) = (a.parse().unwrap(), b.parse().unwrap());
            assert!(a <= b, "LOCATE_ROUNDING_SEEDS={v}: the first seed is past the last");
            (a, b)
        })
}

/// the verdicts over seeds 1 ... 100 of one series, lane and delta
fn counts(ser: &Series, lane: Lane, delta: f64, mu: Mutation) -> Counts {
    counts_seeds(ser, lane, delta, mu, (1, 100))
}

fn counts_seeds(ser: &Series, lane: Lane, delta: f64, mu: Mutation, seeds: (u64, u64)) -> Counts {
    let mut n = Counts::default();
    let (mut rel_bars, mut errs) = (Vec::new(), Vec::new());
    for seed in seeds.0..=seeds.1 {
        let o = in_lane!(lane, run_one(ser, lane, seed, delta, mu));
        if let Some(r) = o {
            rel_bars.push(r.bar_s / r.radius);
        }
        match verdict(o, bar_scale(mu)) {
            Verdict::NoLocation => n.none += 1,
            Verdict::Unresolved => n.unresolved += 1,
            Verdict::Right => {
                n.right += 1;
                let r = o.unwrap();
                errs.push(r.err_s);
                n.alpha_covered += (r.err_a <= r.bar_a * bar_scale(mu)) as usize;
            }
            Verdict::ConfidentlyWrong => {
                n.wrong += 1;
                n.wrong_seeds.push(seed);
                if n.wrong_detail.len() < 3 {
                    n.wrong_detail.push(format!("seed {seed}: {o:?}"));
                }
                if let Some(r) = o {
                    errs.push(r.err_s);
                }
            }
        }
    }
    n.med_rel_bar = median(rel_bars);
    n.med_err = median(errs);
    n
}

// ---- the cells ----

#[derive(Clone, Copy, Debug, PartialEq)]
enum Col {
    /// delta = u x 10^j
    J(i32),
    /// the noise of #191 and #206
    Anchor,
    /// delta = 10^-e in every lane, not gated
    Stress(i32),
    /// delta = 0
    Zero,
    /// delta = x in every lane, not gated: past the stress columns, to where the locator stops resolving
    Abs(f64),
}

impl Col {
    fn name(self) -> String {
        match self {
            Col::J(j) => format!("j{j}"),
            Col::Anchor => "a".into(),
            Col::Stress(e) => format!("s{e}"),
            Col::Zero => "z".into(),
            Col::Abs(x) => format!("x{x:e}"),
        }
    }
    fn delta(self, lane: Lane) -> f64 {
        match self {
            Col::J(j) => lane.unit() * 10f64.powi(j),
            Col::Anchor => lane.anchor(),
            Col::Stress(e) => 10f64.powi(-e),
            Col::Zero => 0.0,
            Col::Abs(x) => x,
        }
    }
    fn gated(self) -> bool {
        matches!(self, Col::J(_) | Col::Anchor)
    }
}

const COLS: [Col; 9] = [
    Col::J(0),
    Col::J(2),
    Col::J(4),
    Col::J(6),
    Col::J(8),
    Col::Anchor,
    Col::Stress(6),
    Col::Stress(4),
    Col::Stress(2),
];

/// the columns of the diagnostic past the stress ones (LOCATE_ROUNDING_EXTRA=1)
const EXTRA: [Col; 4] = [Col::Abs(3e-2), Col::Abs(1e-1), Col::Abs(3e-1), Col::Abs(1.0)];

fn is_weak(ser: &Series) -> bool {
    matches!(ser.base, Base::Weak { .. })
}

/// every cell in the order of the sweep: (series, lane, column); the column z only for the weak series
fn all_cells() -> Vec<(Series, Lane, Col)> {
    let mut v = Vec::new();
    for ser in SERIES {
        for lane in LANES {
            if is_weak(&ser) {
                v.push((ser, lane, Col::Zero));
            }
            for col in COLS {
                v.push((ser, lane, col));
            }
        }
    }
    if std::env::var("LOCATE_ROUNDING_EXTRA").is_ok_and(|v| v == "1") {
        for ser in SERIES {
            for lane in LANES {
                for col in EXTRA {
                    v.push((ser, lane, col));
                }
            }
        }
    }
    v
}

fn env_list(name: &str) -> Option<Vec<String>> {
    std::env::var(name)
        .ok()
        .filter(|v| !v.is_empty())
        .map(|v| v.split(',').map(str::to_owned).collect())
}

/// the cells chosen by the shard and the filters of the environment
fn selected_cells() -> Vec<(Series, Lane, Col)> {
    let shard = std::env::var("LOCATE_ROUNDING_SHARD").ok().map(|v| {
        let (i, n) = v.split_once('/').expect("LOCATE_ROUNDING_SHARD=i/n");
        (i.parse::<usize>().unwrap(), n.parse::<usize>().unwrap())
    });
    let (series, lanes, cols) = (
        env_list("LOCATE_ROUNDING_SERIES"),
        env_list("LOCATE_ROUNDING_LANES"),
        env_list("LOCATE_ROUNDING_COLS"),
    );
    if let Some((i, n)) = shard {
        assert!(i < n, "LOCATE_ROUNDING_SHARD={i}/{n}: needs i < n");
    }
    let all = all_cells();
    let known = |name: &str, list: &Option<Vec<String>>, mut names: Vec<String>| {
        names.sort();
        names.dedup();
        for x in list.iter().flatten() {
            assert!(names.contains(x), "{name}: {x} is none of {names:?}");
        }
    };
    known(
        "LOCATE_ROUNDING_SERIES",
        &series,
        all.iter().map(|(s, _, _)| s.id.to_owned()).collect(),
    );
    known(
        "LOCATE_ROUNDING_LANES",
        &lanes,
        all.iter().map(|(_, l, _)| l.name().to_owned()).collect(),
    );
    known(
        "LOCATE_ROUNDING_COLS",
        &cols,
        all.iter().map(|(_, _, c)| c.name()).collect(),
    );
    let v: Vec<_> = all
        .into_iter()
        .enumerate()
        .filter(|(i, _)| shard.is_none_or(|(s, n)| i % n == s))
        .map(|(_, c)| c)
        .filter(|(s, l, c)| {
            series.as_ref().is_none_or(|v| v.iter().any(|x| x == s.id))
                && lanes.as_ref().is_none_or(|v| v.iter().any(|x| x == l.name()))
                && cols.as_ref().is_none_or(|v| v.iter().any(|x| *x == c.name()))
        })
        .collect();
    assert!(!v.is_empty(), "the shard and the filters select no cell");
    v
}

fn cell_line(ser: &Series, lane: Lane, col: Col, delta: f64, n: &Counts, secs: f64) -> String {
    format!(
        "CELL series={} lane={} col={} seeds={} delta={:e} gated={} unresolved={} right={} wrong={} none={} resolved={} alpha_covered={} rate={} med_rel_bar={:.3e} med_err={:.3e} secs={:.1} wrong_seeds={:?}",
        ser.id,
        lane.name(),
        col.name(),
        if col == Col::Zero {
            "none".to_string()
        } else {
            format!("{}..{}", sweep_seeds().0, sweep_seeds().1)
        },
        delta,
        col.gated() as u8,
        n.unresolved,
        n.right,
        n.wrong,
        n.none,
        n.resolved(),
        n.alpha_covered,
        if rate_ok(n.wrong, n.resolved(), Mutation::None) { "ok" } else { "FAIL" },
        n.med_rel_bar,
        n.med_err,
        secs,
        n.wrong_seeds,
    )
}

/// The sweep: every selected cell is printed as it finishes (a `CELL` line, and a `WRONG` line for up to three of its
/// confidently wrong results). Fails (non-zero) when a gated cell breaks the rule; the baseline z must be right and the
/// stress columns are printed only.
/// `cargo test --release --test locate_rounding rounding_sweep -- --ignored --nocapture --test-threads 1`
#[test]
#[ignore]
fn rounding_sweep() {
    let mu = env_mutation();
    let mut broken = Vec::new();
    for (ser, lane, col) in selected_cells() {
        let delta = col.delta(lane);
        let t = std::time::Instant::now();
        let n = if col == Col::Zero {
            // one noise-free series: no seeds
            let o = in_lane!(lane, run_one(&ser, lane, 1, 0.0, mu));
            let mut n = Counts::default();
            match verdict(o, bar_scale(mu)) {
                Verdict::NoLocation => n.none = 1,
                Verdict::Unresolved => n.unresolved = 1,
                Verdict::Right => n.right = 1,
                Verdict::ConfidentlyWrong => n.wrong = 1,
            }
            if n.right != 1 {
                broken.push(format!("baseline {} {}: {o:?}", ser.id, lane.name()));
            }
            n
        } else {
            counts_seeds(&ser, lane, delta, mu, sweep_seeds())
        };
        println!("{}", cell_line(&ser, lane, col, delta, &n, t.elapsed().as_secs_f64()));
        for d in &n.wrong_detail {
            println!("WRONG series={} lane={} col={} {d}", ser.id, lane.name(), col.name());
        }
        std::io::stdout().flush().unwrap();
        if col.gated() && !rate_ok(n.wrong, n.resolved(), mu) {
            broken.push(format!(
                "{} {} {}: wrong {} of resolved {}",
                ser.id,
                lane.name(),
                col.name(),
                n.wrong,
                n.resolved()
            ));
        }
    }
    assert!(broken.is_empty(), "gate failed in {} cells: {broken:#?}", broken.len());
}

// ---- the checks (P1 to P5, A2, A3) ----

/// P1: each noise-free weak series is right, in the three lanes; the failures
fn baseline_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    for ser in SERIES.iter().filter(|s| is_weak(s)) {
        for lane in LANES {
            let o = in_lane!(lane, run_one(ser, lane, 1, 0.0, mu));
            if verdict(o, bar_scale(mu)) != Verdict::Right {
                bad.push(format!("{} {}: {o:?}", ser.id, lane.name()));
            }
        }
    }
    bad
}

/// P2: the coefficients of the pure and the dressed W series (f64, K = 30) summed at u_0 = 0.3 s against the closed form;
/// the failures
fn closed_form_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    for ser in SERIES.iter().filter(|s| is_weak(s)) {
        let Base::Weak { alpha, s, dressed } = ser.base else {
            unreachable!()
        };
        let c = clean_series::<f64>(ser, Lane::F64, 1, mu);
        let u0 = 0.3 * s;
        let sum = c.iter().rev().fold(0.0, |acc, &x| acc * u0 + x);
        let tau = 4.0 * s.abs();
        let exact = (1.0 - u0 / s).powf(alpha) / if dressed { 1.0 + (u0 / tau).powi(2) } else { 1.0 };
        let rel = ((sum - exact) / exact).abs();
        if rel.is_nan() || rel > 1e-13 {
            bad.push(format!(
                "{}: sum {sum:e} closed form {exact:e} relative {rel:e}",
                ser.id
            ));
        }
    }
    bad
}

/// P3: 10^5 draws of the generator: mean, variance and excess kurtosis; two other streams differ. The failures.
fn generator_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    let n = 100_000usize;
    let mut st = noise_state(1, 10000);
    let scale = if mu == Mutation::XiScaled { 1.1 } else { 1.0 };
    let z: Vec<f64> = (0..n).map(|_| normal(&mut st) * scale).collect();
    let mean = z.iter().sum::<f64>() / n as f64;
    let var = z.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    let kurt = z.iter().map(|x| (x - mean).powi(4)).sum::<f64>() / n as f64 / (var * var) - 3.0;
    let nf = n as f64;
    if mean.abs() > 4.0 / nf.sqrt() {
        bad.push(format!("mean {mean:e}"));
    }
    if (var - 1.0).abs() > 4.0 * (2.0 / nf).sqrt() {
        bad.push(format!("variance {var}"));
    }
    if kurt.abs() > 0.1 {
        bad.push(format!("excess kurtosis {kurt}"));
    }
    let head = |seed, tag| {
        let mut s = noise_state(seed, tag);
        (0..5).map(|_| normal(&mut s)).collect::<Vec<_>>()
    };
    if head(1, 10000) == head(2, 10000) || head(1, 10000) == head(1, 10001) {
        bad.push("two streams are equal".into());
    }
    bad
}

/// P4: delta = 1e-3 in f64 on W3p, seeds 1 ... 100: at least 29 of the 31 coefficients differ from the noise-free ones in
/// every seed, and the relative differences, pooled over the seeds, have a root mean square within 30% of delta. The
/// failures.
fn noise_reaches_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    let ser = &SERIES[4];
    let clean = clean_series::<f64>(ser, Lane::F64, 1, Mutation::None);
    let (mut sum2, mut cnt) = (0.0, 0usize);
    for seed in 1..=100u64 {
        let c = noisy_series::<f64>(ser, Lane::F64, seed, 1e-3, mu);
        let differ = c.iter().zip(&clean).filter(|(a, b)| a != b).count();
        if differ < 29 {
            bad.push(format!("seed {seed}: {differ} of 31 coefficients differ"));
        }
        for (a, b) in c.iter().zip(&clean) {
            sum2 += ((a - b) / b).powi(2);
            cnt += 1;
        }
    }
    let rms = (sum2 / cnt as f64).sqrt();
    if (rms / 1e-3 - 1.0).abs() > 0.3 {
        bad.push(format!("rms of the relative differences {rms:e}"));
    }
    bad
}

/// P5: the rule on planted pairs; the failures
fn rate_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    for (w, r, want) in [
        (0, 0, true),
        (0, 57, true),
        (1, 100, true),
        (1, 99, false),
        (2, 100, false),
        (1, 0, false),
    ] {
        if rate_ok(w, r, mu) != want {
            bad.push(format!("rate_ok({w}, {r}) is not {want}"));
        }
    }
    bad
}

/// the planted cells of the wrong-location control: W1p, W2p, W3p, f64, delta = 100 u, seeds 1 ... 100
fn planted_counts(mu: Mutation) -> Vec<(&'static str, Counts)> {
    [0usize, 2, 4]
        .iter()
        .map(|&i| {
            (
                SERIES[i].id,
                counts(&SERIES[i], Lane::F64, 100.0 * Lane::F64.unit(), mu),
            )
        })
        .collect()
}

/// A2/A3 on the planted cells: each has at least 95 resolved and obeys the rule; the failures
fn planted_cell_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    for (id, n) in planted_counts(mu) {
        if n.resolved() < 95 || !rate_ok(n.wrong, n.resolved(), mu) {
            bad.push(format!("{id} f64 j2: resolved {} wrong {}", n.resolved(), n.wrong));
        }
    }
    bad
}

/// A2 on the series of no singularity (f64, delta = 100 u): none resolved; the failures
fn null_cell_failures(mu: Mutation) -> Vec<String> {
    let mut bad = Vec::new();
    for &i in &[6usize, 7, 8, 9] {
        let n = counts(&SERIES[i], Lane::F64, 100.0 * Lane::F64.unit(), mu);
        if n.resolved() != 0 || !rate_ok(n.wrong, n.resolved(), mu) {
            bad.push(format!(
                "{} f64 j2: resolved {} wrong {}",
                SERIES[i].id,
                n.resolved(),
                n.wrong
            ));
        }
    }
    bad
}

fn assert_clean(what: &str, bad: Vec<String>) {
    assert!(bad.is_empty(), "{what}: {bad:#?}");
}

#[test]
fn p1_noise_free_weak_series_are_right() {
    assert_clean("P1", baseline_failures(env_mutation()));
}

#[test]
fn p2_series_match_the_closed_form() {
    assert_clean("P2", closed_form_failures(env_mutation()));
}

#[test]
fn p3_generator_is_standard_normal() {
    assert_clean("P3", generator_failures(env_mutation()));
}

#[test]
fn p4_noise_reaches_the_series() {
    assert_clean("P4", noise_reaches_failures(env_mutation()));
}

#[test]
fn p5_rate_rule_on_planted_pairs() {
    assert_clean("P5", rate_failures(env_mutation()));
}

#[test]
fn a3_planted_cells_obey_the_rule() {
    assert_clean("A2 on the planted cells", planted_cell_failures(env_mutation()));
}

#[test]
fn a2_null_series_are_unresolved() {
    assert_clean("A2 on the null cells", null_cell_failures(env_mutation()));
}

/// Every mutation fires the check it is for, and the unmutated checks are clean:
///
/// * `shift-s` and `flip-sign`: P1, P2 and the planted cells (at least 95 resolved and at least 95 wrong in each of W1p,
///   W2p, W3p);
/// * `shrink-bar`: the planted cells have at least 50 wrong in at least one of the three;
/// * `loose-bar` (no largest bar and no noise term): E1, E2, E3 and N0 have 100 resolved of 100 each;
/// * `xi-scaled`: P3; `drop-noise`: P4; `rate-loose`: P5.
#[test]
fn controls_fire() {
    let none = Mutation::None;
    for (what, bad) in [
        ("P1", baseline_failures(none)),
        ("P2", closed_form_failures(none)),
        ("P3", generator_failures(none)),
        ("P4", noise_reaches_failures(none)),
        ("P5", rate_failures(none)),
        ("planted cells", planted_cell_failures(none)),
        ("null cells", null_cell_failures(none)),
    ] {
        assert_clean(&format!("unmutated {what}"), bad);
    }
    for mu in [Mutation::ShiftS, Mutation::FlipSign] {
        assert!(!baseline_failures(mu).is_empty(), "{mu:?} did not fire P1");
        assert!(!closed_form_failures(mu).is_empty(), "{mu:?} did not fire P2");
        for (id, n) in planted_counts(mu) {
            assert!(
                n.resolved() >= 95 && n.wrong >= 95,
                "{mu:?} did not fire the count check on {id}: resolved {} wrong {}",
                n.resolved(),
                n.wrong
            );
        }
    }
    let shrunk = planted_counts(Mutation::ShrinkBar);
    assert!(
        shrunk.iter().any(|(_, n)| n.wrong >= 50),
        "shrink-bar did not fire: {:?}",
        shrunk
            .iter()
            .map(|(i, n)| (*i, n.wrong, n.resolved()))
            .collect::<Vec<_>>()
    );
    for &i in &[6usize, 7, 8, 9] {
        let n = counts(&SERIES[i], Lane::F64, 100.0 * Lane::F64.unit(), Mutation::LooseBar);
        assert_eq!(n.resolved(), 100, "loose-bar on {}: {n:?}", SERIES[i].id);
    }
    assert!(
        !generator_failures(Mutation::XiScaled).is_empty(),
        "xi-scaled did not fire P3"
    );
    assert!(
        !noise_reaches_failures(Mutation::DropNoise).is_empty(),
        "drop-noise did not fire P4"
    );
    assert!(
        !rate_failures(Mutation::RateLoose).is_empty(),
        "rate-loose did not fire P5"
    );
}
