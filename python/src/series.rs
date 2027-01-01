//! Limits of sequences, and the nearest singularity of a power series
use crate::{array, parts, refused, scalars, split, vector};
use multisolver::extrap::{self, Remainder};
use multisolver::locate::{locate, Kind, Location, Opts, Real};
use multisolver::multidouble::{od::OD, qd::QD};
use multisolver::{Native, Precision, DD};
use numpy::{PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Arr<'py> = Bound<'py, PyArray2<f64>>;

/// two sequences of one shape
fn two(t: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<[Vec<Vec<f64>>; 2]> {
    let (t, f) = (parts(t, "t")?, parts(f, "f")?);
    if t.is_empty()
        || t.len() != f.len()
        || t.iter().zip(&f).any(|(a, b)| a.len() != b.len())
        || t.iter().any(Vec::is_empty)
    {
        return Err(PyValueError::new_err(
            "t and f must have one shape, (parts, n) with n of at least 1",
        ));
    }
    Ok([t, f])
}

/// Richardson's extrapolation to t = 0 of the values f at t, both of shape (parts, n): an estimate per point
#[pyfunction]
fn neville<'py>(py: Python<'py>, t: &Bound<'py, PyAny>, f: &Bound<'py, PyAny>) -> PyResult<Arr<'py>> {
    let [t, f] = two(t, f)?;
    in_precision!(t.len(), P => Ok(vector(py, &split::<P>(&extrap::neville::<P>(&scalars::<P>(&t), &scalars::<P>(&f))))))
}

/// The same by diagonal rational functions, which follow a pole near t = 0
#[pyfunction]
fn rational<'py>(py: Python<'py>, t: &Bound<'py, PyAny>, f: &Bound<'py, PyAny>) -> PyResult<Arr<'py>> {
    let [t, f] = two(t, f)?;
    in_precision!(t.len(), P => Ok(vector(py, &split::<P>(&extrap::rational::<P>(&scalars::<P>(&t), &scalars::<P>(&f))))))
}

/// Wynn's epsilon algorithm on a sequence s of shape (parts, n)
#[pyfunction]
fn wynn<'py>(py: Python<'py>, s: &Bound<'py, PyAny>) -> PyResult<Arr<'py>> {
    let s = parts(s, "s")?;
    in_precision!(s.len(), P => Ok(vector(py, &split::<P>(&extrap::wynn::<P>(&scalars::<P>(&s))))))
}

/// Levin's transform of the partial sums s from index `start`: kind "t" for alternating series, "u" (with `beta`) for
/// slow ones such as sum 1 / k^2, "v" for either
#[pyfunction]
#[pyo3(signature = (s, start=0, *, kind="u", beta=1.0))]
fn levin<'py>(py: Python<'py>, s: &Bound<'py, PyAny>, start: usize, kind: &str, beta: f64) -> PyResult<Arr<'py>> {
    let kind = match kind {
        "t" => Remainder::T,
        "u" => Remainder::U(beta),
        "v" => Remainder::V,
        k => return Err(refused(format!("kind must be t, u or v, not {k}"))),
    };
    let s = parts(s, "s")?;
    in_precision!(s.len(), P => Ok(vector(py, &split::<P>(&extrap::levin::<P>(&scalars::<P>(&s), start, kind)))))
}

/// The estimate whose change from the one before is smallest: (index, its parts, the change), or None
#[pyfunction]
fn settle(est: &Bound<'_, PyAny>) -> PyResult<Option<(usize, Vec<f64>, f64)>> {
    let e = parts(est, "est")?;
    in_precision!(e.len(), P => Ok(extrap::settle::<P>(&scalars::<P>(&e))
        .map(|s| (s.index, split::<P>(&[s.value]).concat(), s.change))))
}

/// The exponent p of the leading correction in f = L + a h^p, from three points at a time: h floats, f of shape
/// (parts, n)
#[pyfunction]
fn leading_exponent(h: Vec<f64>, f: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let f = parts(f, "f")?;
    if f.iter().any(|q| q.len() != h.len()) {
        return Err(PyValueError::new_err("h and f must have one length"));
    }
    in_precision!(f.len(), P => Ok(extrap::leading_exponent::<P>(&h, &scalars::<P>(&f))))
}

/// The least-squares polynomial of a degree through the points: (coefficients of shape (parts, degree + 1), the rms of
/// the misfit). The first coefficient is the limit at t = 0.
#[pyfunction]
fn poly_limit<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    f: &Bound<'py, PyAny>,
    degree: usize,
) -> PyResult<(Arr<'py>, f64)> {
    let [t, f] = two(t, f)?;
    if degree >= t[0].len() {
        return Err(PyValueError::new_err(format!(
            "{} points cannot fix degree {degree}",
            t[0].len()
        )));
    }
    in_precision!(t.len(), P => {
        let fit = extrap::poly_limit::<P>(&scalars::<P>(&t), &scalars::<P>(&f), degree);
        Ok((vector(py, &split::<P>(&fit.coef)), fit.rms))
    })
}

/// The nearest singularity of a power series
#[pyclass(frozen, get_all, module = "multisolver")]
struct Singularity {
    /// "real", "pair" (one of a complex conjugate pair) or "unresolved"
    kind: &'static str,
    /// the parts of its real and imaginary part, the latter at least 0
    re: Vec<f64>,
    im: Vec<f64>,
    /// the parts of its exponent alpha, in (1 - x / s)^alpha
    alpha: Vec<f64>,
    /// the error bar of the place, a distance in the complex plane, and that of alpha
    bar: f64,
    alpha_bar: f64,
}

fn found<T: Copy>(l: Location<T>, split: impl Fn(T) -> Vec<f64>) -> Singularity {
    Singularity {
        kind: match l.kind {
            Kind::Real => "real",
            Kind::Pair => "pair",
            Kind::Unresolved => "unresolved",
        },
        re: split(l.nearest.re),
        im: split(l.nearest.im),
        alpha: split(l.nearest.alpha),
        bar: l.nearest.bar,
        alpha_bar: l.nearest.alpha_bar,
    }
}

/// The singularity nearest to the expansion point of a series, from its coefficients c_0, c_1, ...: floats of shape
/// (n,), or (parts, n). None where the coefficients are too few or vanish.
#[pyfunction]
#[pyo3(signature = (c, *, max_rel_bar=0.1))]
fn singularity(c: &Bound<'_, PyAny>, max_rel_bar: f64) -> PyResult<Option<Singularity>> {
    let opts = Opts {
        max_rel_bar,
        ..Opts::default()
    };
    let a = array(c, "c")?;
    if a.ndim() == 1 {
        return Ok(locate(a.try_readonly()?.as_slice()?, &opts).map(|l| found(l, |x: f64| vec![x])));
    }
    fn run<P: Precision<Native, Scalar = T>, T: Real>(z: &[Vec<f64>], opts: &Opts) -> Option<Singularity> {
        let l = locate(&scalars::<P>(z), opts)?;
        Some(found(l, |x| (0..P::PARTS).map(|q| P::part(x, q)).collect()))
    }
    let z = parts(c, "c")?;
    match z.len() {
        2 => Ok(run::<multisolver::Double, DD>(&z, &opts)),
        4 => Ok(run::<multisolver::Quad, QD>(&z, &opts)),
        8 => Ok(run::<multisolver::Octo, OD>(&z, &opts)),
        p => Err(refused(format!(
            "the first axis holds the 2, 4 or 8 parts of each number, not {p}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Singularity>()?;
    m.add_function(wrap_pyfunction!(neville, m)?)?;
    m.add_function(wrap_pyfunction!(rational, m)?)?;
    m.add_function(wrap_pyfunction!(wynn, m)?)?;
    m.add_function(wrap_pyfunction!(levin, m)?)?;
    m.add_function(wrap_pyfunction!(settle, m)?)?;
    m.add_function(wrap_pyfunction!(leading_exponent, m)?)?;
    m.add_function(wrap_pyfunction!(poly_limit, m)?)?;
    m.add_function(wrap_pyfunction!(singularity, m)?)
}
