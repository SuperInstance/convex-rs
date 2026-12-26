//! Each solver against a slow, obvious method on small random problems.
use convex_rs::convex_functions::QuadraticFunction;
use convex_rs::convex_sets::ConvexSet;
use convex_rs::interior_point::{InteriorPoint, LogBarrier};
use convex_rs::linear_programming::{LPProblem, SimplexMethod};
use convex_rs::quadratic_programming::{ActiveSetQP, QPProblem};
use convex_rs::resource_allocation::{Agent, ResourceAllocation};
use convex_rs::{DMatrix, DVector};

/// Fixed-seed integers in [lo, hi].
struct Rng(u64);
impl Rng {
    fn int(&mut self, lo: i64, hi: i64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (lo + (self.0 % (hi - lo + 1) as u64) as i64) as f64
    }
    fn matrix(&mut self, r: usize, c: usize, lo: i64, hi: i64) -> DMatrix<f64> {
        DMatrix::from_fn(r, c, |_, _| self.int(lo, hi))
    }
    fn vector(&mut self, n: usize, lo: i64, hi: i64) -> DVector<f64> {
        DVector::from_fn(n, |_, _| self.int(lo, hi))
    }
}

/// Best basic feasible solution of Ax = b, x >= 0, by trying every support.
fn lp_brute(p: &LPProblem) -> Option<f64> {
    let (m, n) = p.a.shape();
    let mut best: Option<f64> = None;
    for mask in 0u32..1 << n {
        let cols: Vec<usize> = (0..n).filter(|j| mask >> j & 1 == 1).collect();
        if cols.len() > m {
            continue;
        }
        let mut x = DVector::zeros(n);
        if !cols.is_empty() {
            let sub = p.a.select_columns(&cols);
            let svd = sub.svd(true, true);
            let z = svd.solve(&p.b, 1e-9).unwrap();
            for (k, &j) in cols.iter().enumerate() {
                x[j] = z[k];
            }
        }
        if x.iter().all(|&v| v >= -1e-9) && (&p.a * &x - &p.b).amax() < 1e-8 {
            let value = p.c.dot(&x);
            best = Some(best.map_or(value, |b: f64| b.min(value)));
        }
    }
    best
}

#[test]
fn simplex_matches_vertex_enumeration() {
    let mut r = Rng(11);
    let (mut solved, mut infeasible) = (0, 0);
    for _ in 0..600 {
        let (m, n) = (r.int(1, 3) as usize, r.int(1, 5) as usize);
        // Costs are not negative, so no problem here is unbounded.
        let p = LPProblem::new(r.vector(n, 0, 4), r.matrix(m, n, -3, 3), r.vector(m, -3, 3));
        let got = SimplexMethod::default().solve(&p);
        match lp_brute(&p) {
            Some(best) => {
                solved += 1;
                assert!(got.converged, "{p:?} {got:?}");
                assert!((got.objective_value - best).abs() < 1e-7, "{p:?} {got:?}");
            }
            None => {
                infeasible += 1;
                assert!(!got.converged, "{p:?} {got:?}");
            }
        }
    }
    assert!(solved > 100 && infeasible > 100);
}

/// min 1/2 x'Qx + c'x, Ax <= b, Ex = d, by trying every active set.
fn qp_brute(p: &QPProblem) -> Option<DVector<f64>> {
    let (n, m) = (p.c.len(), p.a.nrows());
    let e = p.e.clone().unwrap_or_else(|| DMatrix::zeros(0, n));
    let d = p.d.clone().unwrap_or_else(|| DVector::zeros(0));
    let mut best: Option<(f64, DVector<f64>)> = None;
    for mask in 0u32..1 << m {
        let rows: Vec<usize> = (0..m).filter(|i| mask >> i & 1 == 1).collect();
        let w = e.nrows() + rows.len();
        let mut k = DMatrix::zeros(n + w, n + w);
        let mut rhs = DVector::zeros(n + w);
        k.view_mut((0, 0), (n, n)).copy_from(&p.q);
        for i in 0..n {
            rhs[i] = -p.c[i];
        }
        for r in 0..w {
            let active = r >= e.nrows();
            let i = if active { rows[r - e.nrows()] } else { r };
            for j in 0..n {
                let v = if active { p.a[(i, j)] } else { e[(i, j)] };
                k[(n + r, j)] = v;
                k[(j, n + r)] = v;
            }
            rhs[n + r] = if active { p.b[i] } else { d[i] };
        }
        let sol = k.clone().svd(true, true).solve(&rhs, 1e-9).unwrap();
        if (&k * &sol - &rhs).amax() > 1e-8 {
            continue;
        }
        let x = sol.rows(0, n).into_owned();
        let feasible = (&p.a * &x - &p.b).iter().all(|&v| v <= 1e-8);
        let value = 0.5 * x.dot(&(&p.q * &x)) + p.c.dot(&x);
        if feasible && best.as_ref().is_none_or(|b| value < b.0) {
            best = Some((value, x));
        }
    }
    best.map(|b| b.1)
}

fn random_qp(r: &mut Rng, n: usize, m: usize, k: usize) -> QPProblem {
    let g = r.matrix(n, n, -2, 2);
    let q = g.transpose() * &g + DMatrix::identity(n, n);
    let p = QPProblem::new(
        q,
        r.vector(n, -5, 5),
        r.matrix(m, n, -2, 2),
        r.vector(m, -2, 4),
    );
    if k == 0 {
        p
    } else {
        p.with_equality(r.matrix(k, n, -2, 2), r.vector(k, -2, 2))
    }
}

#[test]
fn qp_matches_active_set_enumeration() {
    let mut r = Rng(12);
    let (mut solved, mut infeasible) = (0, 0);
    for _ in 0..800 {
        let n = r.int(1, 3) as usize;
        let (m, k) = (r.int(0, 5) as usize, r.int(0, 2) as usize);
        let p = random_qp(&mut r, n, m, k);
        let got = ActiveSetQP::default().solve(&p);
        match qp_brute(&p) {
            Some(x) => {
                solved += 1;
                assert!(got.converged, "{p:?} {got:?}");
                assert!((got.x - x).amax() < 1e-6, "{p:?}");
            }
            None => {
                infeasible += 1;
                assert!(!got.converged, "{p:?} {got:?}");
            }
        }
    }
    assert!(solved > 200 && infeasible > 50);
}

#[test]
fn projections_match_active_set_enumeration() {
    let mut r = Rng(13);
    for _ in 0..200 {
        let (a, b) = (r.matrix(3, 2, -2, 2), r.vector(3, 0, 3));
        let x = r.vector(2, -6, 6);
        let set = ConvexSet::Polyhedron {
            a: a.clone(),
            b: b.clone(),
            c: None,
            d: None,
        };
        let qp = QPProblem::new(DMatrix::identity(2, 2), -&x, a, b);
        assert!((set.project(&x) - qp_brute(&qp).unwrap()).amax() < 1e-7);
    }
}

#[test]
fn interior_point_matches_enumeration() {
    let mut r = Rng(14);
    for _ in 0..60 {
        let n = r.int(1, 2) as usize;
        let mut p = random_qp(&mut r, n, 3, 0);
        p.b = r.vector(3, 1, 4); // x = 0 is strictly inside
        let constraints = (0..3)
            .map(|i| {
                let (row, bound) = (p.a.row(i).transpose(), p.b[i]);
                Box::new(move |x: &DVector<f64>| row.dot(x) - bound)
                    as Box<dyn Fn(&DVector<f64>) -> f64 + Send + Sync>
            })
            .collect();
        let f = QuadraticFunction::new(p.q.clone(), p.c.clone());
        let barrier = LogBarrier::new(constraints, 1.0);
        let got = InteriorPoint::default().optimize(&f, &barrier, &DVector::zeros(n));
        let best = qp_brute(&p).unwrap();
        assert!(got.converged, "{p:?} {:?}", got.x);
        assert!((&got.x - &best).amax() < 1e-4, "{p:?} {} {best}", got.x);
    }
}

#[test]
fn allocation_matches_active_set_enumeration() {
    let mut r = Rng(15);
    for _ in 0..100 {
        let agents: Vec<Agent> = (0..2)
            .map(|i| Agent::new(i, r.vector(2, -2, 6), r.int(1, 3), r.int(0, 4)))
            .collect();
        let supply = r.vector(2, 0, 4);
        let got = ResourceAllocation::new(agents.clone(), supply.clone()).allocate();
        // Variables x00 x01 x10 x11: sign, budget and supply limits.
        let mut a = DMatrix::zeros(8, 4);
        let mut b = DVector::zeros(8);
        let mut q = DMatrix::zeros(4, 4);
        let mut c = DVector::zeros(4);
        for i in 0..2 {
            for j in 0..2 {
                let v = 2 * i + j;
                a[(v, v)] = -1.0;
                a[(4 + i, v)] = 1.0;
                a[(6 + j, v)] = 1.0;
                q[(v, v)] = agents[i].risk_aversion;
                c[v] = -agents[i].utility_weights[j];
            }
            b[4 + i] = agents[i].budget;
            b[6 + i] = supply[i];
        }
        let best = qp_brute(&QPProblem::new(q, c, a, b)).unwrap();
        assert!(got.converged && got.feasible, "{got:?}");
        for v in 0..4 {
            assert!((got.allocations[v / 2][v % 2] - best[v]).abs() < 1e-6);
        }
    }
}
