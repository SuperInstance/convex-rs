//! Quadratic programming: KKT conditions, active set method.

use crate::linear_programming::{LPProblem, SimplexMethod};
use crate::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Quadratic program: minimize 0.5 x^T Q x + c^T x subject to Ax <= b, Ex = d.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QPProblem {
    pub q: DMatrix<f64>,
    pub c: DVector<f64>,
    pub a: DMatrix<f64>, // Inequality constraints: Ax <= b
    pub b: DVector<f64>,
    pub e: Option<DMatrix<f64>>, // Equality constraints: Ex = d
    pub d: Option<DVector<f64>>,
}

impl QPProblem {
    pub fn new(q: DMatrix<f64>, c: DVector<f64>, a: DMatrix<f64>, b: DVector<f64>) -> Self {
        Self {
            q,
            c,
            a,
            b,
            e: None,
            d: None,
        }
    }

    pub fn with_equality(mut self, e: DMatrix<f64>, d: DVector<f64>) -> Self {
        self.e = Some(e);
        self.d = Some(d);
        self
    }
}

/// Result of QP solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QPResult {
    pub x: DVector<f64>,
    pub objective_value: f64,
    pub converged: bool,
    pub iterations: usize,
    pub lambda: DVector<f64>,     // Dual variables for inequalities
    pub nu: Option<DVector<f64>>, // Dual variables for equalities
}

/// KKT conditions for a QP.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KKTConditions {
    pub stationarity: DVector<f64>,
    pub primal_feasibility_ineq: DVector<f64>,
    pub primal_feasibility_eq: Option<DVector<f64>>,
    pub dual_feasibility: DVector<f64>,
    pub complementarity: f64,
    pub satisfied: bool,
}

impl KKTConditions {
    /// Check KKT conditions at a given point.
    pub fn check(
        problem: &QPProblem,
        x: &DVector<f64>,
        lambda: &DVector<f64>,
        nu: Option<&DVector<f64>>,
        tol: f64,
    ) -> Self {
        let _n = x.nrows();
        let _m = lambda.nrows();

        // Stationarity: Qx + c + A^T λ + E^T ν = 0
        let mut stationarity = &problem.q * x + &problem.c + &problem.a.transpose() * lambda;
        if let (Some(ref e), Some(nu_vec)) = (&problem.e, nu) {
            stationarity += &(e.transpose()) * nu_vec;
        }

        // Primal feasibility (inequality): Ax - b <= 0
        let primal_ineq = &problem.a * x - &problem.b;

        // Primal feasibility (equality): Ex - d = 0
        let primal_eq = match (&problem.e, &problem.d) {
            (Some(e), Some(d)) => Some(e * x - d),
            _ => None,
        };

        // Dual feasibility: λ >= 0
        let dual_feas = lambda.clone();

        // Complementarity: λ_i * (Ax - b)_i = 0
        let comp_slack: f64 = lambda
            .iter()
            .zip(primal_ineq.iter())
            .map(|(&lam, &slack)| lam * slack)
            .sum();

        let satisfied = stationarity.norm() < tol
            && primal_ineq.iter().all(|v| *v <= tol)
            && lambda.iter().all(|v| *v >= -tol)
            && comp_slack.abs() < tol
            && primal_eq.as_ref().is_none_or(|eq| eq.norm() < tol);

        KKTConditions {
            stationarity,
            primal_feasibility_ineq: primal_ineq,
            primal_feasibility_eq: primal_eq,
            dual_feasibility: dual_feas,
            complementarity: comp_slack,
            satisfied,
        }
    }
}

/// Primal active set method for QP with a symmetric positive definite `Q`.
///
/// `converged` is true only when the KKT conditions hold at the answer. It is
/// false for an infeasible problem, a `Q` that is not positive definite (not
/// supported) or non-finite input; then `objective_value` is NaN.
#[derive(Debug, Clone)]
pub struct ActiveSetQP {
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for ActiveSetQP {
    fn default() -> Self {
        Self {
            max_iter: 1000,
            tol: 1e-8,
        }
    }
}

/// Is `row` independent of the orthonormal rows in `basis`? If so, add it.
fn extend_basis(basis: &mut Vec<DVector<f64>>, row: DVector<f64>) -> bool {
    let size = row.norm();
    let mut rest = row;
    for _ in 0..2 {
        for q in basis.iter() {
            let along = q.dot(&rest);
            rest -= q * along;
        }
    }
    let left = rest.norm();
    if left > 1e-9 * size && left > 0.0 {
        basis.push(rest / left);
        true
    } else {
        false
    }
}

/// A point with Ax <= b and Ex = d, from phase 1 of the simplex method.
fn feasible_point(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    e: &DMatrix<f64>,
    d: &DVector<f64>,
) -> Option<DVector<f64>> {
    let (n, m, k) = (a.ncols(), a.nrows(), e.nrows());
    if m + k == 0 {
        return Some(DVector::zeros(n));
    }
    // x = u - v with u, v >= 0, and one slack per inequality.
    let mut full = DMatrix::zeros(m + k, 2 * n + m);
    let mut rhs = DVector::zeros(m + k);
    for i in 0..m + k {
        for j in 0..n {
            let v = if i < m { a[(i, j)] } else { e[(i - m, j)] };
            full[(i, j)] = v;
            full[(i, n + j)] = -v;
        }
        if i < m {
            full[(i, 2 * n + i)] = 1.0;
            rhs[i] = b[i];
        } else {
            rhs[i] = d[i - m];
        }
    }
    let zero = DVector::zeros(2 * n + m);
    let r = SimplexMethod::default().solve(&LPProblem::new(zero, full, rhs));
    r.converged
        .then(|| DVector::from_fn(n, |j, _| r.x[j] - r.x[n + j]))
}

impl ActiveSetQP {
    pub fn new(max_iter: usize, tol: f64) -> Self {
        Self { max_iter, tol }
    }

    /// Solve QP using active set method.
    pub fn solve(&self, problem: &QPProblem) -> QPResult {
        let n = problem.c.len();
        let m = problem.a.nrows();
        let has_eq = problem.e.is_some();
        let (e, d) = match (&problem.e, &problem.d) {
            (Some(e), Some(d)) => (e.clone(), d.clone()),
            _ => (DMatrix::zeros(0, n), DVector::zeros(0)),
        };
        let k = e.nrows();
        let fail = |iterations| QPResult {
            x: DVector::zeros(n),
            objective_value: f64::NAN,
            converged: false,
            iterations,
            lambda: DVector::zeros(m),
            nu: has_eq.then(|| DVector::zeros(k)),
        };

        let finite = [&problem.q, &problem.a, &e]
            .iter()
            .all(|mat| mat.iter().all(|v| v.is_finite()))
            && [&problem.c, &problem.b, &d]
                .iter()
                .all(|v| v.iter().all(|x| x.is_finite()));
        let shapes = n > 0
            && problem.q.shape() == (n, n)
            && problem.a.ncols() == n
            && problem.b.len() == m
            && e.ncols() == n
            && d.len() == k;
        if !finite || !shapes {
            return fail(0);
        }
        let q = (&problem.q + problem.q.transpose()) * 0.5;
        if (&problem.q - &q).amax() > 1e-9 * (1.0 + q.amax()) || q.clone().cholesky().is_none() {
            return fail(0);
        }
        let Some(mut x) = feasible_point(&problem.a, &problem.b, &e, &d) else {
            return fail(0);
        };

        let a_row = |i: usize| problem.a.row(i).transpose();
        let mut eq_basis = Vec::new();
        let eq_rows: Vec<usize> = (0..k)
            .filter(|&i| extend_basis(&mut eq_basis, e.row(i).transpose()))
            .collect();
        let mut active: Vec<usize> = Vec::new();
        let mut lambda = DVector::zeros(m);
        let mut nu = DVector::zeros(k);
        let mut iterations = 0;
        let mut done = false;

        while iterations < self.max_iter {
            iterations += 1;
            let grad = &q * &x + &problem.c;
            let w = eq_rows.len() + active.len();
            let mut kkt = DMatrix::zeros(n + w, n + w);
            let mut rhs = DVector::zeros(n + w);
            kkt.view_mut((0, 0), (n, n)).copy_from(&q);
            for i in 0..n {
                rhs[i] = -grad[i];
            }
            let rows = eq_rows
                .iter()
                .map(|&i| e.row(i).transpose())
                .chain(active.iter().map(|&i| a_row(i)));
            for (r, row) in rows.enumerate() {
                for j in 0..n {
                    kkt[(n + r, j)] = row[j];
                    kkt[(j, n + r)] = row[j];
                }
            }
            let Some(sol) = kkt.lu().solve(&rhs) else {
                break;
            };
            let p = sol.rows(0, n).into_owned();

            if p.norm() <= self.tol * (1.0 + x.norm()) {
                lambda.fill(0.0);
                for (r, &i) in eq_rows.iter().enumerate() {
                    nu[i] = sol[n + r];
                }
                for (r, &i) in active.iter().enumerate() {
                    lambda[i] = sol[n + eq_rows.len() + r];
                }
                // Drop the lowest-numbered negative multiplier (Bland).
                let drop = active
                    .iter()
                    .copied()
                    .filter(|&i| lambda[i] < -self.tol)
                    .min();
                match drop {
                    Some(i) => active.retain(|&j| j != i),
                    None => {
                        x += &p;
                        done = true;
                        break;
                    }
                }
            } else {
                let mut step = 1.0_f64;
                let mut blocking = None;
                for i in (0..m).filter(|i| !active.contains(i)) {
                    let row = a_row(i);
                    let ap = row.dot(&p);
                    if ap > 1e-12 * row.norm() * p.norm() {
                        let ratio = (problem.b[i] - row.dot(&x)).max(0.0) / ap;
                        if ratio < step {
                            step = ratio;
                            blocking = Some(i);
                        }
                    }
                }
                x += &p * step;
                if let Some(i) = blocking {
                    active.push(i);
                }
            }
        }

        // Do not trust the loop: check the conditions on the answer.
        let scale = [q.amax(), problem.c.amax(), x.amax()]
            .into_iter()
            .fold(1.0_f64, f64::max);
        let checked = QPProblem {
            q: q.clone(),
            ..problem.clone()
        };
        let converged = done
            && KKTConditions::check(
                &checked,
                &x,
                &lambda,
                has_eq.then_some(&nu),
                1e-7 * scale * scale,
            )
            .satisfied;
        let objective_value = 0.5 * x.dot(&(&q * &x)) + problem.c.dot(&x);

        QPResult {
            x,
            objective_value,
            converged,
            iterations,
            lambda,
            nu: has_eq.then_some(nu),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_unconstrained_qp() {
        let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let c = DVector::from_vec(vec![-4.0, -6.0]);
        let a = DMatrix::zeros(0, 2);
        let b = DVector::zeros(0);
        let problem = QPProblem::new(q, c, a, b);
        let solver = ActiveSetQP::default();
        let result = solver.solve(&problem);
        assert!(result.converged);
        assert_abs_diff_eq!(result.x[0], 2.0, epsilon = 0.01);
        assert_abs_diff_eq!(result.x[1], 3.0, epsilon = 0.01);
    }

    #[test]
    fn test_constrained_qp() {
        let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let c = DVector::from_vec(vec![-4.0, -6.0]);
        // x1 + x2 <= 2
        let a = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
        let b = DVector::from_vec(vec![2.0]);
        let problem = QPProblem::new(q, c, a, b);
        let solver = ActiveSetQP::new(500, 1e-8);
        let result = solver.solve(&problem);
        // The optimal solution is x = (0.5, 1.5) with λ = 3
        // obj = 0.5*0.5 + 0.5*4.5 - 2 - 9 = -8.25
        assert!(
            result.objective_value < -7.0,
            "obj = {}",
            result.objective_value
        );
        assert_abs_diff_eq!(result.x[0] + result.x[1], 2.0, epsilon = 0.2);
    }

    #[test]
    fn test_kkt_conditions_unconstrained() {
        let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let c = DVector::from_vec(vec![-4.0, -6.0]);
        let a = DMatrix::zeros(0, 2);
        let b = DVector::zeros(0);
        let problem = QPProblem::new(q, c, a, b);
        let x = DVector::from_vec(vec![2.0, 3.0]);
        let lambda = DVector::zeros(0);
        let kkt = KKTConditions::check(&problem, &x, &lambda, None, 1e-8);
        assert!(kkt.satisfied);
    }

    #[test]
    fn test_kkt_conditions_constrained() {
        let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let c = DVector::from_vec(vec![-4.0, -6.0]);
        let a = DMatrix::from_row_slice(1, 2, &[1.0, 1.0]);
        let b = DVector::from_vec(vec![2.0]);
        let problem = QPProblem::new(q, c, a, b);

        // Unconstrained opt: (2,3), but x1+x2=5 > 2, so constraint active
        // With active constraint: x = (0.5, 1.5), λ = 2
        let x = DVector::from_vec(vec![0.5, 1.5]);
        let lambda = DVector::from_vec(vec![2.0]);
        let _kkt = KKTConditions::check(&problem, &x, &lambda, None, 1e-6);
        // Qx + c + A^T λ = [1, 3] + [-4, -6] + [2, 2] = [-1, -1]... not zero
        // Let me compute properly: Qx = [1, 3], c = [-4, -6], Qx+c = [-3, -3]
        // A^T λ = [2, 2], Qx+c+A^Tλ = [-1, -1] ≠ 0, so not satisfied
        // Correct: x = (0, 2), λ = 2: Qx+c+A^Tλ = [0,4]+[-4,-6]+[2,2] = [-2,0] ≠ 0
        // Actually, x = (1, 1), λ = 2: Qx+c+A^Tλ = [2,2]+[-4,-6]+[2,2] = [0,-2] ≠ 0
        // Correct solution: min 0.5*2x1^2+0.5*2x2^2-4x1-6x2 s.t. x1+x2=2
        // Lagrangian: L = x1^2+x2^2-4x1-6x2+λ(x1+x2-2)
        // dL/dx1 = 2x1-4+λ = 0, dL/dx2 = 2x2-6+λ = 0
        // x1 = (4-λ)/2, x2 = (6-λ)/2
        // x1+x2 = (10-2λ)/2 = 5-λ = 2, so λ = 3
        // x1 = 0.5, x2 = 1.5
        let x = DVector::from_vec(vec![0.5, 1.5]);
        let lambda = DVector::from_vec(vec![3.0]);
        let kkt = KKTConditions::check(&problem, &x, &lambda, None, 1e-6);
        assert!(kkt.satisfied);
    }

    #[test]
    fn test_qp_box_constraints() {
        // min (x-1)^2 + (y-1)^2 s.t. 0 <= x <= 0.5, 0 <= y <= 0.5
        let q = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let c = DVector::from_vec(vec![-2.0, -2.0]);
        let a = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0]);
        let b = DVector::from_vec(vec![0.5, 0.5, 0.0, 0.0]);
        let problem = QPProblem::new(q, c, a, b);
        let solver = ActiveSetQP::new(500, 1e-8);
        let result = solver.solve(&problem);
        // Optimal: x = (0.5, 0.5)
        assert!(
            result.x[0] >= 0.4 && result.x[0] <= 0.6,
            "x[0] = {}",
            result.x[0]
        );
        assert!(
            result.x[1] >= 0.4 && result.x[1] <= 0.6,
            "x[1] = {}",
            result.x[1]
        );
    }
}
