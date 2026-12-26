//! Linear programming: simplex method basics, duality.

use crate::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Standard form LP: minimize c^T x subject to Ax = b, x >= 0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LPProblem {
    pub c: DVector<f64>,
    pub a: DMatrix<f64>,
    pub b: DVector<f64>,
}

impl LPProblem {
    pub fn new(c: DVector<f64>, a: DMatrix<f64>, b: DVector<f64>) -> Self {
        assert_eq!(a.nrows(), b.nrows());
        assert_eq!(a.ncols(), c.nrows());
        Self { c, a, b }
    }
}

/// Result of LP solve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LPResult {
    pub x: DVector<f64>,
    pub objective_value: f64,
    pub converged: bool,
    pub iterations: usize,
    pub dual_variables: DVector<f64>,
    pub duality_gap: f64,
}

/// Two-phase simplex solver on a dense tableau, with Bland's rule.
///
/// `converged` is true only after the answer has been checked against the
/// original data: `x` is feasible, the dual is feasible and the gap is closed.
/// Otherwise `objective_value` says why: NaN for infeasible, invalid or
/// unfinished, negative infinity for unbounded.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimplexMethod {
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for SimplexMethod {
    fn default() -> Self {
        Self {
            max_iter: 10_000,
            tol: 1e-10,
        }
    }
}

enum Stop {
    Optimal,
    Unbounded,
    Limit,
}

/// Pivot until no column below `cols` has a negative reduced cost.
/// Bland's rule (lowest index) cannot cycle.
fn run_simplex(
    t: &mut DMatrix<f64>,
    basis: &mut [usize],
    cols: usize,
    tol: f64,
    iterations: &mut usize,
    max_iter: usize,
) -> Stop {
    let m = basis.len();
    let rhs = t.ncols() - 1;
    loop {
        let Some(col) = (0..cols).find(|&j| t[(m, j)] < -tol) else {
            return Stop::Optimal;
        };
        let mut row: Option<(usize, f64)> = None;
        for i in 0..m {
            if t[(i, col)] > tol {
                let ratio = t[(i, rhs)].max(0.0) / t[(i, col)];
                let better = match row {
                    None => true,
                    Some((r, best)) => ratio < best || (ratio == best && basis[i] < basis[r]),
                };
                if better {
                    row = Some((i, ratio));
                }
            }
        }
        let Some((row, _)) = row else {
            return Stop::Unbounded;
        };
        if *iterations >= max_iter {
            return Stop::Limit;
        }
        *iterations += 1;
        pivot(t, row, col);
        basis[row] = col;
    }
}

fn pivot(t: &mut DMatrix<f64>, row: usize, col: usize) {
    let value = t[(row, col)];
    for j in 0..t.ncols() {
        t[(row, j)] /= value;
    }
    for i in 0..t.nrows() {
        let factor = t[(i, col)];
        if i != row && factor != 0.0 {
            for j in 0..t.ncols() {
                t[(i, j)] -= factor * t[(row, j)];
            }
        }
    }
}

impl SimplexMethod {
    pub fn new(max_iter: usize, tol: f64) -> Self {
        Self { max_iter, tol }
    }

    /// Solve LP in standard form: phase 1 finds a feasible basis with
    /// artificial variables, phase 2 optimizes the objective.
    pub fn solve(&self, problem: &LPProblem) -> LPResult {
        let m = problem.a.nrows();
        let n = problem.a.ncols();
        let fail = |objective_value: f64, iterations: usize| LPResult {
            x: DVector::zeros(n),
            objective_value,
            converged: false,
            iterations,
            dual_variables: DVector::zeros(m),
            duality_gap: f64::NAN,
        };
        let finite = problem
            .a
            .iter()
            .chain(problem.b.iter())
            .chain(problem.c.iter())
            .all(|v| v.is_finite());
        if !finite || problem.b.len() != m || problem.c.len() != n || n == 0 {
            return fail(f64::NAN, 0);
        }

        let rhs = n + m;
        let mut t = DMatrix::zeros(m + 1, rhs + 1);
        let mut sign = vec![1.0; m];
        let mut basis: Vec<usize> = (n..n + m).collect();
        for i in 0..m {
            if problem.b[i] < 0.0 {
                sign[i] = -1.0;
            }
            for j in 0..n {
                t[(i, j)] = sign[i] * problem.a[(i, j)];
            }
            t[(i, n + i)] = 1.0;
            t[(i, rhs)] = sign[i] * problem.b[i];
        }

        // Phase 1: minimize the sum of the artificials.
        for j in (0..n).chain([rhs]) {
            t[(m, j)] = -(0..m).map(|i| t[(i, j)]).sum::<f64>();
        }
        let mut iterations = 0;
        let b_scale = 1.0 + problem.b.amax();
        match run_simplex(
            &mut t,
            &mut basis,
            n,
            self.tol,
            &mut iterations,
            self.max_iter,
        ) {
            Stop::Optimal => {}
            _ => return fail(f64::NAN, iterations),
        }
        if -t[(m, rhs)] > 1e-9 * b_scale {
            return fail(f64::NAN, iterations); // infeasible
        }
        // Drive leftover artificials out; a row with no pivot is redundant.
        for i in 0..m {
            if basis[i] >= n {
                if let Some(j) = (0..n).find(|&j| t[(i, j)].abs() > 1e-9) {
                    pivot(&mut t, i, j);
                    basis[i] = j;
                } else {
                    for j in 0..n {
                        t[(i, j)] = 0.0;
                    }
                }
            }
        }

        // Phase 2: reduced costs of the real objective.
        let cost = |j: usize| if j < n { problem.c[j] } else { 0.0 };
        for j in 0..=rhs {
            let through_basis: f64 = (0..m).map(|i| cost(basis[i]) * t[(i, j)]).sum();
            let own = if j < rhs { cost(j) } else { 0.0 };
            t[(m, j)] = own - through_basis;
        }
        match run_simplex(
            &mut t,
            &mut basis,
            n,
            self.tol,
            &mut iterations,
            self.max_iter,
        ) {
            Stop::Optimal => {}
            Stop::Unbounded => {
                let mut r = fail(f64::NEG_INFINITY, iterations);
                r.duality_gap = f64::INFINITY;
                return r;
            }
            Stop::Limit => return fail(f64::NAN, iterations),
        }

        let mut x = DVector::zeros(n);
        for (i, &var) in basis.iter().enumerate() {
            if var < n {
                x[var] = t[(i, rhs)];
            }
        }
        let dual = DVector::from_fn(m, |i, _| -t[(m, n + i)] * sign[i]);
        let objective_value = problem.c.dot(&x);
        let dual_objective = problem.b.dot(&dual);
        let gap = (objective_value - dual_objective).abs();

        // Certificate on the original data.
        let c_scale = 1.0 + problem.c.amax();
        let feasible = x.iter().all(|&v| v >= -1e-7 * b_scale)
            && (&problem.a * &x - &problem.b)
                .iter()
                .all(|v| v.abs() <= 1e-7 * b_scale);
        let dual_feasible = (problem.a.transpose() * &dual - &problem.c)
            .iter()
            .all(|&v| v <= 1e-7 * c_scale);
        let closed = gap <= 1e-7 * (1.0 + objective_value.abs());

        LPResult {
            x,
            objective_value,
            converged: feasible && dual_feasible && closed,
            iterations,
            dual_variables: dual,
            duality_gap: gap,
        }
    }
}

/// LP dual: given min c^T x s.t. Ax = b, x >= 0,
/// the dual is max b^T y s.t. A^T y <= c.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LPDual {
    pub dual_a: DMatrix<f64>,
    pub dual_b: DVector<f64>,
    pub dual_c: DVector<f64>,
}

impl LPDual {
    /// Form the dual of a standard-form LP.
    pub fn from_primal(problem: &LPProblem) -> Self {
        Self {
            dual_a: problem.a.transpose(),
            dual_b: problem.b.clone(),
            dual_c: problem.c.clone(),
        }
    }

    /// Check weak duality: primal obj >= dual obj for any feasible pair.
    pub fn check_weak_duality(&self, primal_obj: f64, dual_obj: f64) -> bool {
        primal_obj >= dual_obj - 1e-8
    }

    /// Check strong duality: primal obj == dual obj at optimality.
    pub fn check_strong_duality(&self, primal_obj: f64, dual_obj: f64, tol: f64) -> bool {
        (primal_obj - dual_obj).abs() < tol
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_simple_lp() {
        // min -x1 - x2 s.t. x1 + x2 <= 1, x1 >= 0, x2 >= 0
        // Convert: min -x1 - x2 s.t. x1 + x2 + s1 = 1, x1,x2,s1 >= 0
        let c = DVector::from_vec(vec![-1.0, -1.0, 0.0]);
        let a = DMatrix::from_row_slice(1, 3, &[1.0, 1.0, 1.0]);
        let b = DVector::from_vec(vec![1.0]);
        let problem = LPProblem::new(c, a, b);

        let simplex = SimplexMethod::default();
        let result = simplex.solve(&problem);
        assert!(result.converged);
        assert_abs_diff_eq!(result.objective_value, -1.0, epsilon = 0.01);
    }

    #[test]
    fn test_lp_production() {
        // max 3x1 + 5x2 s.t. x1 <= 4, 2x2 <= 12, 3x1+5x2 <= 15, x1,x2 >= 0
        // Convert to min: min -3x1 - 5x2
        // Add slacks: x1+s1=4, 2x2+s2=12, 3x1+5x2+s3=15
        let c = DVector::from_vec(vec![-3.0, -5.0, 0.0, 0.0, 0.0]);
        let a = DMatrix::from_row_slice(
            3,
            5,
            &[
                1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0, 5.0, 0.0, 0.0, 1.0,
            ],
        );
        let b = DVector::from_vec(vec![4.0, 12.0, 15.0]);
        let problem = LPProblem::new(c, a, b);

        let simplex = SimplexMethod::default();
        let result = simplex.solve(&problem);
        assert!(result.converged);
        // Optimal: x1=0, x2=3, obj = 15 (or -15 in minimization)
        assert_abs_diff_eq!(result.objective_value, -15.0, epsilon = 0.01);
    }

    #[test]
    fn test_lp_dual_weak_duality() {
        let dual = LPDual {
            dual_a: DMatrix::identity(2, 2),
            dual_b: DVector::from_vec(vec![1.0, 1.0]),
            dual_c: DVector::from_vec(vec![1.0, 1.0]),
        };
        assert!(dual.check_weak_duality(5.0, 4.0));
        assert!(!dual.check_weak_duality(3.0, 4.0));
    }

    #[test]
    fn test_lp_strong_duality() {
        let dual = LPDual {
            dual_a: DMatrix::identity(2, 2),
            dual_b: DVector::from_vec(vec![1.0, 1.0]),
            dual_c: DVector::from_vec(vec![1.0, 1.0]),
        };
        assert!(dual.check_strong_duality(5.0, 5.0, 1e-8));
        assert!(!dual.check_strong_duality(5.0, 4.9, 1e-8));
    }

    #[test]
    fn test_lp_from_primal() {
        let c = DVector::from_vec(vec![1.0, 2.0]);
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let b = DVector::from_vec(vec![1.0, 1.0]);
        let problem = LPProblem::new(c, a, b);
        let dual = LPDual::from_primal(&problem);
        assert_eq!(dual.dual_a.nrows(), 2);
    }

    #[test]
    fn test_simplex_duality_gap() {
        let c = DVector::from_vec(vec![-1.0, -1.0, 0.0]);
        let a = DMatrix::from_row_slice(1, 3, &[1.0, 1.0, 1.0]);
        let b = DVector::from_vec(vec![1.0]);
        let problem = LPProblem::new(c, a, b);
        let simplex = SimplexMethod::default();
        let result = simplex.solve(&problem);
        assert!(result.converged);
        assert!(result.duality_gap < 1e-9);
    }
}
