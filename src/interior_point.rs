//! Interior point methods: barrier functions, central path.

use crate::convex_functions::Objective;
use crate::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Type alias for inequality constraint closures.
pub type ConstraintFn = Box<dyn Fn(&DVector<f64>) -> f64 + Send + Sync>;

/// Logarithmic barrier for inequalities g_i(x) <= 0.
/// φ(x) = -Σ log(-g_i(x))
pub struct LogBarrier {
    /// Inequality constraint functions g_i(x) <= 0.
    pub constraints: Vec<ConstraintFn>,
    /// Barrier parameter t (increased along the path).
    pub t: f64,
}

impl LogBarrier {
    pub fn new(constraints: Vec<ConstraintFn>, t: f64) -> Self {
        Self { constraints, t }
    }

    /// Evaluate barrier: φ(x) = -Σ log(-g_i(x))
    pub fn eval(&self, x: &DVector<f64>) -> f64 {
        let mut sum = 0.0;
        for g in &self.constraints {
            let gi = g(x);
            if gi.is_nan() || gi >= 0.0 {
                return f64::INFINITY;
            }
            sum -= (-gi).ln();
        }
        sum
    }

    /// Gradient of barrier.
    pub fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
        let n = x.nrows();
        let mut grad = DVector::zeros(n);
        for g in &self.constraints {
            let gi = g(x);
            if gi >= 0.0 {
                return DVector::zeros(n);
            }
            // Numerical gradient of g_i
            let h = 6e-6 * x.amax().max(1.0);
            for j in 0..n {
                let mut xp = x.clone();
                xp[j] += h;
                let mut xm = x.clone();
                xm[j] -= h;
                let gi_grad = (g(&xp) - g(&xm)) / (2.0 * h);
                grad[j] += gi_grad / (-gi);
            }
        }
        grad
    }

    /// Check if x is strictly feasible (all g_i(x) < 0).
    pub fn is_strictly_feasible(&self, x: &DVector<f64>) -> bool {
        self.constraints.iter().all(|g| g(x) < 0.0)
    }
}

/// Result from interior point optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IPMResult {
    pub x: DVector<f64>,
    pub value: f64,
    pub iterations: usize,
    pub converged: bool,
    pub central_path: Vec<DVector<f64>>,
    pub barrier_param: f64,
}

/// Interior point method using barrier approach.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InteriorPoint {
    pub max_outer: usize,
    pub max_inner: usize,
    pub mu: f64, // Barrier parameter growth factor
    pub tol: f64,
    pub initial_t: f64,
}

impl Default for InteriorPoint {
    fn default() -> Self {
        Self {
            max_outer: 50,
            max_inner: 100,
            mu: 10.0,
            tol: 1e-8,
            initial_t: 1.0,
        }
    }
}

impl InteriorPoint {
    pub fn new(max_outer: usize, mu: f64, tol: f64) -> Self {
        Self {
            max_outer,
            mu,
            tol,
            ..Default::default()
        }
    }

    /// Minimize a convex `f` subject to `g_i(x) <= 0`, from a strictly
    /// feasible `x0`, by damped Newton steps along the central path.
    ///
    /// `converged` is true only when the last centering finished and the gap
    /// bound `m / t` is below `tol`. The bound assumes convex `f` and `g_i`.
    pub fn optimize(
        &self,
        f: &dyn Objective,
        barrier: &LogBarrier,
        x0: &DVector<f64>,
    ) -> IPMResult {
        let mut x = x0.clone();
        let mut t = self.initial_t;
        let mut central_path = Vec::new();
        let mut iterations = 0;
        let mut converged = false;
        let start_ok = x.iter().all(|v| v.is_finite())
            && barrier.is_strictly_feasible(&x)
            && f.eval(&x).is_finite()
            && t.is_finite()
            && t > 0.0
            && self.mu > 1.0;

        for _ in 0..if start_ok { self.max_outer } else { 0 } {
            iterations += 1;
            let centered = self.center(f, barrier, &mut x, t);
            central_path.push(x.clone());
            if !centered {
                break;
            }
            if barrier.constraints.len() as f64 / t < self.tol {
                converged = true;
                break;
            }
            t *= self.mu;
        }

        let value = f.eval(&x);
        IPMResult {
            x,
            value,
            iterations,
            converged,
            central_path,
            barrier_param: t,
        }
    }

    /// Newton's method on `t f(x) - sum ln(-g_i(x))`. True if it finished.
    fn center(
        &self,
        f: &dyn Objective,
        barrier: &LogBarrier,
        x: &mut DVector<f64>,
        t: f64,
    ) -> bool {
        let n = x.len();
        let phi = |z: &DVector<f64>| {
            let b: f64 = barrier
                .constraints
                .iter()
                .map(|g| {
                    let v = g(z);
                    if v < 0.0 {
                        -(-v).ln()
                    } else {
                        f64::INFINITY
                    }
                })
                .sum();
            t * f.eval(z) + b
        };
        let moved = |z: &DVector<f64>, j: usize, h: f64| {
            let mut y = z.clone();
            y[j] += h;
            y
        };

        for _ in 0..self.max_inner {
            let mut grad = f.gradient(x) * t + barrier.gradient(x);
            let mut hess = DMatrix::zeros(n, n);
            for j in 0..n {
                let h = 1e-5 * x[j].abs().max(1.0);
                let column =
                    (f.gradient(&moved(x, j, h)) - f.gradient(&moved(x, j, -h))) * t / (2.0 * h);
                hess.set_column(j, &column);
            }
            for g in &barrier.constraints {
                let gi = g(x);
                let h = 1e-4 * x.amax().max(1.0);
                let slope = DVector::from_fn(n, |j, _| {
                    (g(&moved(x, j, h)) - g(&moved(x, j, -h))) / (2.0 * h)
                });
                hess += &slope * slope.transpose() / (gi * gi);
                // Curvature of the constraint itself, zero for a linear one.
                for j in 0..n {
                    for k in 0..n {
                        let second = (g(&moved(&moved(x, j, h), k, h))
                            - g(&moved(&moved(x, j, h), k, -h))
                            - g(&moved(&moved(x, j, -h), k, h))
                            + g(&moved(&moved(x, j, -h), k, -h)))
                            / (4.0 * h * h);
                        // Ignore differences that are only rounding noise.
                        if second.abs() > 1e-6 {
                            hess[(j, k)] += second / -gi;
                        }
                    }
                }
            }
            if grad.iter().chain(hess.iter()).any(|v| !v.is_finite()) {
                return false;
            }
            hess = (&hess + hess.transpose()) * 0.5;
            let mut ridge = 0.0;
            let chol = loop {
                let shifted = &hess + DMatrix::identity(n, n) * ridge;
                if let Some(c) = shifted.cholesky() {
                    break c;
                }
                ridge = if ridge == 0.0 {
                    1e-12 * (1.0 + hess.amax())
                } else {
                    ridge * 10.0
                };
                if !ridge.is_finite() {
                    return false;
                }
            };
            grad.neg_mut();
            let step = chol.solve(&grad);
            let decrement = grad.dot(&step); // squared Newton decrement
            if !decrement.is_finite() || decrement < 0.0 {
                return false;
            }
            if decrement <= 1e-10 {
                return true;
            }
            let start = phi(x);
            let mut s = 1.0;
            loop {
                let next = &*x + &step * s;
                // Near the center the full step is safe, and phi is too
                // large there to measure the decrease.
                let ok = barrier.is_strictly_feasible(&next)
                    && (decrement < 0.05 || phi(&next) <= start - 0.25 * s * decrement);
                if ok {
                    *x = next;
                    break;
                }
                s *= 0.5;
                if s < 1e-12 {
                    return false;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convex_functions::QuadraticFunction;
    use approx::assert_abs_diff_eq;

    fn _box_constraints(n: usize) -> Vec<ConstraintFn> {
        let mut constraints = Vec::new();
        for i in 0..n {
            constraints.push(Box::new(move |x: &DVector<f64>| x[i] - 1.0) as ConstraintFn);
            constraints.push(Box::new(move |x: &DVector<f64>| -x[i] - 0.5) as ConstraintFn);
        }
        constraints
    }

    #[test]
    fn test_barrier_eval() {
        let constraints: Vec<ConstraintFn> = vec![
            Box::new(|x: &DVector<f64>| x[0] - 1.0),
            Box::new(|x: &DVector<f64>| -x[0] - 0.5),
        ];
        let barrier = LogBarrier::new(constraints, 1.0);
        let x = DVector::from_vec(vec![0.0]);
        let val = barrier.eval(&x);
        assert!(val.is_finite());
    }

    #[test]
    fn test_barrier_infeasible() {
        let constraints: Vec<ConstraintFn> = vec![Box::new(|x: &DVector<f64>| x[0] - 1.0)];
        let barrier = LogBarrier::new(constraints, 1.0);
        let x = DVector::from_vec(vec![2.0]);
        assert!(!barrier.is_strictly_feasible(&x));
    }

    #[test]
    fn test_barrier_feasible() {
        let constraints: Vec<ConstraintFn> = vec![
            Box::new(|x: &DVector<f64>| x[0] - 1.0),
            Box::new(|x: &DVector<f64>| -x[0] - 1.0),
        ];
        let barrier = LogBarrier::new(constraints, 1.0);
        let x = DVector::from_vec(vec![0.0]);
        assert!(barrier.is_strictly_feasible(&x));
    }

    #[test]
    fn test_barrier_gradient() {
        let constraints: Vec<ConstraintFn> = vec![
            Box::new(|x: &DVector<f64>| x[0] - 1.0),
            Box::new(|x: &DVector<f64>| -x[0] - 1.0),
        ];
        let barrier = LogBarrier::new(constraints, 1.0);
        let x = DVector::from_vec(vec![0.5]);
        let grad = barrier.gradient(&x);
        assert!(grad.norm() > 0.0);
    }

    #[test]
    fn test_ipm_simple() {
        let q = DMatrix::from_row_slice(1, 1, &[2.0]);
        let c = DVector::from_vec(vec![-1.0]);
        let f = QuadraticFunction::new(q, c);

        let constraints: Vec<ConstraintFn> = vec![
            Box::new(|x: &DVector<f64>| x[0] - 2.0),  // x <= 2
            Box::new(|x: &DVector<f64>| -x[0] - 1.0), // x >= -1
        ];
        let barrier = LogBarrier::new(constraints, 1.0);

        let ipm = InteriorPoint::new(50, 10.0, 1e-6);
        let x0 = DVector::from_vec(vec![0.0]);
        let result = ipm.optimize(&f, &barrier, &x0);
        // Unconstrained optimum is x = 0.5, which is feasible
        assert_abs_diff_eq!(result.x[0], 0.5, epsilon = 0.1);
    }

    #[test]
    fn test_ipm_central_path() {
        let q = DMatrix::from_row_slice(1, 1, &[2.0]);
        let c = DVector::from_vec(vec![-3.0]);
        let f = QuadraticFunction::new(q, c);

        let constraints: Vec<ConstraintFn> = vec![
            Box::new(|x: &DVector<f64>| x[0] - 1.0), // x <= 1
            Box::new(|x: &DVector<f64>| -x[0]),      // x >= 0
        ];
        let barrier = LogBarrier::new(constraints, 1.0);

        let ipm = InteriorPoint::new(30, 5.0, 1e-6);
        let x0 = DVector::from_vec(vec![0.5]);
        let result = ipm.optimize(&f, &barrier, &x0);
        // Unconstrained optimum is x = 1.5, but constraint x <= 1 means x* = 1
        assert!(!result.central_path.is_empty());
    }
}
