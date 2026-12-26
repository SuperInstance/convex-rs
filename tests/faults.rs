//! One test per reported fault. Each failed on 0.1.0.
use convex_rs::convex_functions::{Objective, QuadraticFunction};
use convex_rs::convex_sets::{intersect, ConvexSet};
use convex_rs::interior_point::{InteriorPoint, LogBarrier};
use convex_rs::linear_programming::{LPProblem, SimplexMethod};
use convex_rs::proximal::ProximalGradient;
use convex_rs::quadratic_programming::{ActiveSetQP, QPProblem};
use convex_rs::resource_allocation::{Agent, ResourceAllocation};
use convex_rs::{DMatrix, DVector};

fn v(x: &[f64]) -> DVector<f64> {
    DVector::from_column_slice(x)
}
fn m(r: usize, c: usize, x: &[f64]) -> DMatrix<f64> {
    DMatrix::from_row_slice(r, c, x)
}
fn lp(c: &[f64], r: usize, a: &[f64], b: &[f64]) -> LPProblem {
    LPProblem::new(v(c), m(r, c.len(), a), v(b))
}

#[test]
fn simplex_infeasible_is_not_converged() {
    let r = SimplexMethod::default().solve(&lp(&[1.0], 2, &[1.0, 1.0], &[1.0, 2.0]));
    assert!(!r.converged, "{r:?}");
}

#[test]
fn simplex_negative_rhs() {
    let r = SimplexMethod::default().solve(&lp(&[1.0], 1, &[-1.0], &[-1.0]));
    assert!(r.converged && (r.x[0] - 1.0).abs() < 1e-9, "{r:?}");
}

#[test]
fn simplex_dual_has_no_gap() {
    let r = SimplexMethod::default().solve(&lp(&[-1.0, -1.0, 0.0], 1, &[1.0, 1.0, 1.0], &[1.0]));
    assert!(r.duality_gap < 1e-9, "{r:?}");
    assert!((r.dual_variables[0] + 1.0).abs() < 1e-9, "{r:?}");
}

#[test]
fn qp_multiplier_is_correct() {
    let p = QPProblem::new(
        DMatrix::identity(2, 2),
        v(&[-2.0, -2.0]),
        m(1, 2, &[1.0, 1.0]),
        v(&[2.0]),
    );
    // x = (1,1) lies on the constraint with multiplier 1.
    let r = ActiveSetQP::default().solve(&p);
    assert!(r.converged, "{r:?}");
    assert!((r.lambda[0] - 1.0).abs() < 1e-8, "{r:?}");
}

#[test]
fn qp_equality_is_honoured() {
    let p = QPProblem::new(
        DMatrix::identity(2, 2),
        v(&[0.0, 0.0]),
        DMatrix::zeros(0, 2),
        DVector::zeros(0),
    )
    .with_equality(m(1, 2, &[1.0, 1.0]), v(&[2.0]));
    let r = ActiveSetQP::default().solve(&p);
    assert!(r.converged, "{r:?}");
    assert!((r.x[0] - 1.0).abs() < 1e-8 && (r.x[1] - 1.0).abs() < 1e-8);
    assert!((r.nu.unwrap()[0] + 1.0).abs() < 1e-8);
}

#[test]
fn interior_point_finds_interior_minimum() {
    let f = QuadraticFunction::new(m(1, 1, &[2.0]), v(&[-10.0]));
    let b = LogBarrier::new(vec![Box::new(|x: &DVector<f64>| x[0] - 10.0)], 1.0);
    let r = InteriorPoint::default().optimize(&f, &b, &v(&[9.99]));
    assert!(r.converged && (r.x[0] - 5.0).abs() < 1e-6, "{:?}", r.x);
}

#[test]
fn interior_point_rejects_infeasible_start() {
    let f = QuadraticFunction::new(m(1, 1, &[2.0]), v(&[0.0]));
    let b = LogBarrier::new(vec![Box::new(|x: &DVector<f64>| x[0] - 1.0)], 1.0);
    let r = InteriorPoint::default().optimize(&f, &b, &v(&[5.0]));
    assert!(!r.converged, "{:?}", r.x);
}

#[test]
fn barrier_value_has_the_documented_sign() {
    let b = LogBarrier::new(vec![Box::new(|x: &DVector<f64>| x[0] - 4.0)], 1.0);
    assert!((b.eval(&v(&[0.0])) + 4.0_f64.ln()).abs() < 1e-12);
}

#[test]
fn projections_move_the_point() {
    let h = ConvexSet::Halfspace {
        a: v(&[1.0]),
        b: 0.0,
    };
    assert!(h.project(&v(&[5.0]))[0].abs() < 1e-12);
    let a = ConvexSet::Affine {
        a: m(1, 2, &[1.0, 1.0]),
        b: v(&[2.0]),
    };
    assert!((a.project(&v(&[3.0, 3.0])) - v(&[1.0, 1.0])).norm() < 1e-9);
    let p = ConvexSet::Polyhedron {
        a: m(2, 2, &[1.0, 0.0, 0.0, 1.0]),
        b: v(&[0.0, 0.0]),
        c: None,
        d: None,
    };
    assert!(
        p.project(&v(&[5.0, -1.0]))
            .metric_distance(&v(&[0.0, -1.0]))
            < 1e-9
    );
}

#[test]
fn intersect_of_halfspaces() {
    let h1 = ConvexSet::Halfspace {
        a: v(&[-1.0]),
        b: -1.0,
    };
    let h2 = ConvexSet::Halfspace {
        a: v(&[1.0]),
        b: 2.0,
    };
    assert!(intersect(&h1, &h2, 1e-9).is_some());
}

#[test]
fn lasso_reports_convergence() {
    let r = ProximalGradient::accelerated(0.5).lasso(
        &DMatrix::identity(2, 2),
        &v(&[3.0, -2.0]),
        1.0,
        &DVector::zeros(2),
    );
    assert!(r.converged, "x={:?} residual={}", r.x, r.gradient_norm);
}

#[test]
fn lasso_with_nan_data_is_not_converged() {
    let r = ProximalGradient::new(50, 1e-8, 0.5).lasso(
        &DMatrix::identity(1, 1),
        &v(&[f64::NAN]),
        1.0,
        &DVector::zeros(1),
    );
    assert!(!r.converged, "{:?}", r.x);
}

#[test]
fn generic_proximal_gradient_converges_on_nonsmooth_term() {
    // min 0.5 x^2 - 0.5 x + |x| has its minimum at 0, where the smooth gradient is -0.5.
    let f = QuadraticFunction::new(m(1, 1, &[1.0]), v(&[-0.5]));
    let pg = ProximalGradient::new(1000, 1e-8, 0.5);
    let r = pg.optimize(
        &f,
        &|z| convex_rs::proximal::soft_threshold(z, 0.5),
        &v(&[3.0]),
    );
    assert!(r.converged, "{r:?}");
}

#[test]
fn gradient_of_asymmetric_quadratic() {
    let f = QuadraticFunction::new(m(2, 2, &[1.0, 2.0, 0.0, 1.0]), v(&[0.0, 0.0]));
    assert_eq!(f.gradient(&v(&[1.0, 0.0])), v(&[1.0, 1.0]));
}

#[test]
fn allocation_uses_the_binding_resource_optimally() {
    // One unit to share; agent 0 values it at 10, agent 1 at 1. All of it goes to agent 0.
    let p = ResourceAllocation::new(
        vec![
            Agent::new(0, v(&[10.0]), 1.0, 100.0),
            Agent::new(1, v(&[1.0]), 1.0, 100.0),
        ],
        v(&[1.0]),
    );
    let r = p.allocate();
    assert!(r.converged && r.feasible);
    assert!((r.allocations[0][0] - 1.0).abs() < 1e-8, "{r:?}");
    let welfare: f64 = p
        .agents
        .iter()
        .zip(&r.allocations)
        .map(|(a, x)| a.utility(x))
        .sum();
    assert!((r.social_welfare - welfare).abs() < 1e-9);
}

#[test]
fn proportional_share_over_budget_is_not_feasible() {
    let p = ResourceAllocation::new(vec![Agent::new(0, v(&[1.0]), 1.0, 1.0)], v(&[30.0]));
    assert!(!p.proportional_fair().feasible);
}
