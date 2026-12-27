use convex_rs::convex_functions::QuadraticFunction;
use convex_rs::gradient_descent::GradientDescent;
use convex_rs::{DMatrix, DVector};
fn main() {
    let q = DMatrix::from_row_slice(2, 2, &[4.0, 0.0, 0.0, 2.0]);
    let f = QuadraticFunction::new(q, DVector::from_vec(vec![-2.0, -4.0]));
    let r = GradientDescent::default().optimize(&f, &DVector::from_vec(vec![10.0, 10.0]));
    let checksum = ((r.x[0] * 1e6).round() as i64)
        + ((r.x[1] * 1e6).round() as i64)
        + ((r.value * 1e6).round() as i64);
    println!(
        "PROVING convex-rs x0={:.6} x1={:.6} value={:.6} checksum={}",
        r.x[0], r.x[1], r.value, checksum
    );
    assert!((r.x[0] - 0.5).abs() < 1e-3 && (r.x[1] - 2.0).abs() < 1e-3);
}
