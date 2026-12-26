//! Resource allocation: optimal distribution under constraints.

use crate::quadratic_programming::{ActiveSetQP, QPProblem};
use crate::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A resource allocation agent with utility function and budget constraint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    pub id: usize,
    /// Utility weights for each resource type.
    pub utility_weights: DVector<f64>,
    /// Risk aversion parameter (higher = more risk averse).
    pub risk_aversion: f64,
    /// Budget constraint (total allocation <= budget).
    pub budget: f64,
}

impl Agent {
    pub fn new(id: usize, utility_weights: DVector<f64>, risk_aversion: f64, budget: f64) -> Self {
        Self {
            id,
            utility_weights,
            risk_aversion,
            budget,
        }
    }

    /// Compute utility for a given resource allocation.
    /// U(x) = w^T x - (α/2) ||x||^2 (quadratic utility with risk aversion).
    pub fn utility(&self, x: &DVector<f64>) -> f64 {
        self.utility_weights.dot(x) - 0.5 * self.risk_aversion * x.norm_squared()
    }

    /// Gradient of utility.
    pub fn utility_gradient(&self, x: &DVector<f64>) -> DVector<f64> {
        &self.utility_weights - x * self.risk_aversion
    }

    /// Hessian of utility.
    pub fn utility_hessian(&self, n: usize) -> DMatrix<f64> {
        DMatrix::from_diagonal_element(n, n, -self.risk_aversion)
    }
}

/// Resource allocation problem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceAllocation {
    /// Agents competing for resources.
    pub agents: Vec<Agent>,
    /// Total available resources.
    pub total_resources: DVector<f64>,
    /// Number of resource types.
    pub n_resources: usize,
}

/// Result of resource allocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllocationResult {
    /// Allocation for each agent: allocations[i] is the vector for agent i.
    pub allocations: Vec<DVector<f64>>,
    /// Total social welfare (sum of utilities).
    pub social_welfare: f64,
    /// Individual utilities.
    pub utilities: Vec<f64>,
    /// Whether constraints are satisfied.
    pub feasible: bool,
    /// Convergence status.
    pub converged: bool,
}

/// Utility for the social welfare optimization problem.
impl ResourceAllocation {
    pub fn new(agents: Vec<Agent>, total_resources: DVector<f64>) -> Self {
        let n_resources = total_resources.nrows();
        Self {
            agents,
            total_resources,
            n_resources,
        }
    }

    /// Maximize the sum of utilities subject to `x >= 0`, each agent's total
    /// within its budget, and each resource within its supply.
    ///
    /// Needs positive `risk_aversion` for every agent; zero is not supported.
    /// Invalid input gives zero allocations with `converged` and `feasible`
    /// false.
    pub fn allocate(&self) -> AllocationResult {
        let n_agents = self.agents.len();
        let n_res = self.n_resources;
        let dim = n_agents * n_res;
        if !self.valid() || self.agents.iter().any(|a| a.risk_aversion <= 0.0) {
            return self.rejected();
        }

        let mut q = DMatrix::zeros(dim, dim);
        let mut c = DVector::zeros(dim);
        let mut a = DMatrix::zeros(dim + n_agents + n_res, dim);
        let mut b = DVector::zeros(dim + n_agents + n_res);
        for i in 0..n_agents {
            b[dim + i] = self.agents[i].budget;
            for j in 0..n_res {
                let v = i * n_res + j;
                q[(v, v)] = self.agents[i].risk_aversion;
                c[v] = -self.agents[i].utility_weights[j];
                a[(v, v)] = -1.0;
                a[(dim + i, v)] = 1.0;
                a[(dim + n_agents + j, v)] = 1.0;
            }
        }
        for j in 0..n_res {
            b[dim + n_agents + j] = self.total_resources[j];
        }
        let solved = ActiveSetQP::new(20 * (dim + 10), 1e-9).solve(&QPProblem::new(q, c, a, b));
        if !solved.converged {
            return self.rejected();
        }

        let allocations: Vec<DVector<f64>> = (0..n_agents)
            .map(|i| DVector::from_fn(n_res, |j, _| solved.x[i * n_res + j].max(0.0)))
            .collect();
        self.result(allocations, true, true)
    }

    /// Split every resource in proportion to the budgets (a formula, not a
    /// search). `feasible` is false if a share is larger than the agent's budget.
    pub fn proportional_fair(&self) -> AllocationResult {
        let total_budget: f64 = self.agents.iter().map(|a| a.budget).sum();
        if !self.valid() || total_budget <= 0.0 {
            return self.rejected();
        }
        let allocations: Vec<DVector<f64>> = self
            .agents
            .iter()
            .map(|agent| {
                self.total_resources
                    .map(|r| r * (agent.budget / total_budget))
            })
            .collect();
        let feasible = allocations
            .iter()
            .zip(&self.agents)
            .all(|(x, agent)| x.sum() <= agent.budget * (1.0 + 1e-12));
        self.result(allocations, feasible, true)
    }

    /// At least one agent and resource, finite numbers, matching sizes, and
    /// no negative budget or supply.
    fn valid(&self) -> bool {
        let n = self.n_resources;
        let good = |v: &f64| v.is_finite() && *v >= 0.0;
        n > 0
            && !self.agents.is_empty()
            && self.total_resources.len() == n
            && self.total_resources.iter().all(good)
            && self.agents.iter().all(|a| {
                good(&a.budget)
                    && a.risk_aversion.is_finite()
                    && a.utility_weights.len() == n
                    && a.utility_weights.iter().all(|w| w.is_finite())
            })
    }

    fn rejected(&self) -> AllocationResult {
        let zeros = vec![DVector::zeros(self.n_resources); self.agents.len()];
        AllocationResult {
            allocations: zeros,
            social_welfare: f64::NAN,
            utilities: vec![f64::NAN; self.agents.len()],
            feasible: false,
            converged: false,
        }
    }

    fn result(
        &self,
        allocations: Vec<DVector<f64>>,
        feasible: bool,
        converged: bool,
    ) -> AllocationResult {
        let utilities: Vec<f64> = self
            .agents
            .iter()
            .zip(&allocations)
            .map(|(a, x)| a.utility(x))
            .collect();
        AllocationResult {
            social_welfare: utilities.iter().sum(),
            allocations,
            utilities,
            feasible,
            converged,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_agent_utility() {
        let agent = Agent::new(0, DVector::from_vec(vec![3.0, 2.0]), 0.5, 10.0);
        let x = DVector::from_vec(vec![2.0, 3.0]);
        let util = agent.utility(&x);
        // 3*2 + 2*3 - 0.5*0.5*(4+9) = 12 - 3.25 = 8.75
        assert_abs_diff_eq!(util, 8.75, epsilon = 1e-10);
    }

    #[test]
    fn test_agent_utility_gradient() {
        let agent = Agent::new(0, DVector::from_vec(vec![3.0, 2.0]), 1.0, 10.0);
        let x = DVector::from_vec(vec![1.0, 1.0]);
        let grad = agent.utility_gradient(&x);
        assert_abs_diff_eq!(grad[0], 2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(grad[1], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_allocation_two_agents() {
        let a1 = Agent::new(0, DVector::from_vec(vec![5.0, 3.0]), 0.1, 10.0);
        let a2 = Agent::new(1, DVector::from_vec(vec![2.0, 4.0]), 0.1, 10.0);
        let total = DVector::from_vec(vec![20.0, 20.0]);
        let problem = ResourceAllocation::new(vec![a1, a2], total);
        let result = problem.allocate();
        assert!(result.feasible);
        assert_eq!(result.allocations.len(), 2);
        // Total allocation shouldn't exceed total resources
        let total_alloc: DVector<f64> = result
            .allocations
            .iter()
            .fold(DVector::zeros(2), |acc, a| acc + a);
        assert!(total_alloc[0] <= 20.0 + 1e-6);
        assert!(total_alloc[1] <= 20.0 + 1e-6);
    }

    #[test]
    fn test_proportional_fair() {
        let a1 = Agent::new(0, DVector::from_vec(vec![5.0]), 0.1, 10.0);
        let a2 = Agent::new(1, DVector::from_vec(vec![3.0]), 0.1, 20.0);
        let total = DVector::from_vec(vec![30.0]);
        let problem = ResourceAllocation::new(vec![a1, a2], total);
        let result = problem.proportional_fair();
        // a1 gets 10/30 * 30 = 10, a2 gets 20/30 * 30 = 20
        assert_abs_diff_eq!(result.allocations[0][0], 10.0, epsilon = 1e-10);
        assert_abs_diff_eq!(result.allocations[1][0], 20.0, epsilon = 1e-10);
    }

    #[test]
    fn test_allocation_nonnegative() {
        let a1 = Agent::new(0, DVector::from_vec(vec![5.0, 3.0]), 0.5, 10.0);
        let a2 = Agent::new(1, DVector::from_vec(vec![2.0, 4.0]), 0.5, 10.0);
        let total = DVector::from_vec(vec![10.0, 10.0]);
        let problem = ResourceAllocation::new(vec![a1, a2], total);
        let result = problem.allocate();
        for alloc in &result.allocations {
            for &v in alloc.iter() {
                assert!(v >= -1e-6, "Negative allocation: {}", v);
            }
        }
    }

    #[test]
    fn test_social_welfare_positive() {
        let a1 = Agent::new(0, DVector::from_vec(vec![5.0]), 0.1, 10.0);
        let a2 = Agent::new(1, DVector::from_vec(vec![3.0]), 0.1, 10.0);
        let total = DVector::from_vec(vec![20.0]);
        let problem = ResourceAllocation::new(vec![a1, a2], total);
        let result = problem.allocate();
        assert!(result.social_welfare > 0.0);
    }

    #[test]
    fn test_allocation_respects_budget() {
        let a1 = Agent::new(0, DVector::from_vec(vec![10.0]), 0.1, 5.0);
        let a2 = Agent::new(1, DVector::from_vec(vec![10.0]), 0.1, 5.0);
        let total = DVector::from_vec(vec![100.0]);
        let problem = ResourceAllocation::new(vec![a1, a2], total);
        let result = problem.allocate();
        // Budget of each agent is 5
        for alloc in &result.allocations {
            assert!(alloc.sum() <= 5.0 + 1e-6);
        }
    }

    #[test]
    fn test_multi_resource_allocation() {
        let a1 = Agent::new(0, DVector::from_vec(vec![3.0, 5.0, 2.0]), 0.2, 15.0);
        let a2 = Agent::new(1, DVector::from_vec(vec![4.0, 2.0, 6.0]), 0.2, 15.0);
        let a3 = Agent::new(2, DVector::from_vec(vec![1.0, 3.0, 4.0]), 0.2, 10.0);
        let total = DVector::from_vec(vec![30.0, 30.0, 30.0]);
        let problem = ResourceAllocation::new(vec![a1, a2, a3], total);
        let result = problem.allocate();
        assert_eq!(result.allocations.len(), 3);
        assert!(result.social_welfare > 0.0);
    }
}
