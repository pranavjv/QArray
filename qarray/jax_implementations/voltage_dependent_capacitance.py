"""
Module for voltage-dependent capacitance models in JAX.
"""

from typing import Callable, Tuple, Union
import jax
import jax.numpy as jnp
from functools import partial


# Type aliases for capacitance functions
CapacitanceFunction = Callable[[jnp.ndarray], jnp.ndarray]


class VoltageDependendentCapacitanceModel:
    """
    Optimized voltage-dependent capacitance model that pre-vectorizes operations.
    """
    
    def __init__(self, 
                 cdd_func: Callable,
                 cgd_func: Callable,
                 n_dot: int,
                 n_gate: int):
        """
        Initialize the fast voltage-dependent capacitance model.
        
        Parameters:
        -----------
        cdd_func : Callable
            Function that takes voltage and returns the dot-to-dot capacitance matrix
        cgd_func : Callable  
            Function that takes voltage and returns the gate-to-dot capacitance matrix
        n_dot : int
            Number of quantum dots
        n_gate : int
            Number of gates
        """
        self.n_dot = n_dot
        self.n_gate = n_gate
        
        # Create vectorized versions of the capacitance functions
        self.cdd_func_vmap = jax.vmap(cdd_func)
        self.cgd_func_vmap = jax.vmap(cgd_func)
        
        # JIT compile the vectorized functions
        self.get_cdd_batch = jax.jit(self.cdd_func_vmap)
        self.get_cgd_batch = jax.jit(self.cgd_func_vmap)
        self.get_cdd_inv_batch = jax.jit(jax.vmap(jnp.linalg.inv))
        
    def get_cdd(self, vg: jnp.ndarray) -> jnp.ndarray:
        """Get the dot-to-dot capacitance matrix for given gate voltages."""
        return self.cdd_func_vmap(vg.reshape(1, -1))[0] if vg.ndim == 1 else self.cdd_func_vmap(vg)
    
    def get_cgd(self, vg: jnp.ndarray) -> jnp.ndarray:
        """Get the gate-to-dot capacitance matrix for given gate voltages."""
        return self.cgd_func_vmap(vg.reshape(1, -1))[0] if vg.ndim == 1 else self.cgd_func_vmap(vg)
    
    def get_cdd_inv(self, vg: jnp.ndarray) -> jnp.ndarray:
        """Get the inverse of the dot-to-dot capacitance matrix."""
        cdd = self.get_cdd(vg)
        return jnp.linalg.inv(cdd)
    
    def compute_capacitances_batch(self, vg_batch: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Compute all capacitance matrices for a batch of voltages at once.
        
        Parameters:
        -----------
        vg_batch : jnp.ndarray
            Batch of gate voltages of shape (batch_size, n_gate)
            
        Returns:
        --------
        Tuple of (cdd_batch, cdd_inv_batch, cgd_batch)
        """
        cdd_batch = self.get_cdd_batch(vg_batch)
        cgd_batch = self.get_cgd_batch(vg_batch)
        cdd_inv_batch = self.get_cdd_inv_batch(cdd_batch)
        
        return cdd_batch, cdd_inv_batch, cgd_batch


# Example voltage-dependent capacitance functions
def linear_voltage_dependent_cdd(vg: jnp.ndarray, 
                                 cdd_0: jnp.ndarray, 
                                 alpha: float = 0.5) -> jnp.ndarray:
    """
    
    Parameters:
    -----------
    vg : jnp.ndarray
        Gate voltages
    cdd_0 : jnp.ndarray
        Base capacitance matrix
    alpha : float
        Voltage dependence coefficient
    """
    v_magnitude = jnp.mean(jnp.abs(vg))
    return cdd_0 * (1 + alpha * v_magnitude)


def linear_voltage_dependent_cgd(vg: jnp.ndarray,
                                cgd_0: jnp.ndarray,
                                beta: float = 0.01) -> jnp.ndarray:
    """
    Parameters:
    -----------
    vg : jnp.ndarray
        Gate voltages  
    cgd_0 : jnp.ndarray
        Base capacitance matrix
    beta : float
        Voltage dependence coefficient
    """
    v_magnitude = jnp.mean(jnp.abs(vg))
    return cgd_0 * (1 + beta * v_magnitude)


def voltage_difference_dependent_cdd(vg: jnp.ndarray,
                                    cdd_0: jnp.ndarray,
                                    alpha: float = 0.2) -> jnp.ndarray:
    """
    
    Parameters:
    -----------
    vg : jnp.ndarray
        Gate voltages
    cdd_0 : jnp.ndarray
        Base capacitance matrix
    alpha : float
        Voltage dependence coefficient
    """
    # Calculate voltage difference between gates
    v_diff = jnp.abs(vg[0] - vg[1])
    
    # Modulate off-diagonal (interdot) terms based on voltage difference
    result = cdd_0.copy()
    factor = 1 + alpha * v_diff / (1 + 0.1 * v_diff)  # Saturating function
    
    # Only modify off-diagonal terms (interdot coupling)
    n_dot = cdd_0.shape[0]
    for i in range(n_dot):
        for j in range(n_dot):
            if i != j:
                result = result.at[i, j].multiply(factor)
    
    return result


def gate_specific_voltage_dependent_cgd(vg: jnp.ndarray,
                                       cgd_0: jnp.ndarray,
                                       beta: float = 0.1) -> jnp.ndarray:
    """
    
    Parameters:
    -----------
    vg : jnp.ndarray
        Gate voltages
    cgd_0 : jnp.ndarray
        Base capacitance matrix
    beta : float
        Voltage dependence coefficient
    """
    result = cgd_0.copy()
    n_gate = cgd_0.shape[1]
    
    # Each gate coupling responds to its own voltage
    for i in range(n_gate):
        factor = 1 + beta * jnp.abs(vg[i])
        result = result.at[:, i].multiply(factor)
    
    return result


# Optimized ground state computation using pre-computed capacitances
@partial(jax.jit, static_argnums=(4, 5, 6))
def compute_ground_states_open_fast(vg_batch: jnp.ndarray,
                                   cdd_batch: jnp.ndarray,
                                   cdd_inv_batch: jnp.ndarray,
                                   cgd_batch: jnp.ndarray,
                                   n_dot: int,
                                   T: float,
                                   qp_solver) -> jnp.ndarray:
    """
    Fast computation of ground states for open arrays using pre-computed capacitances.
    """
    # Import inside function to avoid circular imports
    try:
        # Try absolute import first
        from qarray.jax_implementations.default_jax.charge_configuration_generators import open_charge_configurations_jax
        from qarray.jax_implementations.helper_functions import softargmin, hardargmin
    except ImportError:
        try:
            # Try relative import
            from .default_jax.charge_configuration_generators import open_charge_configurations_jax
            from .helper_functions import softargmin, hardargmin
        except ImportError:
            # Direct import for standalone usage
            from default_jax.charge_configuration_generators import open_charge_configurations_jax
            from helper_functions import softargmin, hardargmin
    
    def compute_single_ground_state(vg, cdd, cdd_inv, cgd):
        # Analytical solution
        n_continuous = cgd @ vg
        
        # Check if analytical solution is valid
        def analytical_valid():
            return n_continuous
        
        def numerical_solution():
            # Implement projected gradient descent for non-negative least squares
            # Solve: min 0.5 * n^T @ Cdd_inv @ n - n^T @ Cdd_inv @ Cgd @ vg
            # s.t. n >= 0
            
            # Initial guess: clip analytical solution
            n = jnp.clip(cgd @ vg, 0, None)
            
            # Gradient descent parameters
            lr = 0.1  # Learning rate
            n_iter = 50  # Number of iterations
            
            def step(i, n):
                # Compute gradient
                grad = cdd_inv @ n - cdd_inv @ cgd @ vg
                # Gradient step
                n_new = n - lr * grad
                # Project to non-negative orthant
                n_new = jnp.clip(n_new, 0, None)
                return n_new
            
            # Run projected gradient descent
            n_final = jax.lax.fori_loop(0, n_iter, step, n)
            return n_final
        
        n_continuous = jax.lax.cond(
            jnp.all(n_continuous >= 0),
            analytical_valid,
            numerical_solution
        )
        
        n_continuous = jnp.clip(n_continuous, 0, None)
        
        # Compute argmin
        n_list = open_charge_configurations_jax(n_continuous)
        v_dash = cgd @ vg
        F = jnp.einsum('...i, ij, ...j', n_list - v_dash, cdd_inv, n_list - v_dash)
        
        return jax.lax.cond(T > 0.,
                           lambda: softargmin(F, n_list, T),
                           lambda: hardargmin(F, n_list))
    
    # Vectorize over all voltage points
    return jax.vmap(compute_single_ground_state)(vg_batch, cdd_batch, cdd_inv_batch, cgd_batch)


@partial(jax.jit, static_argnums=(5, 6, 7))
def compute_ground_states_closed_fast(vg_batch: jnp.ndarray,
                                     cdd_batch: jnp.ndarray,
                                     cdd_inv_batch: jnp.ndarray,
                                     cgd_batch: jnp.ndarray,
                                     n_charge: int,
                                     n_dot: int,
                                     T: float,
                                     qp_solver) -> jnp.ndarray:
    """
    Fast computation of ground states for closed arrays using pre-computed capacitances.
    """
    # Import inside function to avoid circular imports
    try:
        # Try absolute import first
        from qarray.jax_implementations.default_jax.charge_configuration_generators import open_charge_configurations_jax
        from qarray.jax_implementations.helper_functions import softargmin, hardargmin
    except ImportError:
        try:
            # Try relative import
            from .default_jax.charge_configuration_generators import open_charge_configurations_jax
            from .helper_functions import softargmin, hardargmin
        except ImportError:
            # Direct import for standalone usage
            from default_jax.charge_configuration_generators import open_charge_configurations_jax
            from helper_functions import softargmin, hardargmin
    
    def compute_single_ground_state(vg, cdd, cdd_inv, cgd):
        # Analytical solution
        n_continuous = jnp.einsum('ij, ...j -> ...i', cgd, vg)
        isolation_correction = (n_charge - n_continuous.sum(axis=-1, keepdims=True)) * cdd.sum(axis=0) / cdd.sum()
        n_continuous = n_continuous + isolation_correction
        
        # Check if analytical solution is valid
        def analytical_valid():
            return n_continuous
        
        def numerical_solution():
            # Implement projected gradient descent for constrained optimization
            # Solve: min 0.5 * n^T @ Cdd_inv @ n - n^T @ Cdd_inv @ Cgd @ vg
            # s.t. sum(n) = n_charge, n >= 0
            
            n_dot = cdd_inv.shape[0]
            
            # Initial guess: project analytical solution onto feasible set
            n = jnp.clip(n_continuous, 0, n_charge)
            # Normalize to satisfy sum constraint
            n = n * n_charge / jnp.sum(n)
            
            # Gradient descent parameters
            lr = 0.1
            n_iter = 50
            
            def project_simplex(x, z):
                """Project x onto the simplex {y : sum(y) = z, y >= 0}"""
                # Sort in descending order
                x_sorted = jnp.sort(x)[::-1]
                # Compute cumulative sum
                cumsum = jnp.cumsum(x_sorted)
                # Find the threshold
                k_array = jnp.arange(1, n_dot + 1)
                t = (cumsum - z) / k_array
                # Find last index where x_sorted > t
                rho = jnp.sum(x_sorted > t) - 1
                theta = t[rho]
                # Project
                return jnp.maximum(x - theta, 0)
            
            def step(i, n):
                # Compute gradient
                grad = cdd_inv @ n - cdd_inv @ cgd @ vg
                # Gradient step
                n_new = n - lr * grad
                # Project onto simplex
                n_new = project_simplex(n_new, n_charge)
                return n_new
            
            # Run projected gradient descent
            n_final = jax.lax.fori_loop(0, n_iter, step, n)
            return n_final
        
        n_continuous = jax.lax.cond(
            jnp.all(jnp.logical_and(n_continuous >= 0, n_continuous <= n_charge)),
            analytical_valid,
            numerical_solution
        )
        
        n_continuous = jnp.clip(n_continuous, 0, n_charge)
        
        # Compute argmin
        n_list = open_charge_configurations_jax(n_continuous)
        mask = (jnp.sum(n_list, axis=-1) != n_charge) * jnp.inf
        v_dash = cgd @ vg
        F = jnp.einsum('...i, ij, ...j', n_list - v_dash, cdd_inv, n_list - v_dash)
        F = F + mask
        
        return jax.lax.cond(T > 0.,
                           lambda: softargmin(F, n_list, T),
                           lambda: hardargmin(F, n_list))
    
    # Vectorize over all voltage points
    return jax.vmap(compute_single_ground_state)(vg_batch, cdd_batch, cdd_inv_batch, cgd_batch)


def ground_state_open_vd_fast(vg: jnp.ndarray,
                             cap_model: VoltageDependendentCapacitanceModel,
                             T: float = 0.0) -> jnp.ndarray:
    """
    Fast implementation of ground state calculation for open arrays.
    
    This version pre-computes all capacitances in a single vectorized operation,
    then processes all voltage points together.
    """
    # Pre-compute all capacitances at once
    cdd_batch, cdd_inv_batch, cgd_batch = cap_model.compute_capacitances_batch(vg)
    
    # Compute ground states using pre-computed capacitances
    return compute_ground_states_open_fast(
        vg, cdd_batch, cdd_inv_batch, cgd_batch, 
        cap_model.n_dot, T, None
    )


def ground_state_closed_vd_fast(vg: jnp.ndarray,
                               n_charge: int,
                               cap_model: VoltageDependendentCapacitanceModel,
                               T: float = 0.0) -> jnp.ndarray:
    """
    Fast implementation of ground state calculation for closed arrays.
    
    This version pre-computes all capacitances in a single vectorized operation,
    then processes all voltage points together.
    """
    # Pre-compute all capacitances at once
    cdd_batch, cdd_inv_batch, cgd_batch = cap_model.compute_capacitances_batch(vg)
    
    # Compute ground states using pre-computed capacitances
    return compute_ground_states_closed_fast(
        vg, cdd_batch, cdd_inv_batch, cgd_batch,
        n_charge, cap_model.n_dot, T, None
    )
