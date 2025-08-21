"""
Module for voltage-dependent capacitance models in JAX using BoxOSQP solver.
"""

from typing import Callable, Tuple, Union
import jax
import jax.numpy as jnp
from functools import partial
from jaxopt import BoxOSQP


# Type aliases for capacitance functions
CapacitanceFunction = Callable[[jnp.ndarray], jnp.ndarray]

qp = BoxOSQP(check_primal_dual_infeasability=False, verbose=False)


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
        
        # For single voltage queries
        self.get_cdd = jax.jit(cdd_func)
        self.get_cgd = jax.jit(cgd_func)
        
    def compute_all_capacitances(self, vg_batch: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Compute all capacitance matrices for a batch of gate voltages.
        
        Parameters:
        -----------
        vg_batch : jnp.ndarray
            Array of gate voltages, shape (n_points, n_gates)
            
        Returns:
        --------
        cdd_batch : jnp.ndarray
            Dot-to-dot capacitance matrices, shape (n_points, n_dots, n_dots)
        cdd_inv_batch : jnp.ndarray
            Inverse of Cdd matrices, shape (n_points, n_dots, n_dots)
        cgd_batch : jnp.ndarray
            Gate-to-dot capacitance matrices, shape (n_points, n_dots, n_gates)
        """
        cdd_batch = self.get_cdd_batch(vg_batch)
        cdd_inv_batch = self.get_cdd_inv_batch(cdd_batch)
        cgd_batch = self.get_cgd_batch(vg_batch)
        return cdd_batch, cdd_inv_batch, cgd_batch


def linear_voltage_dependent_cdd(vg: jnp.ndarray, 
                                cdd_0: jnp.ndarray,
                                alpha: float = 0.1) -> jnp.ndarray:
    v_scale = 1 + alpha * jnp.mean(jnp.abs(vg))
    return cdd_0 * v_scale


def linear_voltage_dependent_cgd(vg: jnp.ndarray,
                                cgd_0: jnp.ndarray,
                                beta: float = 0.01) -> jnp.ndarray:
    v_scale = 1 + beta * jnp.mean(jnp.abs(vg))
    return cgd_0 * v_scale


def quadratic_voltage_dependent_cdd(vg: jnp.ndarray,
                                   cdd_0: jnp.ndarray,
                                   gamma: float = 0.01) -> jnp.ndarray:
    v_scale = 1 + gamma * jnp.sum(vg**2)
    return cdd_0 * v_scale


def sigmoid_voltage_dependent_cdd(vg: jnp.ndarray,
                                 cdd_0: jnp.ndarray,
                                 v_char: float = 1.0,
                                 delta: float = 0.5) -> jnp.ndarray:
    v_norm = jnp.linalg.norm(vg) / v_char
    v_scale = 1 + delta * jax.nn.sigmoid(v_norm - 1)
    return cdd_0 * v_scale


def gate_specific_voltage_dependent_cgd(vg: jnp.ndarray,
                                       cgd_0: jnp.ndarray,
                                       beta_gates: jnp.ndarray) -> jnp.ndarray:
    """
    Gate-specific voltage dependence where each gate has different sensitivity.
    
    C_gd[i,j](V) = C_gd^0[i,j] * (1 + beta_j * |V_j|)
    """
    v_scale = 1 + beta_gates * jnp.abs(vg)
    return cgd_0 * v_scale[None, :]  # Broadcasting over dot dimension


# Ground state computation functions using BoxOSQP
@partial(jax.jit, static_argnums=(4, 5))
def compute_ground_states_open_fast(vg_batch: jnp.ndarray,
                                   cdd_batch: jnp.ndarray,
                                   cdd_inv_batch: jnp.ndarray,
                                   cgd_batch: jnp.ndarray,
                                   n_dot: int,
                                   T: float) -> jnp.ndarray:
    """
    Fast computation of ground states for open arrays using pre-computed capacitances
    with BoxOSQP solver.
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
            # Use BoxOSQP solver (same as vanilla qarray)
            P = cdd_inv
            q = -cdd_inv @ cgd @ vg
            A = jnp.eye(n_dot)
            l = jnp.zeros(n_dot)
            u = jnp.full(n_dot, fill_value=jnp.inf)
            params = qp.run(params_obj=(P, q), params_eq=A, params_ineq=(l, u)).params
            return params.primal[0]
        
        n_continuous = jax.lax.cond(
            jnp.all(n_continuous >= 0),
            analytical_valid,
            numerical_solution
        )
        
        # Ensure non-negativity (BoxOSQP can sometimes produce tiny negative values)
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


@partial(jax.jit, static_argnums=(4, 5, 6))
def compute_ground_states_closed_fast(vg_batch: jnp.ndarray,
                                     cdd_batch: jnp.ndarray,
                                     cdd_inv_batch: jnp.ndarray,
                                     cgd_batch: jnp.ndarray,
                                     n_charge: int,
                                     n_dot: int,
                                     T: float) -> jnp.ndarray:
    """
    Fast computation of ground states for closed arrays using pre-computed capacitances
    with BoxOSQP solver.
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
            # Use BoxOSQP solver (same as vanilla qarray)
            P = cdd_inv
            q = -cdd_inv @ cgd @ vg
            
            l = jnp.concatenate([jnp.array([n_charge]), jnp.zeros(n_dot)])
            u = jnp.full(n_dot + 1, n_charge)
            A = jnp.concatenate((jnp.ones((1, n_dot)), jnp.eye(n_dot)), axis=0)
            
            params = qp.run(params_obj=(P, q), params_eq=A, params_ineq=(l, u)).params
            return params.primal[0]
        
        n_continuous = jax.lax.cond(
            jnp.all(jnp.logical_and(n_continuous >= 0, n_continuous <= n_charge)),
            analytical_valid,
            numerical_solution
        )
        
        # Ensure constraints are satisfied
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


# Convenience functions
def ground_state_open_vd_fast(vg_batch: jnp.ndarray,
                             cap_model: VoltageDependendentCapacitanceModel,
                             T: float = 0.) -> jnp.ndarray:
    """
    Compute ground states for open arrays with voltage-dependent capacitance.
    """
    cdd_batch, cdd_inv_batch, cgd_batch = cap_model.compute_all_capacitances(vg_batch)
    return compute_ground_states_open_fast(vg_batch, cdd_batch, cdd_inv_batch, cgd_batch, 
                                          cap_model.n_dot, T)


def ground_state_closed_vd_fast(vg_batch: jnp.ndarray,
                               n_charge: int,
                               cap_model: VoltageDependendentCapacitanceModel,
                               T: float = 0.) -> jnp.ndarray:
    """
    Compute ground states for closed arrays with voltage-dependent capacitance.
    """
    cdd_batch, cdd_inv_batch, cgd_batch = cap_model.compute_all_capacitances(vg_batch)
    return compute_ground_states_closed_fast(vg_batch, cdd_batch, cdd_inv_batch, cgd_batch,
                                            n_charge, cap_model.n_dot, T)
