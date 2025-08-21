"""
Comparison of constant vs voltage-dependent capacitance models for quantum dot arrays.
"""
import time
from functools import partial
import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt

# Import from the correct module paths
from qarray.jax_implementations.voltage_dependent_capacitance import (
    VoltageDependendentCapacitanceModel,
    linear_voltage_dependent_cdd,
    linear_voltage_dependent_cgd,  # Using linear instead of quadratic
    ground_state_open_vd_fast,
    ground_state_closed_vd_fast
)

# Import the standard JAX implementations for constant capacitance
from qarray.jax_implementations.default_jax import ground_state_open_default_jax, ground_state_closed_default_jax

# Define base capacitance matrices for a double dot system
Cdd_base = np.array([
    [1.2, 0.1],
    [0.1, 1.2]
])

Cgd_base = np.array([
    [-1., -0.2],
    [-0.2, -1]
])

# For constant capacitance model, we need the inverse
Cdd_inv = np.linalg.inv(Cdd_base)

# Create voltage-dependent capacitance functions
# Linear voltage dependence for Cdd: C_dd(V) = C_dd_0 * (1 + alpha * mean(|V|))
cdd_vd_func = partial(linear_voltage_dependent_cdd, cdd_0=jnp.array(Cdd_base), alpha=0.5)

# Linear voltage dependence for Cgd: C_gd(V) = C_gd_0 * (1 + beta * mean(|V|))
cgd_vd_func = partial(linear_voltage_dependent_cgd, cgd_0=jnp.array(Cgd_base), beta=0.5)

# Create voltage-dependent capacitance model
vd_cap_model = VoltageDependendentCapacitanceModel(
    cdd_func=cdd_vd_func,
    cgd_func=cgd_vd_func,
    n_dot=2,
    n_gate=2
)

# Define scan parameters
x_min, x_max, x_res = -3, 3, 100
y_min, y_max, y_res = -3, 3, 100

# Create gate voltage array
x = np.linspace(x_min, x_max, x_res)
y = np.linspace(y_min, y_max, y_res)
X, Y = np.meshgrid(x, y)
vg_array = np.stack([X.flatten(), Y.flatten()], axis=-1)

print("Computing ground states...")
print(f"Grid size: {x_res}x{y_res} ({len(vg_array)} points)")

# 1. Constant capacitance model - open system
t0 = time.time()
n_constant_open = ground_state_open_default_jax(vg_array, cgd=Cgd_base, cdd_inv=Cdd_inv, T=0.)
n_constant_open = n_constant_open.reshape(y_res, x_res, 2)
t1 = time.time()
constant_open_time = t1 - t0
print(f'Constant capacitance (open) took {constant_open_time:.3f} seconds')

# 2. Voltage-dependent capacitance model - open system
t0 = time.time()
n_vd_open = ground_state_open_vd_fast(vg_array, vd_cap_model, T=0.)
n_vd_open = n_vd_open.reshape(y_res, x_res, 2)
t1 = time.time()
vd_open_time = t1 - t0
print(f'Voltage-dependent capacitance (open) took {vd_open_time:.3f} seconds')
print(f'Speed ratio: {vd_open_time/constant_open_time:.1f}x')

# 3. Constant capacitance model - closed system with 2 charges
t0 = time.time()
n_constant_closed = ground_state_closed_default_jax(vg_array, n_charge=2, cgd=Cgd_base, 
                                                   cdd=Cdd_base, cdd_inv=Cdd_inv, T=0.)
n_constant_closed = n_constant_closed.reshape(y_res, x_res, 2)
t1 = time.time()
constant_closed_time = t1 - t0
print(f'Constant capacitance (n=2) took {constant_closed_time:.3f} seconds')

# 4. Voltage-dependent capacitance model - closed system with 2 charges
t0 = time.time()
n_vd_closed = ground_state_closed_vd_fast(vg_array, n_charge=2, cap_model=vd_cap_model, T=0.)
n_vd_closed = n_vd_closed.reshape(y_res, x_res, 2)
t1 = time.time()
vd_closed_time = t1 - t0
print(f'Voltage-dependent capacitance (n=2) took {vd_closed_time:.3f} seconds')
print(f'Speed ratio: {vd_closed_time/constant_closed_time:.1f}x')

# Simple visualization function
def compute_charge_changes(n):
    """Detect charge state transitions"""
    change_x = np.abs(n[1:, :-1, :] - n[:-1, :-1, :]).sum(axis=-1) > 0.5
    change_y = np.abs(n[:-1, 1:, :] - n[:-1, :-1, :]).sum(axis=-1) > 0.5
    changes = np.zeros(n.shape[:2])
    changes[:-1, :-1] = change_x | change_y
    return changes

# Compute charge state changes for visualization
z_constant_open = compute_charge_changes(n_constant_open)
z_vd_open = compute_charge_changes(n_vd_open)
z_constant_closed = compute_charge_changes(n_constant_closed)
z_vd_closed = compute_charge_changes(n_vd_closed)

# Create figure comparing the results
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Plot constant capacitance results
im1 = axes[0, 0].imshow(z_constant_open, extent=[x_min, x_max, y_min, y_max], 
                        origin='lower', aspect='auto', cmap='viridis')
axes[0, 0].set_title('Constant Capacitance\n(Open System)')
axes[0, 0].set_ylabel('$V_2$ (V)')

im2 = axes[1, 0].imshow(z_constant_closed, extent=[x_min, x_max, y_min, y_max], 
                        origin='lower', aspect='auto', cmap='viridis')
axes[1, 0].set_title('Constant Capacitance\n(n=2)')
axes[1, 0].set_xlabel('$V_1$ (V)')
axes[1, 0].set_ylabel('$V_2$ (V)')

# Plot voltage-dependent capacitance results
im3 = axes[0, 1].imshow(z_vd_open, extent=[x_min, x_max, y_min, y_max], 
                        origin='lower', aspect='auto', cmap='viridis')
axes[0, 1].set_title('Voltage-Dependent Capacitance\n(Open System)')

im4 = axes[1, 1].imshow(z_vd_closed, extent=[x_min, x_max, y_min, y_max], 
                        origin='lower', aspect='auto', cmap='viridis')
axes[1, 1].set_title('Voltage-Dependent Capacitance\n(n=2)')
axes[1, 1].set_xlabel('$V_1$ (V)')

# Plot differences
diff_open = z_vd_open.astype(float) - z_constant_open.astype(float)
diff_closed = z_vd_closed.astype(float) - z_constant_closed.astype(float)

im5 = axes[0, 2].imshow(diff_open, extent=[x_min, x_max, y_min, y_max], 
                        origin='lower', aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
axes[0, 2].set_title('Difference\n(VD - Constant, Open)')
cbar1 = plt.colorbar(im5, ax=axes[0, 2])

im6 = axes[1, 2].imshow(diff_closed, extent=[x_min, x_max, y_min, y_max], 
                        origin='lower', aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
axes[1, 2].set_title('Difference\n(VD - Constant, n=2)')
axes[1, 2].set_xlabel('$V_1$ (V)')
cbar2 = plt.colorbar(im6, ax=axes[1, 2])

plt.tight_layout()

# Additional analysis: Show how capacitance varies with voltage
fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))

# Sample voltages for visualization
sample_voltages = np.linspace(-3, 3, 50)
cdd_variations = []
cgd_variations = []

for v in sample_voltages:
    vg_sample = jnp.array([v, 0])  # Vary only V1
    cdd_variations.append(vd_cap_model.get_cdd(vg_sample)[0, 1])  # Off-diagonal element
    cgd_variations.append(vd_cap_model.get_cgd(vg_sample)[0, 0])  # Diagonal element

axes2[0].plot(sample_voltages, cdd_variations, 'b-', linewidth=2)
axes2[0].axhline(y=Cdd_base[0, 1], color='r', linestyle='--', label='Constant value')
axes2[0].set_xlabel('$V_1$ (V)')
axes2[0].set_ylabel('$C_{dd}$ (off-diagonal)')
axes2[0].set_title('Dot-to-Dot Capacitance vs Voltage')
axes2[0].legend()
axes2[0].grid(True, alpha=0.3)

axes2[1].plot(sample_voltages, cgd_variations, 'b-', linewidth=2)
axes2[1].axhline(y=Cgd_base[0, 0], color='r', linestyle='--', label='Constant value')
axes2[1].set_xlabel('$V_1$ (V)')
axes2[1].set_ylabel('$C_{gd}$ (diagonal)')
axes2[1].set_title('Gate-to-Dot Capacitance vs Voltage')
axes2[1].legend()
axes2[1].grid(True, alpha=0.3)

plt.tight_layout()

# Print summary statistics

plt.show()

