import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.constants import e, m_e, c, hbar
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import shift

#pulse middle
t_0 = 300e-15
#pulsewidth 
tau = 100e-15
#lattice constant MoSe2
a0 = 3.3e-10
#hopping constant in J
t_hopping = 1.19 * e
#amplitude A
A_0 =0.01 * e
#number of time steps
t_steps = 100000
#time step size
dt= 0.05e-15
n_k = 100 #Grid size of the k Grid

E_gap = 2 # bandgap in meV


n_st = 5 #number of states that need to be considered



P = np.zeros( 2*n_st)
N = np.zeros( 2*n_st*n_k)


m_e = 0.6
m_h = 0.7
M_ex = m_e+m_h #exciton mass


m_alpha = m_e/M_ex 
m_beta = m_h/M_ex

# Phonon mode frequencies order: TA, LA, TO,LO, A_1 in units of meV
# Convert to Joules
omega_phonon_meV_array = np.asarray( [0,0,36.1,36.6,30.3])
omega_phonon_J_array = omega_phonon_meV_array * e * 1e-3

def omega_phonon_func(q_mag, mode_index, v_s_val, omega_phonon_J_vals): #return phonon frequency in Joules
    """
    Returns phonon frequency in Joules.
    q_mag: magnitude of phonon momentum
    mode_index: index of the phonon mode (0:TA, 1:LA, 2:TO, 3:LO, 4:A1)
    v_s_val: speed of sound
    omega_phonon_J_vals: Array of optical phonon frequencies in Joules
    """
    if mode_index < 2: # Acoustic modes (TA, LA)
        return v_s_val * q_mag * hbar # E = hbar * omega = hbar * v_s * q
    else: # Optical modes (TO, LO, A1)
        return omega_phonon_J_vals[mode_index]

def k_wave_interpolation_3d(state_3d, kx_arr, ky_arr, kR_arr, k_new_vec):
    """
    Interpolates a 3D k-space state at a new k-vector.
    """
    interpolation = RegularGridInterpolator((kx_arr, ky_arr, kR_arr), state_3d, bounds_error=False, fill_value=0)
    return interpolation(k_new_vec)

def n_phonon_bose_einstein(omega_ph_J, temperature_K):
    """ Bose-Einstein distribution for phonons. """
    if omega_ph_J <= 0:
        return 1e10  # IR divergence handling for acoustic phonons
    return 1.0 / (np.exp(omega_ph_J / (1.380649e-23 * temperature_K)) - 1.0)


def overlaps( psi_mu_k, psi_nu_k, q_vec, dkcom, dkx, dky):

    i_com = q_vec[0]/dkcom
    i_x = alpha*q_vec[0]/dkx
    i_y = beta*q_vec[1]/dky

    q_vec_indices = np.asarray([i_x, i_y, i_com])

    real_part = shift(wave_func.real, shift=q_vec_indices, mode='wrap')
    imag_part = shift(wave_func.imag, shift=q_vec_indices, mode='wrap')
    psi_shifted = real_part + 1j * imag_part
    
    overlap = np.sum(np.conj(wave_func) * psi_shifted) *dkcom* dkx* dky
    return overlap




def G_lambda_exciton_phonon(state_mu_k, state_nu_k, q_vec, mode_index, kx_arr, ky_arr, kR_arr, 
                             m_alpha, m_beta, D_e_ac_J, D_e_op_J_per_m, D_h_ac_J, D_h_op_J_per_m, 
                             M_cell, v_s_val, omega_phonon_J_vals):
    """
    Calculates the exciton-phonon matrix element G_{mu,nu}(q).
    G = g_e * <mu|exp(i beta q r)|nu> - g_h * <mu|exp(-i alpha q r)|nu>
    """
    # Determine coupling strengths g_e and g_h
    if mode_index < 2: # Acoustic
        q_mag = np.linalg.norm(q_vec)
        if q_mag == 0: return 0
        factor = np.sqrt(hbar * q_mag / (2 * M_cell * v_s_val))
        g_e = D_e_ac_J * factor * q_mag
        g_h = D_h_ac_J * factor * q_mag 
    else: # Optical
        omega_val = omega_phonon_J_vals[mode_index]
        factor = np.sqrt(hbar / (2 * M_cell * omega_val))
        g_e = D_e_op_J_per_m * factor
        g_h = D_h_op_J_per_m * factor

    # Compute form factors (overlap integrals)
    # This requires interpolating the nu state at shifted k-points
    # For efficiency in Python, this is simplified; usually this is vectorized.
    dk_vol = (kx_arr[1]-kx_arr[0]) * (ky_arr[1]-ky_arr[0]) * (kR_arr[1]-kR_arr[0])
    
    psi_nu_alpha = k_wave_interpolation_3d( state_nu_k, kx_arr, ky_arr, kR_arr, q_vec)
    psi_nu_beta = k_wave_interpolation_3d( state_nu_k, kx_arr, ky_arr, kR_arr, q_vec)
    # Approximate overlap by shifting the grid (simple version)
    # In a full simulation, use k_wave_interpolation_3d for state_nu_k(k + shift)
    overlap_e = np.sum(np.conj(state_mu_k) * ) * dk_vol # Placeholder for shift
    overlap_h = overlap_e # Placeholder for shift

    return g_e * overlap_e - g_h * overlap_h

def calculate_scattering_rate(mu, nu, q_vec, mode_index, kx_arr, ky_arr, kR_arr, m_alpha, m_beta,
                              D_e_ac_J, D_e_op_J_per_m, D_h_ac_J, D_h_op_J_per_m, M_cell, v_s_val,
                              omega_phonon_J_vals, exciton_energies_J, k_state_all, 
                              temperature_K, energy_tolerance_J):
    
    state_mu_k = k_state_all[:,:,:,mu]
    state_nu_k = k_state_all[:,:,:,nu]

    G_val = G_lambda_exciton_phonon(state_mu_k, state_nu_k, q_vec, mode_index, kx_arr, ky_arr, kR_arr,
                                    m_alpha, m_beta, D_e_ac_J, D_e_op_J_per_m, D_h_ac_J, D_h_op_J_per_m,
                                    M_cell, v_s_val, omega_phonon_J_vals)
    
    omega_ph = omega_phonon_func(np.linalg.norm(q_vec), mode_index, v_s_val, omega_phonon_J_vals)
    n_ph = n_phonon_bose_einstein(omega_ph, temperature_K)
    
    rate = 0.0
    # Energy conservation using a narrow Gaussian/Lorentzian delta approximation
    def delta_approx(dE):
        return np.exp(-dE**2 / (2 * energy_tolerance_J**2)) / (np.sqrt(2 * np.pi) * energy_tolerance_J)

    # Emission
    dE_em = exciton_energies_J[nu] - exciton_energies_J[mu] - omega_ph
    rate += (2 * np.pi / hbar) * np.abs(G_val)**2 * (1 + n_ph) * delta_approx(dE_em)
    
    # Absorption
    dE_abs = exciton_energies_J[nu] - exciton_energies_J[mu] + omega_ph
    rate += (2 * np.pi / hbar) * np.abs(G_val)**2 * n_ph * delta_approx(dE_abs)
    
    return rate

def dN_dt(N_vec, scattering_matrix):
    """
    The master equation for population relaxation.
    scattering_matrix[mu, nu] is the transition rate W_{mu, nu} from nu to mu.
    """
    # Gain term: sum_nu W_mu_nu * N_nu
    gain = np.dot(scattering_matrix, N_vec)
    # Loss term: sum_nu W_nu_mu * N_mu
    loss = N_vec * np.sum(scattering_matrix, axis=0)
    return gain - loss







def transform(psi , dx=0.1e-9 , dy=0.1e-9 , dR=2e-9 ):

    Nx,Ny,Nz = psi.shape
    psi_k = np.fft.fftn(psi)
    psi_k = np.fft.fftshift(psi_k)

    # Normalization (physics convention)
    volume_element = dx * dy * dR
    psi_k *= np.sqrt(volume_element) / (2*np.pi)**(3/2)

    # k-space axes
    kx = 2*np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, d=dx))
    ky = 2*np.pi * np.fft.fftshift(np.fft.fftfreq(Ny, d=dy))
    kR = 2*np.pi * np.fft.fftshift(np.fft.fftfreq(Nz, d=dR))

    return psi_k, kx, ky, kR


#load in the relevant energy and state data from simulations
en_raw = np.load('energy.npy') # in eV
st_raw = np.load('state.npy')  # shape (100, 100, 100, num_states)

num_exciton_states = len(en_raw)
nx, ny, nz, _ = st_raw.shape

# Real space parameters from boundaries:
# x: -5 to 5 nm (10nm), y: -5 to 5 nm (10nm), com_x: -100 to 100 nm (200nm)
dx = 10e-9 / nx
dy = 10e-9 / ny
dR = 200e-9 / nz

# Convert energies: add gap and transform to Joules
E_gap_J = E_gap * e * 1e-3
e_filter = (en_raw * e) + E_gap_J

# define pulse frequency as resonant frequency of unconfined exciton (usually the lowest state)
omega_0 = e_filter[0] / hbar

print(f"Loaded {num_exciton_states} states. Ground state energy: {e_filter[0]/e:.4f} eV")

# calculate relative oscillator strength 
osc = np.trapz(st_raw[nx//2, ny//2, :, :], axis=0)

print(f"Resonant frequency: {omega_0 / (2 * np.pi) * 1e-12:.2f} THz")

# Transform states to k-space
k_state = np.zeros([nx, ny, nz, num_exciton_states], dtype=complex)

for i in range(num_exciton_states):
    # Perform FFT
    psi_k, kx, ky, kR = transform(st_raw[:, :, :, i], dx=dx, dy=dy, dR=dR)
    
    # Normalize in k-space: sum(|psi|^2 * dV_k) = 1
    dkx = kx[1] - kx[0]
    dky = ky[1] - ky[0]
    dkR = kR[1] - kR[0]
    
    norm = np.sqrt(np.sum(np.abs(psi_k)**2) * dkx * dky * dkR)
    if norm > 0:
        k_state[:, :, :, i] = psi_k / norm
    
    if i % 5 == 0:
        print(f"Transformed state {i}/{num_exciton_states}")

k_max_light = omega_0/c # This is k_max for light, not phonon momentum



print( [i for i in kR if np.abs(i)< k_max_light], kR[50])
print(k_max_light/omega_0, omega_0*hbar/e)

e_phonon_D_acoustic = 3.4   #deformtion constants for optical phonons in ev/m sonst ev 
e_phonon_D_optical = 5.2e10 

h_phonon_D_acoustic = 2.8 # deformation potential acoustic in eV holes
h_phonon_D_optical = 4.9e10 

v_s = 4.3e3 #speed of sound in MoSe2 in m\s

# M_cell is defined in coupling.py, adding it here for self-containment
M_cell = 4.215e-25 #cell density in kg/m^2

# Convert deformation potentials to Joules or J/m
# Assuming D_e_ac, D_h_ac are in eV, D_e_op, D_h_op are in eV/m
D_e_ac_J = e_phonon_D_acoustic * e
D_e_op_J_per_m = e_phonon_D_optical * e
D_h_ac_J = h_phonon_D_acoustic * e
D_h_op_J_per_m = h_phonon_D_optical * e

# Define phonon momentum grid (using kx, ky, kR for now)
qx_arr = kx
qy_arr = ky
qR_arr = kR

# Define phonon modes (indices from 0 to 4)
phonon_mode_indices = range(len(omega_phonon_J_array))

# Temperature for Bose-Einstein distribution
temperature_K = 300 # Kelvin

# Energy tolerance for delta function approximation
energy_tolerance_J = 1e-6 * e # 1 micro-eV in Joules

print("Calculating scattering rates matrix...")
scattering_rates_matrix = np.zeros((num_exciton_states, num_exciton_states))

# This loop will be very computationally expensive.
# For a quick test, consider a smaller subset of states or q-points.
for mu in range(num_exciton_states):
    for nu in range(num_exciton_states):
        if mu == nu:
            continue # No self-scattering in this formulation
        
        total_rate_nu_to_mu = 0.0
        
        # Sum over phonon modes
        for mode_idx in phonon_mode_indices:
            # Sum/integrate over phonon momentum q
            for i_qx, qx in enumerate(qx_arr):
                for i_qy, qy in enumerate(qy_arr):
                    for i_qR, qR in enumerate(qR_arr):
                        q_vec = np.array([qx, qy, qR])
                        
                        rate = calculate_scattering_rate(mu, nu, q_vec, mode_idx, kx, ky, kR,
                                                         m_alpha, m_beta, D_e_ac_J, D_e_op_J_per_m,
                                                         D_h_ac_J, D_h_op_J_per_m, M_cell, v_s,
                                                         omega_phonon_J_array, e_filter, k_state,
                                                         temperature_K, energy_tolerance_J)
                        
                        # Multiply by volume element in q-space for the integral
                        dqx = qx_arr[1]-qx_arr[0]
                        dqy = qy_arr[1]-qy_arr[0]
                        dqR = qR_arr[1]-qR_arr[0]
                        dq_volume = dqx * dqy * dqR
                        total_rate_nu_to_mu += rate * dq_volume

        scattering_rates_matrix[mu, nu] = total_rate_nu_to_mu
        print(f"\rCalculated W[{mu},{nu}]", end="")
print("\nScattering rates matrix calculated.")


dk = kx[1]-kx[0]
dR = kR[1]-kR[0]
#function that gives the the time step functions dP
for j in range(min(6, num_exciton_states)):
    print( np.abs(a0*t_hopping * e/hbar* np.sum(k_state[:,:,50,j]) *dk**2))

print(dk,dR)

def light_coupling( e_0, t, phi):
    return e/hbar * A_0 * np.exp( -(t-t_0)**2/(2*tau**2) ) * np.cos(omega_0 * t) * a0 *t_hopping *np.sum( phi[:,:,50] ) * dk *dk 



# Initialize N_0
# Let's start with all population in the highest energy state
N_initial = np.zeros(num_exciton_states)
N_initial[-1] = 1.0 

# Time evolution
N_history = np.zeros((t_steps, num_exciton_states))
N_history[0] = N_initial

print("Starting time evolution...")
for i in range(t_steps - 1):
    dN_array = dN_dt(N_history[i], scattering_rates_matrix)
    N_history[i+1] = N_history[i] + dt * dN_array
    
    # Ensure populations remain non-negative
    N_history[i+1][N_history[i+1] < 0] = 0
    
    # Re-normalize if desired, or let it decay if there are other channels.
    # For pure scattering, the total population should be conserved.
    # If there are other decay channels (e.g., radiative), then total population will decrease.
    # For now, let's re-normalize to keep total population at 1, assuming only scattering.
    N_history[i+1] /= np.sum(N_history[i+1])
    
    print(f"\rProcessing time step: {i+1}/{t_steps}", end="")

print("\nTime evolution complete.")

# Plotting
plt.figure()
for j in range(num_exciton_states):
    plt.plot(np.arange(t_steps) * dt, N_history[:, j], label=f'State {j}')
plt.xlabel("Time (s)")
plt.ylabel("Exciton Population")
plt.title("Exciton Relaxation Dynamics (Incoherent)")
plt.legend()
plt.grid(True)
plt.show()
