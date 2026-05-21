import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.constants import e, m_e, c, hbar
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import shift


alpha_e = 0.7/1.3
alpha_h = 0.6/1.3


def load():
    state = np.load('state.npy')
    energy = np.load('energy.npy')
    return energy,state

def check_norm(psi, d1, d2, d3):
    """
    Calculates the norm of a 3D wavefunction: integral |psi|^2 dV.
    """
    return np.sum(np.abs(psi)**2) * d1 * d2 * d3

def overlaps( psi_mu_k, psi_nu_k, q_vec, alpha, dkcom, dkx, dky):

    i_com = q_vec[0]/dkcom
    i_x = alpha*q_vec[0]/dkx
    i_y = alpha*q_vec[1]/dky

    q_vec_indices = np.asarray([i_x, i_y, i_com])

    real_part = shift(psi_nu_k.real, shift=q_vec_indices, mode='wrap')
    imag_part = shift(psi_nu_k.imag, shift=q_vec_indices, mode='wrap')
    psi_shifted = real_part + 1j * imag_part
    
    overlap = np.sum(np.conj(psi_mu_k) * psi_shifted) *dkcom* dkx* dky
    return overlap, psi_shifted





def transform_to_k_space(psi_r, dx, dy, dz):
    """
    Transforms a 3D wavefunction from real space to k-space.
    
    Parameters:
    - psi_r: 3D numpy array (complex) representing the wavefunction.
    - dx, dy, dz: Grid spacing in the x, y, and z dimensions.
    
    Returns:
    - psi_k: The wavefunction in k-space.
    - kx, ky, kz: 1D arrays representing the k-vectors.
    """
    
    # 1. Perform the 3D Fast Fourier Transform
    # We use fftshift to move the zero-frequency component to the center
    psi_k = np.fft.fftshift(np.fft.fftn(psi_r))
    
    # 2. Normalize the transformation
    # To maintain the physical scaling: psi_k = psi_r * exp(-i k r) dr
    volume_element = dx * dy * dz
    psi_k *= volume_element / (2 * np.pi)**(1.5)
    
    # 3. Generate the k-axes
    nx, ny, nz = psi_r.shape
    
    kx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx)) * 2 * np.pi
    ky = np.fft.fftshift(np.fft.fftfreq(ny, d=dy)) * 2 * np.pi
    kz = np.fft.fftshift(np.fft.fftfreq(nz, d=dz)) * 2 * np.pi
    
    return psi_k, kx, ky, kz
