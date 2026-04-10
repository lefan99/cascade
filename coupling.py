import numpy as np
import scipy 
from scipy.constants import hbar




v_s = 4.3e3 # sound velocity in ,m/s

D_e_ac = 3.4 # deformation potential acoustic in eV electrons
D_e_op = 5.2e10 # deformation potential optical in eV/m electrons

D_h_ac = 2.8 # deformation potential acoustic in eV holes
D_h_op = 4.9e10 # deformation potential optical in eV/m holes

M_cell = 4.42e-6 #cell density in kg/m^2


def g_e_ac( k): #el-ph coupling acoustic

    return D_e_ac * k *  np.sqrt( hbar * k / ( 2 * M_cell * v_s))


def g_h_ac( k): #h-ph coupling acosutic 

    return D_h_ac * k * np.sqrt( hbar * k / ( 2 * M_cell * v_s))

def g_e_op( omega ):  #e-ph coupling optical

    return D_e_op * np.sqrt( hbar/ ( 2* M_cell * omega))


def g_h_op( omega ):  #h-ph coupling optical

    return D_h_op * np.sqrt( hbar/ ( 2* M_cell * omega))



def interp(state, k_grid, k_value):



def G_lambda( state1, state2, kx_grid, ky_grid, kcom_grid, lam): #exciton phonon coupling

    G = 0 
    
    for i, kx in enumerate(kx_grid):

        for j, ky in enumerate(ky_grid):

                for k,kcom in enumerate(kcom_grid):

                    if lam == "ac":

                        G += np.conjugate(state1[i,j,k]) * 


                    if lam == "op":
        
        
    return G
