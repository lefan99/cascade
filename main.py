import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.constants import e, m_e, c, hbar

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

E_gap = 2 #bandgap in meV


n_st = 5 #number of states that need to be considered



P = np.zeros( 2*n_st)
N = np.zeros( 2*n_st*n_k)


m_e = 0.6
m_h = 0.7
M_ex = m_e+m_h #exciton mass


m_alpha = m_e/M_ex 
m_beta = m_h/M_ex

def omega_phonon( Q , mode ): #return phonon frequency 

    index = int(mode/2)

    frequencies = [36.1, 36.6, 30.3]

    if 


    


def k_wave_interpolation( state, k_new, k_arr ):

    interpolation = RegularGridInterpolator((k_arr,k_arr), state)
    return interpolation(k_new)



def G_lambda(mu,nu, mode, q, g_e , g_h, k_arr, a = m_alpha , b = m_beta):

    G = 0 

    kx_arr, ky_arr = np.meshgrid( k_arr, k_arr)


    for i,kx in enumerate(kx_arr):
        for j, ky in enumerate(ky_arr):
            k = np.asarray( [kx,ky] )
            G += np.conjugate(state1[i,j]) * ( k_wave_interpolation( state2, k+b*q) *  g_e - k_wave_interpolation( state2, k-a*q) *g_h)

    return G

def Gamma( mu , nu, Q1, Q2 , states, modes):

    gamma = 0 

    for mode in modes:

        G += 2* np.pi /h_bar * np.abs(G_lambda(mu,nu, mode, Q1-Q2))**2 * (1+n_phonon(mode, Q1-Q2)) * delta(energy[nu] - energy[mu] + h_bar*omega_phonon(Q1-Q2, mode))
        G += 2* np.pi /h_bar * np.abs(G_lambda(mu,nu, mode, Q1-Q2))**2 * n_phonon(mode, Q1-Q2) * delta(energy[nu] - energy[mu] - h_bar*omega_phonon(Q1-Q2, mode))









def dP(P , E, Gamma):

    dP_array = np.zeros( P.shape)
    for i in range(P.shape):
        dP_array[i] = ( 1j/hbar * E[i] -  Gamma[i]) 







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
en = np.load('energy.npy')
st = np.load('state.npy')



en = en + E_gap
en *= e #transform to J 

#define pulse frequency as resonant frequency of unconfined exciton
omega_0 = en[-1]/hbar

print(en) 


#calculate relative oscillator strength 
osc = np.trapz( st[50,50,:,:] , axis=0)
#osc = osc/np.max(osc)

print(omega_0 /2/np.pi * 1e-15)
 #def states in k space


k_state = np.zeros([100,100,100,19] , dtype=complex)
e_filter = np.zeros(19)

for i in range(-1,n_st):

    psi, kx,ky,kR = transform( st[:,:,:,i])
    psi_R = np.trapz( np.abs(psi)**2 , kx , axis=0)
    psi_R = np.trapz(  psi_R, ky , axis=0)
    norm =np.trapz(psi_R, kR, axis=0)
    print(i, norm)
    if i < 0:
        k_state[:,:,:,n_st] = psi/norm
        e_filter[n_st] = en[-1]
    else:
        k_state[:,:,:,i] = psi/norm
        e_filter[i] = en[i]


k_max = omega_0/c



print( [i for i in kR if np.abs(i)< k_max], kR[50])
print(k_max/omega_0, omega_0*hbar/e)


e_phonon_D_acoustic = 3.4   #deformtion constants for optical phonons in ev/m sonst ev 
e_phonon_D_optical = 5.2e10 

h_phonon_D_acoustic = 2.8
h_phonon_D_optical = 4.9e10 

v_s = 4.1e3 #speed of sound in MoSe2 in m\s

omega_phonon = np.asarray( [0,0,36.1,36.6,30.3]) # Phonon mode frequencies order: TA, LA, TO,LO, A_1 in units of meV




    

dk = kx[1]-kx[0]
dR = kR[1]-kR[0]
#function that gives the the time step functions dP
for j in range(6):
    print( np.abs(a0*t_hopping * e/hbar* np.sum(k_state[:,:,50,j]) *dk**2))

print(dk,dR)

def light_coupling( e_0, t, phi):
    return e/hbar * A_0 * np.exp( -(t-t_0)**2/(2*tau**2) ) * np.cos(omega_0 * t) * a0 *t_hopping *np.sum( phi[:,:,50] ) * dk *dk 


def dN(P):

    return np.abs(P)**2


P = np.zeros([t_steps, n_st+1], dtype = complex)
N = np.zeros([t_steps, n_st+1])

L = np.zeros([t_steps, n_st+1])








for i in range(t_steps-1):

    for j in range(n_st+1):

        P[i+1,j] = P[i,j] + dt * dP(P[i,j] , e_filter[j] , i*dt , k_state[:,:,:,j])
        N[i+1,j] = np.abs(P[i,j])**2
        print(f"\rProcessing step: {i+1}", end="")

for i in range(n_st+1):

    plt.plot(np.abs(N[:,j]))

plt.show()








