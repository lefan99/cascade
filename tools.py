import paths
import numpy as np
import os 
from scipy.constants import e, epsilon_0, hbar
from scipy.linalg import expm
import parameters as para

a = 3.31 *1e-10
t = 1.19 
E_g = 2
hbar_ev = 4.135e-15
epsilon = 4.4



def load( f_x):
    if os.path.exists(paths.slepc_dir+'statesData/V_0={}.npy'.format(f_x)):
        states   = np.load(paths.slepc_dir + 'statesData/V_0={}.npy'.format(f_x))
        energies = np.load(paths.slepc_dir + 'energiesData_sorted/V_0={}.npy'.format(f_x))

    else: 
        print("Warning files not found!!!")
        print(" file paths :    " , paths.slepc_dir+'statesData/V_0={}.npy'.format(f_x))
    return energies, states





def hopping(phi_m, phi_n, rel = np.linspace(-para.x_width, para.x_width , para.m , endpoint = True) , com = np.linspace(-para.com_width , para.com_width , para.o, endpoint=True)):
    """
    phi_m, phi_n: 3D numpy arrays
    L: Physical length of the box in the x-dimension
    dx: Grid spacing (used for normalization/volume element)
    """
    # We use fftn for 3D and fftshift to center the frequencies
    phi_n_k = np.fft.fftn(phi_n)
    
    dx = com[1]-com[0]
    # 2. Define the k-vector for the x-axis
    nx = phi_n.shape[2]
    # k_x frequencies (2*pi * frequency)
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    
    # 3. Create the operator |k_x| 
    # We need to broadcast this to the 3D shape (nx, ny, nz)
    # np.newaxis helps match the dimensions
    V_kx = np.abs(kx)[:, np.newaxis, np.newaxis]
    
    # 4. Apply the operator in k-space
    # V_phi_n_k represents V applied to phi_n in the k-basis
    V_phi_n_k = V_kx * phi_n_k
    
    # 5. Transform back to real space
    V_phi_n_r = np.fft.ifftn(V_phi_n_k)
    
    # 6. Inner product: <phi_m | V | phi_n>
    # We multiply by dx**3 (the volume element dV)
    # Use np.conj for the bra <phi_m|
    matrix_element = np.trapz( np.conj(phi_m) * V_phi_n_r , rel, axis=0)
    matrix_element = np.trapz( matrix_element , rel, axis=0)
    matrix_element = np.trapz( matrix_element , com, axis=0)

    return matrix_element

def V_nn(state1, state2 , rel = np.linspace(-para.x_width, para.x_width , para.m , endpoint = True) , com = np.linspace(-para.com_width , para.com_width , para.o, endpoint=True)):

    int_states_1 = np.trapz( state1 , rel , axis = 0 ) 
    int_states_1 = np.trapz( int_states_1, rel , axis = 0) 
    psi_K_1  = np.fft.fft(int_states_1)
    psi_K_1 = np.fft.fftshift(psi_K_1)
    
    int_states_2 = np.trapz( state2 , rel , axis = 0 ) 
    int_states_2 = np.trapz( int_states_2, rel , axis = 0) 
    psi_K_2  = np.fft.fft(int_states_2)
    psi_K_2 = np.fft.fftshift(psi_K_2)

    dR = com[1]-com[0]
    K = np.fft.fftshift(np.fft.fftfreq(len(com) , d=dR)) * 2 * np.pi

    integrand = np.conjugate(psi_K_1) * np.abs(K) * psi_K_2
    integral = np.trapz( integrand, K)
    return integral



def get_osc(state,com = np.linspace(-para.com_width , para.com_width , para.o, endpoint=True)):
    
    dim = state.shape
    integral = np.trapz( state[ int(dim[0]/2) , int(dim[1]/2) ,:,:] , com, axis=0) 
    return integral

    



def build_matrix( energies , states ):
    
    pre = complex((a*t*e/E_g) **2  * 2 * np.pi / (epsilon*epsilon_0))
    n = len(energies)

    H = np.zeros( [2*n,2*n], dtype=complex)

    E = np.kron( np.diag(energies) * e , np.eye(2) ) 

    for i in range(n):
        for j in range(n):

            idx_i = 2*i+1
            idx_j = 2*j+1
            #print('K diff' , V_nn(states[:,:,:,i] , states[:,:,:,j]) , hopping(states[:,:,:,i].astype(complex) , states[:,:,:,j].astype(complex)))
            if i==j:
                
                print('K diff' , V_nn(states[:,:,:,i] , states[:,:,:,j]) , hopping(states[:,:,:,i].astype(complex) , states[:,:,:,j].astype(complex)))
                H[idx_i , 2* i] = pre * hopping(states[:,:,:,i] , states[:,:,:,i]) * get_osc(states[:,:,:,i]) * get_osc(states[:,:,:,i]) 
                H[2*i , idx_i] = pre * hopping(states[:,:,:,i] , states[:,:,:,i]) * get_osc(states[:,:,:,i]) * get_osc(states[:,:,:,i])


            else:
            
                H[idx_i,idx_j] = pre * hopping(states[:,:,:,i] , states[:,:,:,j]) * get_osc(states[:,:,:,i]) *get_osc(states[:,:,:,j])


    return H + E 




def build_H_int(energies, states, t_0,  t, tau , omega, gap  , d_cv ,E_0, osc_0 = 0.9e-9):

    vacuum_state = np.append( [0] , energies +gap)
    H_0 = np.diag( vacuum_state ) 

    dim = len(vacuum_state)
    H_int = np.zeros( [dim,dim])

    E = E_0 * np.exp(-(t_0-t)**2 / (2*tau)**2) * np.cos( omega * t)


    for i in range(1,dim):

        osc = get_osc( states)**2

        osc = osc / np.max(osc)


        H_int[0,i] = -d_cv * osc[i-1] * E /osc_0
        H_int[i,0] = -d_cv * osc[i-1] * E / osc_0

    return H_0 + H_int 








def time_step( H , state_0 , dt ):

    H_real = H*dt/hbar_ev

    state_out = np.matmul(expm(-1j * H_real.astype(complex)) , state_0 )

    return state_out




def fourrier( psi , rel = np.linspace(-para.x_width, para.x_width, para.m , endpoint=True) , com = np.linspace(-para.com_width, para.com_width, para.o, endpoint = True)):

    Nx, Ny, Ncom = psi.shape
    psi_k = np.fft.fftn(psi_k)
    psi_k = np.fft.fftshift(psi_k)

    drel = rel[1]-rel[0]
    dcom = com[1]-com[0]
    
    volume = drel**2 * dcom
    psi_k *= np.sqrt(volume)/(2*np.pi)**(3/2)


    krel = 2*np.pi *np.fft.fftshift(np.fft.fftfreq(Nx, d=drel))
    kcom = 2*np.pi *np.fft.fftshift(np.fft.fftfreq(Ncom, d=dcom))

    return psi_k , krel, kcom



#calculate |phi(P_x)| according to PRB 98 115427 eq. 10 

def phi_Px( state, Px, com = np.linspace(-para.com_width, para.com_width , para.o) , L_x = 2*para.com_width):

    result = 0
    dcom = com[1]-com[0]


    for i, x in enumerate(com):

        result += state[50,50,i] *np.exp(1j*Px*x) *dcom
    return np.abs(1/np.sqrt(L_x) * result)**2 1e10



#calculate coupling J of eq 10 

def intervalley_coupling( state, k_com):

    #def lattice constant a hopping element t and band gap ( mose2)

    a= 3.39e-10 
    t= 1.19
    Eg = 2

    sum_px = 0 
    dk = k_com[1]-k_com[0]

    for i, k in enumerate(k_com):
        sum_px += np.abs(k) * phi_Px(state, k)


    return (a*t/Eg)**2 * e**2 *2 *np.pi / (epsilon_0 * 4.74) /e *sum_px












