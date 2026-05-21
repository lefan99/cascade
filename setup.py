import numpy as np 
import matplotlib.pyplot as plt
import prep
import sys

n_st = 6

debug_mode = "-debug" in sys.argv

st = np.load('state.npy')
en = np.load('energy.npy')


st = st[:,:,:,:n_st]
en = en[:n_st]


x = np.linspace(-5e-9, 5e-9, 100)
com = np.linspace( -100e-9, 100e-9, 100) 

dx = x[1]-x[0]
dcom = com[1] - com[0]







st_k = np.zeros( st.shape, dtype=complex)

for i in range( n_st ):

    if debug_mode:
        # Verify real-space normalization
        r_norm = prep.check_norm(st[:,:,:,i], dx, dx, dcom)
        print(f"State {i} Real Space Norm: {r_norm:.6f}")

    psi_k, krel, __, kcom = prep.transform_to_k_space( st[:,:,:,i] , dx, dx, dcom)
    st_k[:,:,:,i] = psi_k
    
    if debug_mode:
        # Verify k-space normalization consistency
        dkc = kcom[1] - kcom[0]
        dkr = krel[1] - krel[0]
        k_norm = prep.check_norm(psi_k, dkr, dkr, dkc)
        print(f"State {i} K-Space Norm:    {k_norm:.6f}")

dkcom = kcom[1] - kcom[0] 
dkrel = krel[1] - krel[0]




if debug_mode:
    print("Plotting integrated k-space density...")
    integral = np.trapz( np.abs(st_k)**2, krel, axis =0)
    integral = np.trapz( integral, krel, axis =0)


    for i in range( st.shape[-1] ):
        plt.plot(kcom, integral[:,i], label=f"State {i}")
    plt.yscale('log')
    plt.legend()
    plt.show()
    

    q0 = [kcom[40], kcom[40]]
    ol, shifted = prep.overlaps( st_k[:,:,:,0], st_k[:,:,:,0], q0, prep.alpha_e, dkcom, dkrel, dkrel)
    integral = np.trapz( np.abs( shifted)**2, krel, axis =0)
    integral = np.trapz( integral, krel, axis =0)

    plt.plot( kcom , integral)
    plt.show()
    print(ol)



n_q = 100


overlap_e = np.zeros( [n_st, n_st, n_q, n_q] , dtype = complex ) 
overlap_h = np.zeros( [n_st, n_st, n_q, n_q] , dtype = complex ) 



calc_id = int(sys.argv[1])


n_i = calc_id // 6
n_j = calc_id % 6

print("start set up")


for i in range( n_q ):
    for j in range( n_q ):
        q = [kcom[i], kcom[j]]
        ol_e , _ = prep.overlaps( st_k[:,:,:,n_i] , st_k[:,:,:, n_j], q, prep.alpha_e, dkcom, dkrel, dkrel)
        ol_h , _ = prep.overlaps( st_k[:,:,:,n_i] , st_k[:,:,:, n_j], q, prep.alpha_h, dkcom, dkrel, dkrel)

        overlap_e[n_i, n_j, i, j] = ol_e
        overlap_h[n_i, n_j, i, j] = ol_h

        if debug_mode:
            print( q, ol_e, ol_h) 



path_h = f'/hpcwork/kk472919/cascade/overlap_h/{calc_id}.npy'
path_e = f'/hpcwork/kk472919/cascade/overlap_e/{calc_id}.npy'

print("\nOverlap calculation complete.")
np.save( path_h , overlap_h ) 
np.save( path_e , overlap_e ) 
print('done!')
