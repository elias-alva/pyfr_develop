import numpy as np
import os
from scipy.interpolate import RegularGridInterpolator
import CLCD13x6 as C13x6


# def clcd13x6(alphas,NRe):
#     # --- Cargar grilla ---
#     npz_file = os.path.join(os.path.dirname(__file__), 'polarCLCD.npz')
#     # npz_file = "polarCLCD.npz"
#     meshfile = np.load(npz_file)

#     Re = meshfile["Re"]
#     alpha = meshfile["alpha"]
#     data = meshfile["data"]
#     CL_grid = data[0, :, :]
#     CD_grid = data[1, :, :]

#     interp_CL = RegularGridInterpolator((Re, alpha), CL_grid, bounds_error=False, fill_value=None)
#     interp_CD = RegularGridInterpolator((Re, alpha), CD_grid, bounds_error=False, fill_value=None)


#     points = np.array([[r, a] for r, a in zip(NRe, alphas)])

#     CL_interp = interp_CL(points)
#     CD_interp = interp_CD(points)

#     # --- Reshape para ver como matriz (Re x alpha) ---
#     # CL_interp = CL_interp.reshape(len(NRe), len(alphas))
#     # CD_interp = CD_interp.reshape(len(NRe), len(alphas))

#     return CL_interp, CD_interp

## input
a = 1
ap = 1
old_a = 0
old_ap = 0
error_tolerance = 1e-5
v0 = 10
rhoInf = 1.22
B = 2
mu = 1.8*10**(-5)
omega = 5000*2*np.pi/60
r = 6.5*2.54/100*0.75
theta = 12.436*np.pi/180
chord = 1.8734/100

sigma = chord*B/(2*np.pi*r)

n_iter = 1000

while np.abs(old_a - a) > error_tolerance or np.abs(ap - old_ap) > error_tolerance:
    # CL and CD data
    npz_file = os.path.join(os.path.dirname(__file__), 'polarCLCD.npz')
    # iteration
    old_a = a
    old_ap = ap
    phi = np.atan2((1+a)*v0,(1-ap)*omega*r)
    alfa = theta - phi
    print(alfa)
    Vrel = np.sqrt(((1+a)*v0)**2 + ((1-ap)*omega*r)**2)
    Re = Vrel*rhoInf*chord/mu
    #print(Re)

    Cl, Cd = C13x6.clcd13x6(alfa*180/np.pi,Re)
    #print(Cl,Cd)

    Cn = Cl*np.cos(phi) - Cd*np.sin(phi)
    Ct = Cl*np.sin(phi) - Cd*np.cos(phi)

    a = 1/(4*np.sin(phi)**2/(Cn*sigma)-1)
    ap = 1/(4/(sigma*Ct)*np.sin(phi)*np.cos(phi)+1)
    print("The new a =", np.array2string(a, precision=16))
    print("The new ap =", np.array2string(ap, precision=16))