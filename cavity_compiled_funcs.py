import numpy as np
import math
import copy
import os.path
from os import path
import re
from numba import njit, prange
import time

@njit(cache=True)
def compute_time_step(dtmin, vel2ref, rmu, rho, dx, dy, cfl, rkappa, imax, jmax, u, dt):

    # Uses global variable(s): one, two, four, half, fourth
    # Uses global variable(s): vel2ref, rmu, rho, dx, dy, cfl, rkappa, imax, jmax
    #Uses: u
    # To Modify: dt, dtmin

    # i                        # i index (x direction)
    # j                        # j index (y direction)

    # dtvisc       # Viscous time step stability criteria (constant over domain)
    # uvel2        # Local velocity squared
    # beta2        # Beta squared parameter for time derivative preconditioning
    # lambda_x     # Max absolute value eigenvalue in (x,t)
    # lambda_y     # Max absolute value eigenvalue in (y,t)
    # lambda_max   # Max absolute value eigenvalue (used in convective time step computation)
    # dtconv       # Local convective time step restriction

    # global four, half, fourth # what are these for?
    # global vel2ref, rmu, rho, dx, dy, cfl, rkappa, imax, jmax
    # global u, dt

    # !**************************************************************
    # !************ADD CODING HERE FOR INTRO CFD STUDENTS************
    # !**************************************************************
    
    # Semester Project Overview - Page 7-8 & 12
    # nu, dtvisc, lambda_x, lambda_y, dtconv, vel2ref (aka Vinf), delta_t[i,j] (use the one with cfl), dtmin (delta_t_max from psuedo code)
    
    # Section 6: Incompressible Flows - Page 11
    # beta2(Use 2D flow beta2), uvel2(Vinf in lecture)


    dtmin = 1.0e99
    
    nu = rmu/rho
    # assuming dtvisc is the same as deltd from notes since it has the viscous term in it. Could be wrong
    dtvisc = dx*dy/(4*nu) # Viscous time step stability criteria (constant over domain)

    uvel = u[1:-1,1:-1,1] # u velocity
    vvel = u[1:-1,1:-1,2] # v velocity
    uvel2 = uvel**2+vvel**2 # magnitude of local velocity squared

    beta2 = np.maximum(uvel2,rkappa*vel2ref) # beta squared parameter for for time derivative preconditioning

    lambda_x = 0.5*(np.abs(uvel)+np.sqrt(uvel**2+4*beta2)) # Max absolute value eigenvalue in (x,t)
    lambda_y = 0.5*(np.abs(vvel)+np.sqrt(vvel**2+4*beta2)) # Max absolute value eigenvalue in (y,t)

    lambda_max = np.maximum(lambda_x,lambda_y) # Max lambda (says max(lambda_x,lambda_x) in notes but I think it should be max(lambda_x,lambda_y)?)

    dtconv = min(dx,dy)/lambda_max # Local convective time step restriction

    dt[1:-1,1:-1] = cfl*np.minimum(dtconv,dtvisc) # Local time step (max allowable at i,j)
    dtmin = np.min(dt[1:-1,1:-1]) # Global time step (max allowable in domain)
    return dtmin

# ************************************************************************

@njit(cache=True)
def Compute_Artificial_Viscosity(imax, jmax, lim, rho, dx, dy, Cx, Cy, Cx2, Cy2, fsmall, vel2ref, rkappa, u, artviscx, artviscy):

    # Uses global variable(s): zero, one, two, four, six, half, fourth
    # Uses global variable(s): imax, jmax, lim, rho, dx, dy, Cx, Cy, Cx2, Cy2, fsmall, vel2ref, rkappa
    # Uses: u
    # To Modify: artviscx, artviscy

    # i                        # i index (x direction)
    # j                        # j index (y direction)

    # uvel2        # Local velocity squared
    # beta2        # Beta squared parameter for time derivative preconditioning
    # lambda_x     # Max absolute value e-value in (x,t)
    # lambda_y     # Max absolute value e-value in (y,t)
    # d4pdx4       # 4th derivative of pressure w.r.t. x
    # d4pdy4       # 4th derivative of pressure w.r.t. y
    # # d2pdx2       # 2nd derivative of pressure w.r.t. x [these are not used]
    # # d2pdy2       # 2nd derivative of pressure w.r.t. y [these are not used]
    # # pfunct1      # Temporary variable for 2nd derivative damping [these are
    # not used]
    # # pfunct2      # Temporary variable for 2nd derivative damping [these are
    # not used]

    # global two, four, six, half
    # global imax, jmax, lim, rho, dx, dy, Cx, Cy, Cx2, Cy2, fsmall, vel2ref, rkappa
    # global u
    # global artviscx, artviscy

    # !************************************************************** */
    # !************ADD CODING HERE FOR INTRO CFD STUDENTS************ */
    # !************************************************************** */

    # Section 6: Incompressible Flows - Pages 17-19
    # only second interior points included due to stencil. need modification near boundary
    # also some global variables are unused, but I think those are for the 2nd order FDE option and not required?

    # x-direction stencil
    uvel = u[1:-1,1:-1,1] # u velocity
    vvel = u[1:-1,1:-1,2] # v velocity
    uvel2 = uvel**2+vvel**2 # magnitude of local velocity squared

    beta2 = np.maximum(uvel2,rkappa*vel2ref) # beta squared parameter for for time derivative preconditioning

    
    # x-direction stencil
    lambda_x = 0.5*(np.abs(uvel)+np.sqrt(uvel**2+4*beta2)) # Max absolute value eigenvalue in (x,t)
    d4pdx4 = (u[4:,1:-1,0]-4*u[3:-1,1:-1,0]+6*u[2:-2,1:-1,0]-4*u[1:-3,1:-1,0]+u[0:-4,1:-1,0])/(dx**4) # 4th derivative of pressure w.r.t. x
    mueffx = -np.abs(lambda_x[1:-1,:])*Cx*dx**3/(beta2[1:-1,:])
    artviscx[2:-2,1:-1] = mueffx*d4pdx4

    # y-direction stencil
    lambda_y = 0.5*(np.abs(vvel)+np.sqrt(vvel**2+4*beta2)) # Max absolute value eigenvalue in (y,t)
    d4pdy4 = (u[1:-1,4:,0]-4*u[1:-1,3:-1,0]+6*u[1:-1,2:-2,0]-4*u[1:-1,1:-3,0]+u[1:-1,0:-4,0])/(dy**4) # 4th derivative of pressure w.r.t. y
    mueffy = -np.abs(lambda_y[:,1:-1])*Cy*dy**3/(beta2[:,1:-1])
    artviscy[1:-1,2:-2] = mueffy*d4pdy4

    # Near-boundary artificial viscosity (using linear ghost node extrapolation)
    # Left wall extrapolation
    d4pdx4_left = (u[3,1:-1,0]-4*u[2,1:-1,0]+5*u[1,1:-1,0]-2*u[0,1:-1,0])/(dx**4) # 4th derivative of pressure w.r.t. x at left wall
    mueffx_left = -np.abs(lambda_x[0,:])*Cx*dx**3/(beta2[0,:])
    artviscx[1,1:-1] = mueffx_left*d4pdx4_left
    # Right wall extrapolation
    d4pdx4_right = (u[-4,1:-1,0]-4*u[-3,1:-1,0]+5*u[-2,1:-1,0]-2*u[-1,1:-1,0])/(dx**4) # 4th derivative of pressure w.r.t. x at right wall
    mueffx_right = -np.abs(lambda_x[-1,:])*Cx*dx**3/(beta2[-1,:])
    artviscx[-2,1:-1] = mueffx_right*d4pdx4_right
    # Bottom wall extrapolation
    d4pdy4_bottom = (u[1:-1,3,0]-4*u[1:-1,2,0]+5*u[1:-1,1,0]-2*u[1:-1,0,0])/(dy**4) # 4th derivative of pressure w.r.t. y at bottom wall
    mueffy_bottom = -np.abs(lambda_y[:,0])*Cy*dy**3/(beta2[:,0])
    artviscy[1:-1,1] = mueffy_bottom*d4pdy4_bottom
    # Top wall extrapolation
    d4pdy4_top = (u[1:-1,-4,0]-4*u[1:-1,-3,0]+5*u[1:-1,-2,0]-2*u[1:-1,-1,0])/(dy**4) # 4th derivative of pressure w.r.t. y at top wall
    mueffy_top = -np.abs(lambda_y[:,-1])*Cy*dy**3/(beta2[:,-1])
    artviscy[1:-1,-2] = mueffy_top*d4pdy4_top

# ************************************************************************

@njit(cache=True)
def SGS_forward_sweep(imax, jmax, rho, rhoinv, dx, dy, rkappa, rmu, vel2ref, artviscx, artviscy, dt, s, u):

    # Uses global variable(s): two, three, six, half
    # Uses global variable(s): imax, imax, jmax, ipgorder, rho, rhoinv, dx, dy, rkappa, ...
    #                      xmax, xmin, ymax, ymin, rmu, vel2ref
    # Uses: artviscx, artviscy, dt, s
    # To Modify: u

    # i                        # i index (x direction)
    # j                        # j index (y direction)

    # dpdx         # First derivative of pressure w.r.t. x
    # dudx         # First derivative of x velocity w.r.t. x
    # dvdx         # First derivative of y velocity w.r.t. x
    # dpdy         # First derivative of pressure w.r.t. y
    # dudy         # First derivative of x velocity w.r.t. y
    # dvdy         # First derivative of y velocity w.r.t. y
    # d2udx2       # Second derivative of x velocity w.r.t. x
    # d2vdx2       # Second derivative of y velocity w.r.t. x
    # d2udy2       # Second derivative of x velocity w.r.t. y
    # d2vdy2       # Second derivative of y velocity w.r.t. y
    # beta2        # Beta squared parameter for time derivative preconditioning
    # uvel2        # Velocity squared

    # global two, half
    # global imax, jmax, rho, rhoinv, dx, dy, rkappa, rmu, vel2ref
    # global artviscx, artviscy, dt, s, u

    # Symmetric Gauss-Siedel: Forward Sweep

    # !************************************************************** */
    # !************ADD CODING HERE FOR INTRO CFD STUDENTS************ */
    # !************************************************************** */
  
    # Section 5 - Page 76
    # SGS template

    for j in range(1,jmax-1):
        for i in range(1,imax-1):
            uvel = u[i,j,1] # u velocity
            vvel = u[i,j,2] # v velocity
            uvel2 = uvel**2+vvel**2 # magnitude of local velocity squared
            beta2 = max(uvel2,rkappa*vel2ref) # beta squared parameter for for time derivative preconditioning

            S = artviscx[i,j]+artviscy[i,j] # artificial viscosity source term

            dpdx = (u[i+1,j,0]-u[i-1,j,0])/(2*dx) # First derivative of pressure w.r.t. x
            dudx = (u[i+1,j,1]-u[i-1,j,1])/(2*dx) # First derivative of x velocity w.r.t. x
            dvdx = (u[i+1,j,2]-u[i-1,j,2])/(2*dx) # First derivative of y velocity w.r.t. x

            dpdy = (u[i,j+1,0]-u[i,j-1,0])/(2*dy) # First derivative of pressure w.r.t. y
            dudy = (u[i,j+1,1]-u[i,j-1,1])/(2*dy) # First derivative of x velocity w.r.t. y
            dvdy = (u[i,j+1,2]-u[i,j-1,2])/(2*dy) # First derivative of y velocity w.r.t. y

            d2udx2 = (u[i+1,j,1]-2*u[i,j,1]+u[i-1,j,1])/(dx**2) # Second derivative of x velocity w.r.t. x
            d2vdx2 = (u[i+1,j,2]-2*u[i,j,2]+u[i-1,j,2])/(dx**2) # Second derivative of y velocity w.r.t. x
            d2udy2 = (u[i,j+1,1]-2*u[i,j,1]+u[i,j-1,1])/(dy**2) # Second derivative of x velocity w.r.t. y
            d2vdy2 = (u[i,j+1,2]-2*u[i,j,2]+u[i,j-1,2])/(dy**2) # Second derivative of y velocity w.r.t. y

            u[i,j,0] = u[i,j,0]-beta2*dt[i,j]*(rho*dudx+rho*dvdy-S-s[i,j,0]) # mass
            u[i,j,1] = u[i,j,1]-dt[i,j]*rhoinv*(rho*uvel*dudx+rho*vvel*dudy+dpdx-rmu*(d2udx2+d2udy2)-s[i,j,1]) # x-momentum
            u[i,j,2] = u[i,j,2]-dt[i,j]*rhoinv*(rho*uvel*dvdx+rho*vvel*dvdy+dpdy-rmu*(d2vdx2+d2vdy2)-s[i,j,2]) # y-momentum



# ************************************************************************

@njit(cache=True)
def SGS_backward_sweep(imax, jmax, rho, rhoinv, dx, dy, rkappa, rmu, vel2ref, artviscx, artviscy, dt, s, u):

    # Uses global variable(s): two, three, six, half
    # Uses global variable(s): imax, imax, jmax, ipgorder, rho, rhoinv, dx, dy, rkappa, ...
    #                      xmax, xmin, ymax, ymin, rmu, vel2ref
    # Uses: artviscx, artviscy, dt, s
    # To Modify: u

    # i                        # i index (x direction)
    # j                        # j index (y direction)

    # dpdx         # First derivative of pressure w.r.t. x
    # dudx         # First derivative of x velocity w.r.t. x
    # dvdx         # First derivative of y velocity w.r.t. x
    # dpdy         # First derivative of pressure w.r.t. y
    # dudy         # First derivative of x velocity w.r.t. y
    # dvdy         # First derivative of y velocity w.r.t. y
    # d2udx2       # Second derivative of x velocity w.r.t. x
    # d2vdx2       # Second derivative of y velocity w.r.t. x
    # d2udy2       # Second derivative of x velocity w.r.t. y
    # d2vdy2       # Second derivative of y velocity w.r.t. y
    # beta2        # Beta squared parameter for time derivative preconditioning
    # uvel2        # Velocity squared

    # global two, half
    # global imax, jmax, rho, rhoinv, dx, dy, rkappa, rmu, vel2ref
    # global artviscx, artviscy, dt, s, u

    # Symmetric Gauss-Siedel: Backward Sweep

    # !************************************************************** */
    # !************ADD CODING HERE FOR INTRO CFD STUDENTS************ */
    # !************************************************************** */

    # Section 5 - Page 77
    # SGS backward sweep template

    for i in range(imax-2,0,-1):
        for j in range(jmax-2,0,-1):
            uvel = u[i,j,1] # u velocity
            vvel = u[i,j,2] # v velocity
            uvel2 = uvel**2+vvel**2 # magnitude of local velocity squared
            beta2 = max(uvel2,rkappa*vel2ref) # beta squared parameter for for time derivative preconditioning

            S = artviscx[i,j]+artviscy[i,j] # artificial viscosity source term

            dpdx = (u[i+1,j,0]-u[i-1,j,0])/(2*dx) # First derivative of pressure w.r.t. x
            dudx = (u[i+1,j,1]-u[i-1,j,1])/(2*dx) # First derivative of x velocity w.r.t. x
            dvdx = (u[i+1,j,2]-u[i-1,j,2])/(2*dx) # First derivative of y velocity w.r.t. x

            dpdy = (u[i,j+1,0]-u[i,j-1,0])/(2*dy) # First derivative of pressure w.r.t. y
            dudy = (u[i,j+1,1]-u[i,j-1,1])/(2*dy) # First derivative of x velocity w.r.t. y
            dvdy = (u[i,j+1,2]-u[i,j-1,2])/(2*dy) # First derivative of y velocity w.r.t. y

            d2udx2 = (u[i+1,j,1]-2*u[i,j,1]+u[i-1,j,1])/(dx**2) # Second derivative of x velocity w.r.t. x
            d2vdx2 = (u[i+1,j,2]-2*u[i,j,2]+u[i-1,j,2])/(dx**2) # Second derivative of y velocity w.r.t. x
            d2udy2 = (u[i,j+1,1]-2*u[i,j,1]+u[i,j-1,1])/(dy**2) # Second derivative of x velocity w.r.t. y
            d2vdy2 = (u[i,j+1,2]-2*u[i,j,2]+u[i,j-1,2])/(dy**2) # Second derivative of y velocity w.r.t. y

            u[i,j,0] = u[i,j,0]-beta2*dt[i,j]*(rho*dudx+rho*dvdy-S-s[i,j,0]) # mass
            u[i,j,1] = u[i,j,1]-dt[i,j]*rhoinv*(rho*uvel*dudx+rho*vvel*dudy+dpdx-rmu*(d2udx2+d2udy2)-s[i,j,1]) # x-momentum
            u[i,j,2] = u[i,j,2]-dt[i,j]*rhoinv*(rho*uvel*dvdx+rho*vvel*dvdy+dpdy-rmu*(d2vdx2+d2vdy2)-s[i,j,2]) # y-momentum
# ************************************************************************

@njit(cache=True)
def point_Jacobi(u, uold, artviscx, artviscy, dt, s, dx, dy, rho, rmu, rkappa, vel2ref):

    # Uses global variable(s): two, three, six, half
    # Uses global variable(s): imax, imax, jmax, ipgorder, rho, rhoinv, dx, dy, rkappa, ...
    #                      xmax, xmin, ymax, ymin, rmu, vel2ref
    # Uses: uold, artviscx, artviscy, dt, s
    # To Modify: u

    # i                        # i index (x direction)
    # j                        # j index (y direction)

    # dpdx         # First derivative of pressure w.r.t. x
    # dudx         # First derivative of x velocity w.r.t. x
    # dvdx         # First derivative of y velocity w.r.t. x
    # dpdy         # First derivative of pressure w.r.t. y
    # dudy         # First derivative of x velocity w.r.t. y
    # dvdy         # First derivative of y velocity w.r.t. y
    # d2udx2       # Second derivative of x velocity w.r.t. x
    # d2vdx2       # Second derivative of y velocity w.r.t. x
    # d2udy2       # Second derivative of x velocity w.r.t. y
    # d2vdy2       # Second derivative of y velocity w.r.t. y
    # beta2        # Beta squared parameter for time derivative preconditioning
    # uvel2        # Velocity squared
    # global two, half
    # global imax, jmax, rho, rhoinv, dx, dy, rkappa, rmu, vel2ref
    # global u, uold, artviscx, artviscy, dt, s

    # Point Jacobi method

    # !************************************************************** */
    # !************ADD CODING HERE FOR INTRO CFD STUDENTS************ */
    # !************************************************************** */

    # Section 5: Explicit and Implicit Methods - Page 74 (Psuedocode)
    # Section 6: Incompressible Flows - Page 17 (S=Sx+Sy which is artificial viscosity)
    # Semester Project Overview - Pages 5-6

    # IMPORTANT!! s variable is source terms which is just the manufactured solution terms I think of fxmtm(x,y) and fmass(x,y) in the notes
    # s[i, j, 0] = (imms)*srcmms_mass(x, y)
    # s[i, j, 1] = (imms)*srcmms_xmtm(x, y) 
    # s[i, j, 2] = (imms)*srcmms_ymtm(x, y)
    # this took way too long to find
    
    uvel = uold[1:-1,1:-1,1] # u velocity
    vvel = uold[1:-1,1:-1,2] # v velocity
    uvel2 = uvel**2+vvel**2 # magnitude of local velocity squared
    beta2 = np.maximum(uvel2,rkappa*vel2ref) # beta squared parameter for for time derivative preconditioning

    S = artviscx[1:-1,1:-1]+artviscy[1:-1,1:-1] # artificial viscosity

    dpdx = (uold[2:,1:-1,0]-uold[:-2,1:-1,0])/(2*dx)        # First derivative of pressure w.r.t. x
    dudx = (uold[2:,1:-1,1]-uold[:-2,1:-1,1])/(2*dx)        # First derivative of x velocity w.r.t. x
    dvdx = (uold[2:,1:-1,2]-uold[:-2,1:-1,2])/(2*dx)        # First derivative of y velocity w.r.t. x
    dpdy = (uold[1:-1,2:,0]-uold[1:-1,:-2,0])/(2*dy)        # First derivative of pressure w.r.t. y
    dudy = (uold[1:-1,2:,1]-uold[1:-1,:-2,1])/(2*dy)        # First derivative of x velocity w.r.t. y
    dvdy = (uold[1:-1,2:,2]-uold[1:-1,:-2,2])/(2*dy)        # First derivative of y velocity w.r.t. y
    d2udx2 = (uold[2:,1:-1,1]-2*uold[1:-1,1:-1,1]+uold[:-2,1:-1,1])/(dx**2)       # Second derivative of x velocity w.r.t. x
    d2vdx2 = (uold[2:,1:-1,2]-2*uold[1:-1,1:-1,2]+uold[:-2,1:-1,2])/(dx**2)       # Second derivative of y velocity w.r.t. x
    d2udy2 = (uold[1:-1,2:,1]-2*uold[1:-1,1:-1,1]+uold[1:-1,:-2,1])/(dy**2)       # Second derivative of x velocity w.r.t. y
    d2vdy2 = (uold[1:-1,2:,2]-2*uold[1:-1,1:-1,2]+uold[1:-1,:-2,2])/(dy**2)       # Second derivative of y velocity w.r.t. y

    u[1:-1,1:-1,0] = uold[1:-1,1:-1,0]-beta2*dt[1:-1,1:-1]*(rho*dudx+rho*dvdy-S-s[1:-1,1:-1,0]) # mass
    u[1:-1,1:-1,1] = uold[1:-1,1:-1,1]-dt[1:-1,1:-1]/rho*(rho*uold[1:-1,1:-1,1]*dudx+rho*uold[1:-1,1:-1,2]*dudy+dpdx-rmu*d2udx2-rmu*d2udy2-s[1:-1,1:-1,1]) # x-mtm
    u[1:-1,1:-1,2] = uold[1:-1,1:-1,2]-dt[1:-1,1:-1]/rho*(rho*uold[1:-1,1:-1,1]*dvdx+rho*uold[1:-1,1:-1,2]*dvdy+dpdy-rmu*d2vdx2-rmu*d2vdy2-s[1:-1,1:-1,2]) # y-mtm
    # check iterative convergence? I think it calls that in the main function


if __name__ == "__main__":
    start = time.perf_counter()

    # Dummy input parameters
    imax = 7
    jmax = 7
    neq = 3

    rho = 1.0
    rhoinv = 1.0/rho
    rmu = 0.0005
    vel2ref = 1.0
    rkappa = 0.1

    dx = 0.05/(imax-1)
    dy = 0.05/(jmax-1)

    cfl = 0.3
    Cx = 0.01
    Cy = 0.01
    Cx2 = 0.0
    Cy2 = 0.0
    lim = 0
    fsmall = 1e-20

    dtmin = 1e99

    # Dummy arrays
    u = np.zeros((imax,jmax,neq))
    uold = np.zeros_like(u)
    s = np.zeros_like(u)

    dt = np.zeros((imax,jmax))
    artviscx = np.zeros((imax,jmax))
    artviscy = np.zeros((imax,jmax))

    u[:,:,0] = 0.8
    uold[:] = u

    # Compile time step function
    print("Compiling compute_time_step...")

    dtmin = compute_time_step(
        dtmin,vel2ref,rmu,rho,dx,dy,cfl,
        rkappa,imax,jmax,u,dt
    )

    # Compile artificial viscosity function
    print("Compiling Compute_Artificial_Viscosity...")

    Compute_Artificial_Viscosity(
        imax,jmax,lim,rho,dx,dy,Cx,Cy,
        Cx2,Cy2,fsmall,vel2ref,rkappa,
        u,artviscx,artviscy
    )

    # Compile Point Jacobi
    print("Compiling point_Jacobi...")

    point_Jacobi(
        u,uold,artviscx,artviscy,dt,s,
        dx,dy,rho,rmu,rkappa,vel2ref
    )

    # Compile SGS forward sweep
    print("Compiling SGS_forward_sweep...")

    SGS_forward_sweep(
        imax,jmax,rho,rhoinv,dx,dy,
        rkappa,rmu,vel2ref,artviscx,
        artviscy,dt,s,u
    )

    # Compile SGS backward sweep
    print("Compiling SGS_backward_sweep...")

    SGS_backward_sweep(
        imax,jmax,rho,rhoinv,dx,dy,
        rkappa,rmu,vel2ref,artviscx,
        artviscy,dt,s,u
    )

    elapsed = time.perf_counter()-start

    print("All functions compiled!")
    print(f"Precompilation runtime: {elapsed:.3f} seconds")