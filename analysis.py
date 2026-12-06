import numpy as np
import matplotlib.pyplot as plt

def n(r, bk, C_sat=np.inf, sigma=0.13, rotation=0):
    r = np.rot90(np.asarray(r, dtype=float), k=rotation//90)
    bk = np.rot90(np.asarray(bk, dtype=float), k=rotation//90)

    bad = (r <= 0) | (bk <= 0) | ~np.isfinite(r) | ~np.isfinite(bk)

    r = np.ma.array(r, mask=bad)
    bk = np.ma.array(bk, mask=bad)

    od = -np.ma.log(r/bk) + (bk-r)/C_sat

    return od/sigma

def N(nc,m=1):
    return np.sum(nc)*m**2

def plot_n(r,bk,C_sat=np.inf,sigma=0.13,rotation=0,
           crop_x=[None,None],crop_y=[None,None]):

    r = np.rot90(r,k=rotation//90)
    bk = np.rot90(bk,k=rotation//90)

    r = r[crop_y[0]:crop_y[1],crop_x[0]:crop_x[1]]
    bk = bk[crop_y[0]:crop_y[1],crop_x[0]:crop_x[1]]

    nc = n(r,bk,C_sat=C_sat,sigma=sigma)

    y_max,x_max = np.unravel_index(np.nanargmax(bk),bk.shape)

    fig,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=(12,4),sharey=True)

    ax1.imshow(r,cmap='gray')
    ax1.set_title('Atoms')
    ax1.set_ylabel('Pixels')

    ax2.imshow(bk,cmap='gray')
    ax2.set_title('Light')

    ax3.imshow(nc,cmap='jet',vmin=0,aspect='equal')
    ax3.set_title('Column Density')

    for ax in [ax1,ax2,ax3]:
        ax.set_xlabel('Pixels')
        ax.plot(x_max,y_max,'rx',markersize=10)

    plt.tight_layout()
    plt.show()
