import numpy as np
import os


def bilinear_interp(x, y, x_grid, y_grid, values):
    ix = np.searchsorted(x_grid, x) - 1
    iy = np.searchsorted(y_grid, y) - 1

    ix = np.clip(ix, 0, len(x_grid) - 2)
    iy = np.clip(iy, 0, len(y_grid) - 2)

    x1, x2 = x_grid[ix], x_grid[ix + 1]
    y1, y2 = y_grid[iy], y_grid[iy + 1]

    Q11 = values[ix, iy]
    Q21 = values[ix + 1, iy]
    Q12 = values[ix, iy + 1]
    Q22 = values[ix + 1, iy + 1]

    wx = (x - x1) / (x2 - x1)
    wy = (y - y1) / (y2 - y1)

    return (
        (1 - wx) * (1 - wy) * Q11 +
        wx * (1 - wy) * Q21 +
        (1 - wx) * wy * Q12 +
        wx * wy * Q22
    )


def clcd13x6(alphas, NRe):
    npz_file = os.path.join(os.path.dirname(__file__), 'polarCLCD.npz')
    meshfile = np.load(npz_file)

    Re = meshfile["Re"]
    alpha = meshfile["alpha"]
    data = meshfile["data"]

    CL_grid = data[0, :, :]
    CD_grid = data[1, :, :]

    CL_interp = np.array([
        bilinear_interp(r, a, Re, alpha, CL_grid)
        for r, a in zip(NRe, alphas)
    ])

    CD_interp = np.array([
        bilinear_interp(r, a, Re, alpha, CD_grid)
        for r, a in zip(NRe, alphas)
    ])

    return CL_interp, CD_interp
