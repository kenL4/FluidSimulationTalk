import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
import scipy.ndimage
from numba import jit

velocity_x_grid = np.random.uniform(size=(100, 100)) * 10 - 5
velocity_y_grid = np.random.uniform(size=(100, 100)) * 10 - 5

density_grid = np.zeros(shape=(100, 100))

fig, ax = plt.subplots(figsize=(6, 6))
img = ax.imshow(density_grid, vmin=0, vmax=5, cmap="hot")

@jit(nopython=True)
def diffuse(grid, dt):
    ''' Gauss-seidel iterative solver '''

    iter_count = 50
    k = 0.001 * dt # Diffusion "amount"
    result_grid = grid.copy()

    for _ in range(iter_count):
        for y in range(1, len(grid) - 1):
            for x in range(1, len(grid[0]) - 1):
                result_grid[y, x] = (grid[y, x] + k * (
                    result_grid[y-1, x] +
                    result_grid[y+1, x] +
                    result_grid[y, x-1] +
                    result_grid[y, x+1]
                ) / 4) / (1 + k)

    return result_grid

density_kernel = np.ones((5, 5)) / 2

def advect(grid, vel_x_grid, vel_y_grid, dt):
    ''' Semi-Lagrangian '''
    y, x = np.meshgrid(np.arange(len(grid)), np.arange(len(grid[0])), indexing='ij')
    x_prev = x - vel_x_grid * dt
    y_prev = y - vel_y_grid * dt
    result_grid = scipy.ndimage.map_coordinates(grid, [y_prev, x_prev], order=1, mode='nearest')

    # Clip to ensure we stay within bounds
    x_prev = np.clip(x_prev, 0, len(grid[0]) - 1)
    y_prev = np.clip(y_prev, 0, len(grid) - 1)
    
    return result_grid

@jit(nopython=True, parallel=True)
def compute_gradient(field, axis):
    gradient = np.zeros_like(field)
    if axis == 0:  # Gradient along y-axis
        gradient[1:-1, :] = (field[2:, :] - field[:-2, :]) / 2
    elif axis == 1:  # Gradient along x-axis
        gradient[:, 1:-1] = (field[:, 2:] - field[:, :-2]) / 2
    return gradient

@jit(nopython=True)
def project(vel_x_grid, vel_y_grid):
    
    # Compute divergence of field
    dX = compute_gradient(vel_x_grid, axis=1)
    dY = compute_gradient(vel_y_grid, axis=0)
    div = (dX + dY)
    
    # Initialize pressure field
    p = np.zeros_like(div)
    iter_count = 50
    
    # Gauss-Seidel iteration for pressure
    for _ in range(iter_count):
        # Save old pressure for boundary conditions
        p_old = p.copy()
        
        for y in range(1, len(p)-1):
            for x in range(1, len(p[0])-1):
                p[y, x] = (p_old[y-1,x] + p_old[y+1,x] +
                          p_old[y,x-1] + p_old[y,x+1] - div[y, x]) / 4
        
        # Handle boundaries - Neumann boundary conditions
        # Top and bottom boundaries
        p[0, :] = p[1, :]      # dp/dy = 0 at y = 0
        p[-1, :] = p[-2, :]    # dp/dy = 0 at y = N
        
        # Left and right boundaries
        p[:, 0] = p[:, 1]      # dp/dx = 0 at x = 0
        p[:, -1] = p[:, -2]    # dp/dx = 0 at x = N
        
        # Corner handling
        p[0, 0] = (p[1, 0] + p[0, 1]) / 2    # Top-left corner
        p[0, -1] = (p[1, -1] + p[0, -2]) / 2 # Top-right corner
        p[-1, 0] = (p[-2, 0] + p[-1, 1]) / 2 # Bottom-left corner
        p[-1, -1] = (p[-2, -1] + p[-1, -2]) / 2 # Bottom-right corner
    
    # Compute pressure gradients
    dp_dX = compute_gradient(p, axis=1)
    dp_dY = compute_gradient(p, axis=0)
    
    # Project velocities
    new_vel_x = vel_x_grid - dp_dX
    new_vel_y = vel_y_grid - dp_dY
    
    # Handle velocity boundary conditions
    new_vel_x[:, 0] *= -1
    new_vel_x[:, -1] *= -1
    
    new_vel_y[0, :] *= -1
    new_vel_y[-1, :] *= -1
    
    return new_vel_x, new_vel_y

click_x = 0
click_y = 0
held = False

def step(frame):
    global density_grid, velocity_x_grid, velocity_y_grid
    dt = 10

    # Add external elements
    def add_externals():
        global density_grid, velocity_x_grid, velocity_y_grid
        if held:
            density_grid[click_y-2:click_y+3, click_x-2:click_x+3] += density_kernel * 2.0
            velocity_y_grid[click_y-1:click_y+1, click_x-1:click_x+1] -= 5.0
        density_grid[48:53, 1:5] += density_kernel[:, :-1]
        velocity_x_grid[50, 0] += 3.0
        density_grid[48:53, -5:-1] += density_kernel[:, 1:]
        velocity_x_grid[50, -1] -= 3.0
    
    add_externals()

    # Advection step
    def advect_step():
        global density_grid, velocity_x_grid, velocity_y_grid
        density_grid = advect(density_grid, velocity_x_grid, velocity_y_grid, dt)
        velocity_x_grid = advect(velocity_x_grid, velocity_x_grid, velocity_y_grid, dt)
        velocity_y_grid = advect(velocity_y_grid, velocity_x_grid, velocity_y_grid, dt)

    advect_step()

    # Diffusion step
    def diffuse_step():
        global density_grid, velocity_x_grid, velocity_y_grid
        density_grid = diffuse(density_grid, dt)
        velocity_x_grid = diffuse(velocity_x_grid, dt)
        velocity_y_grid = diffuse(velocity_y_grid, dt)

    diffuse_step()

    # Projection step
    def project_step():
        global density_grid, velocity_x_grid, velocity_y_grid
        velocity_x_grid, velocity_y_grid = project(velocity_x_grid, velocity_y_grid)

    project_step()
    
    # Render to screen
    img.set_data(density_grid)
    return [img]
    

def on_click(event):
    global click_x, click_y, held
    if event.inaxes is not None:
        click_x, click_y = int(event.xdata), int(event.ydata)
        held = True

def on_release(event):
    global held
    held = False

def on_mouse_move(event):
    global click_x, click_y
    if event.inaxes is not None:
        click_x, click_y = int(event.xdata), int(event.ydata)

fig.canvas.mpl_connect('button_press_event', on_click)
fig.canvas.mpl_connect('button_release_event', on_release)
fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)
ani = FuncAnimation(fig, step, frames=2000, interval=16)
plt.show()
