import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from matplotlib.animation import FuncAnimation, PillowWriter

files = sorted(glob.glob("output_9/step_*.txt"), 
               key=lambda x: int(x.split('_')[-1].split('.')[0]))

chunk_size = 400
num_chunks = len(files) // chunk_size + (1 if len(files) % chunk_size > 0 else 0)

for chunk_idx in range(num_chunks):
    start_frame = chunk_idx * chunk_size
    end_frame = min((chunk_idx + 1) * chunk_size, len(files))
    chunk_files = files[start_frame:end_frame]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    data_init = np.loadtxt(chunk_files[0])
    n = int(np.sqrt(len(data_init)))
    mz_grid_init = data_init[:, 4].reshape(n, n)
    
    im = ax.imshow(mz_grid_init, cmap='RdBu', vmin=-1, vmax=1, 
                   origin='lower', interpolation='nearest')
    
    cbar = plt.colorbar(im, ax=ax, label='M_z')
    
    ax.set_title(f'Step: {chunk_files[0].split("_")[-1].split(".")[0]} (part {chunk_idx+1})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    
    def update(frame):
        file = chunk_files[frame]
        data = np.loadtxt(file)
        n = int(np.sqrt(len(data)))
        mz_grid = data[:, 4].reshape(n, n)
        
        im.set_data(mz_grid)
        ax.set_title(f'Step: {file.split("_")[-1].split(".")[0]} (part {chunk_idx+1})')
        
        return [im]
    
    ani = FuncAnimation(fig, update, frames=len(chunk_files), 
                        interval=100, blit=True)
                    
    output_filename = f'output_9/animation_{chunk_idx+1:03d}.gif'
    ani.save(output_filename, writer=PillowWriter(fps=10))
    
    plt.close(fig)
