import numpy as np
import matplotlib.pyplot as plt
import cv2

class LocalSearchProblem:
    def __init__(self, filename='monalisa.jpg'):
        """Initializes the state space by loading and processing the image."""
        img = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image {filename} not found. Please ensure it is in the directory.")
            
        img = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        
        self.h, self.w = img.shape
        self.X_grid = np.arange(self.w)
        self.Y_grid = np.arange(self.h)
        self.Z = img
        
        # Starting point O(0, 0)
        self.initial_state = (0, 0)

    def get_value(self, state):
        """Returns the evaluation function value z in [0, 255] for state (x, y)."""
        x, y = state
        return float(self.Z[y, x])

    def get_neighbors(self, state):
        """Returns valid neighbors across 8 directions: {N, E, W, S, NW, SW, NE, SE}."""
        x, y = state
        neighbors = []
        directions = [
            (0, -1),  # N
            (1, 0),   # E
            (-1, 0),  # W
            (0, 1),   # S
            (-1, -1), # NW
            (-1, 1),  # SW
            (1, -1),  # NE
            (1, 1)    # SE
        ]
        
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            # Ensure states at borders don't exceed matrix dimensions
            if 0 <= nx < self.w and 0 <= ny < self.h:
                neighbors.append((nx, ny))
                
        return neighbors

    def visualize(self, path=None, title="State Space Surface"):
        """Illustrates the 3D surface and draws the search path if provided."""
        X, Y = np.meshgrid(self.X_grid, self.Y_grid)
        
        fig = plt.figure(figsize=(10, 7))
        ax = plt.axes(projection='3d')
        ax.plot_surface(X, Y, self.Z, rstride=1, cstride=1, cmap='viridis', edgecolor='none', alpha=0.8)
        
        if path:
            path_x = [s[0] for s in path]
            path_y = [s[1] for s in path]
            path_z = [self.Z[y, x] for x, y in zip(path_x, path_y)]
            
            # Draw moving path
            ax.plot(path_x, path_y, path_z, 'r-', zorder=3, linewidth=2, label='Search Path')
            # Mark final location
            ax.scatter([path_x[-1]], [path_y[-1]], [path_z[-1]], color='red', s=50, label='Final State')
            ax.legend()
            
        plt.title(title)
        plt.show()