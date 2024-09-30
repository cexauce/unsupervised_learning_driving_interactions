import math as math
# Enable interactive plotting in Jupyter
%matplotlib
inline

from matplotlib.animation import FuncAnimation
from IPython.display import HTML


class AnimEncounter:
    def init(self):
        self.line1.set_data([], [])
        self.line2.set_data([], [])
        return self.line1, self.line2

    def update(self, frame):
        if self.coord_system == "cartesian":
            self.line1.set_data(self.x1[:frame], self.y1[:frame])
            self.line2.set_data(self.x2[:frame], self.y2[:frame])
        else:
            self.line1.set_data(self.lon1[:frame], self.lat1[:frame])
            self.line2.set_data(self.lon2[:frame], self.lat2[:frame])

        return self.line1, self.line2

    def __init__(self, encounter_df, coord_system='geographic'):

        common_timestamps = encounter_df['UtcTime']

        # Interpolated values for Vehicle 1
        self.lat1 = encounter_df['Latitude1']
        self.lon1 = encounter_df['Longitude1']

        # Interpolated values for Vehicle 2
        self.lat2 = encounter_df['Latitude2']
        self.lon2 = encounter_df['Longitude2']

        self.coord_system = coord_system
        if self.coord_system == "cartesian":
            ### Convert to Cartesian coordinates in meters
            self.x1, self.y1 = zip(*[lat_lon_to_cartesian(lat, lon) for lat, lon in zip(self.lat1, self.lon1)])
            self.x2, self.y2 = zip(*[lat_lon_to_cartesian(lat, lon) for lat, lon in zip(self.lat2, self.lon2)])

            # Create a figure and an axis
            fig, ax = plt.subplots()

            # Set the x and y axis limits based on Cartesian coordinates
            ax.set_xlim(min(min(self.x1), min(self.x2)) - 10, max(max(self.x1), max(self.x2)) + 10)
            ax.set_ylim(min(min(self.y1), min(self.y2)) - 10, max(max(self.y1), max(self.y2)) + 10)
        else:
            # Create a figure and an axis
            fig, ax = plt.subplots()

            # Set the x and y axis limits based on latitude and longitude ranges
            ax.set_xlim(min(self.lon1.min(), self.lon2.min()) - 0.0001, max(self.lon1.max(), self.lon2.max()) + 0.0001)
            ax.set_ylim(min(self.lat1.min(), self.lat2.min()) - 0.0001, max(self.lat1.max(), self.lat2.max()) + 0.0001)

        # Create empty line plots for two vehicles
        self.line1, = ax.plot([], [], 'ro-', lw=1, label='Vehicle 1')
        self.line2, = ax.plot([], [], 'bo-', lw=1, label='Vehicle 2')

        # Add legend
        ax.legend()

        # Create the animation object
        self.ani = FuncAnimation(fig, self.update, frames=len(common_timestamps), init_func=self.init, blit=True,
                                 interval=10)
        print(self.coord_system)

    def display(self):
        # Display the animation
        return HTML(self.ani.to_jshtml())

    def save(self, filename):
        self.ani.save(filename)