# src/gui/widgets/chart_widget.py
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np

class ChartWidget(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.axes = self.fig.add_subplot(111)

    def plot_control_chart(self, data, lcl, ucl, mean, title="Control Chart"):
        self.axes.clear()
        self.axes.plot(data, 'o-', label='Values')
        self.axes.axhline(y=mean, color='g', linestyle='-', label=f'Mean = {mean:.2f}')
        self.axes.axhline(y=ucl, color='r', linestyle='--', label=f'UCL = {ucl:.2f}')
        self.axes.axhline(y=lcl, color='r', linestyle='--', label=f'LCL = {lcl:.2f}')
        self.axes.set_title(title)
        self.axes.legend()
        self.axes.grid(True)
        self.draw()

    def plot_kmeans_clusters(self, X, labels, centers):
        self.axes.clear()
        self.axes.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6)
        self.axes.scatter(centers[:, 0], centers[:, 1], marker='X', s=200, c='red', label='Centroids')
        self.axes.set_title("K-Means Clustering")
        self.axes.legend()
        self.draw()