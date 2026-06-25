# src/gui/main_window.py
import sys
from PyQt5.QtWidgets import (
    QMainWindow, QTabWidget, QVBoxLayout, QWidget, QPushButton,
    QFileDialog, QMessageBox, QLabel
)
from PyQt5.QtCore import Qt
from src.gui.widgets.chart_widget import ChartWidget
from src.core.data_processing import load_metal_data, metals_to_dataframe, clean_data
from src.core.statistics import control_chart_simulation
from src.core.modeling import perform_kmeans
from src.bi_integration.exporter import export_to_csv
from ui.chat_widget import ChatWidget
from controllers.app_controller import AppController
from src.utils.helpers import setup_logger

logger = setup_logger("MainWindow")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SQC Assistant - Precious Metals")
        self.setGeometry(100, 100, 1200, 800)
        self.controller = AppController()
        AppController.set_main_window(self)
        self.current_df = None
        self.stats_tab = QWidget()
        self.init_ui()
        logger.info("MainWindow initialized")

    def init_ui(self):
        tabs = QTabWidget()
        self.chat_tab = ChatWidget(self.controller)
        tabs.addTab(self.stats_tab, "Quality Control")
        tabs.addTab(self.chat_tab, "AI Chatbot")

        layout = QVBoxLayout(self.stats_tab)
        self.chart = ChartWidget(self, width=8, height=5)
        layout.addWidget(self.chart)

        btn_load = QPushButton("Load Metal Data (CSV)")
        btn_load.clicked.connect(self.load_data)
        layout.addWidget(btn_load)

        btn_stats = QPushButton("Compute Control Chart")
        btn_stats.clicked.connect(self.compute_chart)
        layout.addWidget(btn_stats)

        btn_kmeans = QPushButton("Run K-Means Clustering")
        btn_kmeans.clicked.connect(self.run_clustering)
        layout.addWidget(btn_kmeans)

        btn_export = QPushButton("Export to Power BI (CSV)")
        btn_export.clicked.connect(self.export_data)
        layout.addWidget(btn_export)

        btn_push = QPushButton("Push to Power BI (API)")
        btn_push.clicked.connect(self.push_to_powerbi)
        layout.addWidget(btn_push)

        self.info_label = QLabel("Ready")
        layout.addWidget(self.info_label)
        self.setCentralWidget(tabs)

    def load_data(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV Files (*.csv)")
        if fname:
            try:
                metals = load_metal_data(fname)
                self.current_df = metals_to_dataframe(metals)
                self.current_df = clean_data(self.current_df)
                self.info_label.setText(f"Loaded {len(self.current_df)} records")
                self.controller.set_dataframe(self.current_df)
                logger.info(f"Loaded {len(self.current_df)} records")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed: {e}")
                logger.error(f"Load failed: {e}")

    def compute_chart(self):
        if self.current_df is not None:
            res = control_chart_simulation(self.current_df, feature='weight')
            self.chart.plot_control_chart(
                self.current_df['weight'].values,
                res['lcl'], res['ucl'], res['mean'],
                "Weight Control Chart"
            )
            self.info_label.setText(f"UCL={res['ucl']:.2f}, LCL={res['lcl']:.2f}, Outliers={len(res['out_of_control_indices'])}")
        else:
            QMessageBox.warning(self, "Error", "Load data first")

    def run_clustering(self):
        if self.current_df is not None:
            features = ['weight', 'purity', 'density', 'surface_defects']
            res = perform_kmeans(self.current_df, features, n_clusters=3)
            X = self.current_df[features].values
            self.chart.plot_kmeans_clusters(X[:, :2], res['labels'], res['model'].cluster_centers_[:, :2])
            self.info_label.setText(f"K-Means done, silhouette={res['silhouette']:.3f}")
        else:
            QMessageBox.warning(self, "Error", "Load data first")

    def export_data(self):
        if self.current_df is not None:
            path = export_to_csv(self.current_df)
            QMessageBox.information(self, "Export", f"Exported to {path}")
        else:
            QMessageBox.warning(self, "Error", "No data")

    def push_to_powerbi(self):
        if self.current_df is not None:
            try:
                from src.bi_integration.powerbi_api import PowerBIClient
                client = PowerBIClient()
                client.push_dataframe(self.current_df)
                QMessageBox.information(self, "Power BI", "Data pushed successfully")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Push failed: {e}")
        else:
            QMessageBox.warning(self, "Error", "Load data first")