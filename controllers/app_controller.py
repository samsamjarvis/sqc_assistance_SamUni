# controllers/app_controller.py
from ai.pipelines.sqc_assistant import SQCAssistant
from src.utils.helpers import setup_logger
import matplotlib.pyplot as plt
from src.core.statistics import control_chart_simulation

logger = setup_logger("AppController")

class AppController:
    _main_window = None

    def __init__(self):
        self.assistant = SQCAssistant()
        self.dataframe = None

    @classmethod
    def set_main_window(cls, window):
        cls._main_window = window

    def set_dataframe(self, df):
        self.dataframe = df
        self.assistant.set_context(df)

    def get_chat_response(self, query):
        if self.dataframe is None:
            return "Please load data first."
        response = self.assistant.answer_query(query)
        if response.startswith("CHART:"):
            return response
        else:
            return response

    def get_chart_figure(self, feature):
        if self.dataframe is None:
            return None
        res = control_chart_simulation(self.dataframe, feature=feature)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(self.dataframe[feature].values, 'o-', label='Values')
        ax.axhline(y=res['mean'], color='g', linestyle='-', label=f'Mean = {res["mean"]:.2f}')
        ax.axhline(y=res['ucl'], color='r', linestyle='--', label=f'UCL = {res["ucl"]:.2f}')
        ax.axhline(y=res['lcl'], color='r', linestyle='--', label=f'LCL = {res["lcl"]:.2f}')
        ax.set_title(f"Control Chart for {feature}")
        ax.legend()
        ax.grid(True)
        plt.tight_layout()
        return fig