# ui/chat_widget.py
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QTextEdit, QLineEdit, QPushButton, QScrollArea, QHBoxLayout
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from src.utils.helpers import setup_logger

logger = setup_logger("ChatWidget")

class ChatWidget(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout()
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setAlignment(Qt.AlignTop)
        self.scroll_area.setWidget(self.scroll_content)
        
        self.input_line = QLineEdit()
        self.input_line.setPlaceholderText("سوال خود را بپرسید... (مثال: میانگین وزن یا control chart for purity)")
        self.input_line.returnPressed.connect(self.send_message)
        send_btn = QPushButton("ارسال")
        send_btn.clicked.connect(self.send_message)
        
        main_layout.addWidget(self.scroll_area)
        input_layout = QHBoxLayout()
        input_layout.addWidget(self.input_line)
        input_layout.addWidget(send_btn)
        main_layout.addLayout(input_layout)
        self.setLayout(main_layout)

    def add_text_message(self, sender, message):
        text_widget = QTextEdit()
        text_widget.setReadOnly(True)
        text_widget.setPlainText(f"{sender}: {message}")
        text_widget.setMaximumHeight(150)
        self.scroll_layout.addWidget(text_widget)
        self._scroll_to_bottom()

    def add_chart(self, figure, caption=""):
        if caption:
            cap_widget = QTextEdit()
            cap_widget.setReadOnly(True)
            cap_widget.setPlainText(caption)
            cap_widget.setMaximumHeight(60)
            self.scroll_layout.addWidget(cap_widget)
        canvas = FigureCanvas(figure)
        canvas.setMinimumHeight(300)
        self.scroll_layout.addWidget(canvas)
        self._scroll_to_bottom()

    def _scroll_to_bottom(self):
        self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        )

    def send_message(self):
        user_msg = self.input_line.text().strip()
        if not user_msg:
            return
        self.add_text_message("شما", user_msg)
        self.input_line.clear()
        try:
            response = self.controller.get_chat_response(user_msg)
            if response.startswith("CHART:"):
                feature = response.split(":")[1]
                figure = self.controller.get_chart_figure(feature)
                if figure:
                    self.add_chart(figure, f"📈 نمودار کنترل {feature}")
                else:
                    self.add_text_message("دستیار", f"خطا در رسم نمودار {feature}")
            else:
                self.add_text_message("دستیار", response)
        except Exception as e:
            logger.error(f"Chat error: {e}")
            self.add_text_message("دستیار", f"خطا: {str(e)}")