import sys
from PyQt5.QtWidgets import QApplication
from src.gui.main_window import MainWindow
from src.utils.helpers import setup_logger

if __name__ == "__main__":
    logger = setup_logger("Main", log_file="logs/main.log")
    logger.info("="*60)
    logger.info("🚀 SQC Assistant - Program started")
    try:
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        logger.info("🪟 Main window displayed successfully")
        sys.exit(app.exec_())
    except Exception as e:
        logger.critical(f"💥 Fatal error: {str(e)}", exc_info=True)
        sys.exit(1)
    finally:
        logger.info("🏁 Program finished\n" + "="*60)