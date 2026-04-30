#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch Fluorescence Measurement Tool - PyQt5 Entry Point
"""

import sys
from PyQt5.QtWidgets import QApplication
from gui.main_window_pyqt import BatchFluoMeasurementApp


def main():
    """主函数"""
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("批量荧光强度测量工具")
    app.setOrganizationName("CellToolbox")
    app.setApplicationVersion("2.0")
    
    # 创建并显示主窗口
    window = BatchFluoMeasurementApp()
    window.show()
    
    # 运行应用程序
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
