#!/usr/bin/env python3
"""
Rigol DG2052 Signal Source Controller - PyQt6 Version
Python implementation with PyQt6 GUI
"""

import sys
import pyvisa
import threading
import time
from datetime import datetime
import os

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QTextEdit, QMessageBox, QMenuBar, QMenu
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QAction


class SignalSourceController(QMainWindow):
    """
    GUI Controller for Rigol DG2052 Signal Generator
    PyQt6 implementation
    """
    
    # Signal for thread-safe log updates
    log_signal = pyqtSignal(str)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Signal Source Controller - PyQt6")
        self.setGeometry(100, 100, 450, 650)
        
        # Application version
        self.current_app_version = "v1.3 (PyQt6)"
        
        # Connection properties
        self.dg2052 = None
        self.is_connected = False
        self.rm = None
        
        # Timer properties
        self.output_timer = None
        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self.update_countdown_display)
        self.remaining_time = 0.0
        self.timer_running = False
        
        # Log storage
        self.log = ""
        
        # Connect log signal
        self.log_signal.connect(self._update_log_display)
        
        # Create menu bar
        self.create_menu()
        
        # Create UI components
        self.create_widgets()
        
        # Initialize button states
        self.initialize_ui_state()
    
    def create_menu(self):
        """Create menu bar"""
        menubar = self.menuBar()
        
        # Log menu
        log_menu = menubar.addMenu("Log")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        log_menu.addAction(about_action)
        
        clear_log_action = QAction("Clear log", self)
        clear_log_action.triggered.connect(self.clear_log)
        log_menu.addAction(clear_log_action)
    
    def create_widgets(self):
        """Create all UI widgets"""
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(5)
        
        # Connect/Disconnect buttons
        button_layout1 = QHBoxLayout()
        self.connect_button = QPushButton("Connect")
        self.connect_button.clicked.connect(self.connect_device)
        button_layout1.addWidget(self.connect_button)
        
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.clicked.connect(self.disconnect_device)
        button_layout1.addWidget(self.disconnect_button)
        
        main_layout.addLayout(button_layout1)
        
        # Output ON/OFF buttons
        button_layout2 = QHBoxLayout()
        self.output_on_button = QPushButton("Output 1 on")
        self.output_on_button.clicked.connect(self.output_on)
        button_layout2.addWidget(self.output_on_button)
        
        self.output_off_button = QPushButton("Output 1 off")
        self.output_off_button.clicked.connect(self.output_off)
        button_layout2.addWidget(self.output_off_button)
        
        main_layout.addLayout(button_layout2)
        
        # Lasting input
        lasting_layout = QHBoxLayout()
        lasting_layout.addWidget(QLabel("Lasting:"))
        self.lasting_entry = QLineEdit("0")
        self.lasting_entry.editingFinished.connect(self.validate_lasting)
        lasting_layout.addWidget(self.lasting_entry)
        lasting_layout.addWidget(QLabel("s"))
        main_layout.addLayout(lasting_layout)
        
        # Timer display (read-only)
        timer_layout = QHBoxLayout()
        timer_layout.addWidget(QLabel("Timer:"))
        self.timer_entry = QLineEdit("0")
        self.timer_entry.setReadOnly(True)
        timer_layout.addWidget(self.timer_entry)
        timer_layout.addWidget(QLabel("s"))
        main_layout.addLayout(timer_layout)
        
        # CH1 Vpp input
        vpp_layout = QHBoxLayout()
        vpp_layout.addWidget(QLabel("CH1 Vpp:"))
        self.vpp_entry = QLineEdit("5.000")
        self.vpp_entry.editingFinished.connect(self.validate_vpp)
        vpp_layout.addWidget(self.vpp_entry)
        vpp_layout.addWidget(QLabel("Vpp"))
        main_layout.addLayout(vpp_layout)
        
        # Set Vpp button
        self.set_vpp_button = QPushButton("Set Vpp")
        self.set_vpp_button.clicked.connect(self.set_vpp)
        main_layout.addWidget(self.set_vpp_button)
        
        # Read button
        self.read_button = QPushButton("Read")
        self.read_button.clicked.connect(self.read_parameters)
        main_layout.addWidget(self.read_button)
        
        # Save log button
        self.save_log_button = QPushButton("Save log")
        self.save_log_button.clicked.connect(self.save_log)
        main_layout.addWidget(self.save_log_button)
        
        # Log text area
        main_layout.addWidget(QLabel("Log"))
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(300)
        main_layout.addWidget(self.log_text)
    
    def initialize_ui_state(self):
        """Initialize button states on startup"""
        self.connect_button.setEnabled(True)
        self.disconnect_button.setEnabled(False)
        self.output_on_button.setEnabled(False)
        self.output_off_button.setEnabled(False)
        self.set_vpp_button.setEnabled(False)
        self.timer_entry.setText("0")
    
    def disp_log_info(self, message):
        """Display log message (thread-safe)"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] -> {message}\n"
        self.log += log_message
        self.log_signal.emit(log_message)
    
    def _update_log_display(self, message):
        """Update log display in main thread"""
        self.log_text.append(message.rstrip())
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def show_about(self):
        """Show about dialog"""
        self.disp_log_info(self.current_app_version)
    
    def clear_log(self):
        """Clear log content"""
        self.log = ""
        self.log_text.clear()
    
    def validate_lasting(self):
        """Validate lasting time input"""
        try:
            value = float(self.lasting_entry.text())
            if value < 0:
                self.lasting_entry.setText("0")
                self.disp_log_info("Invalid lasting time. Reset to 0.")
            else:
                self.lasting_entry.setText(f"{value:.1f}")
        except ValueError:
            self.lasting_entry.setText("0")
            self.disp_log_info("Invalid lasting time. Reset to 0.")
    
    def validate_vpp(self):
        """Validate Vpp input (0-20 Vpp range)"""
        try:
            value = float(self.vpp_entry.text())
            if value < 0:
                self.vpp_entry.setText("0.000")
                self.disp_log_info("Invalid Vpp value. Reset to 0.000 Vpp.")
            elif value > 20:
                self.vpp_entry.setText("20.000")
                self.disp_log_info("Vpp exceeds maximum (20 Vpp). Reset to 20.000 Vpp.")
            else:
                self.vpp_entry.setText(f"{value:.3f}")
        except ValueError:
            self.vpp_entry.setText("5.000")
            self.disp_log_info("Invalid Vpp value. Reset to 5.000 Vpp.")
    
    def connect_device(self):
        """Connect to DG2052 device"""
        if self.is_connected:
            self.disp_log_info("DG2052 is already connected.")
            return
        
        try:
            self.disp_log_info("Searching for DG2052 device...")
            
            # Initialize PyVISA resource manager
            self.rm = pyvisa.ResourceManager()
            
            # List available resources
            resources = self.rm.list_resources()
            self.disp_log_info(f"Available resources: {', '.join(resources) if resources else 'None'}")
            
            # Connection strings to try
            connection_strings = [
                'USB0::0x1AB1::0x0644::DG2P232400656::0::INSTR',
                'USB0::0x1AB1::0x0644::DG2P232400656::INSTR',
                'USB::0x1AB1::0x0644::DG2P232400656::0::INSTR',
                'USB::0x1AB1::0x0644::DG2P232400656::INSTR'
            ]
            
            # Also try any USB resources found
            usb_resources = [r for r in resources if 'USB' in r.upper()]
            connection_strings.extend(usb_resources)
            
            connected = False
            for conn_str in connection_strings:
                try:
                    self.disp_log_info(f"Trying connection: {conn_str}")
                    self.dg2052 = self.rm.open_resource(conn_str)
                    self.dg2052.timeout = 5000  # 5 second timeout
                    
                    # Test connection by querying device ID
                    idn = self.dg2052.query('*IDN?')
                    self.disp_log_info(f"Device identified: {idn.strip()}")
                    
                    connected = True
                    self.disp_log_info(f"Connected using: {conn_str}")
                    break
                except Exception as e:
                    if self.dg2052:
                        try:
                            self.dg2052.close()
                        except:
                            pass
                        self.dg2052 = None
                    continue
            
            if connected:
                self.is_connected = True
                self.connect_button.setEnabled(False)
                self.disconnect_button.setEnabled(True)
                self.output_on_button.setEnabled(True)
                self.output_off_button.setEnabled(False)
                self.set_vpp_button.setEnabled(True)
                self.disp_log_info("DG2052 connected successfully.")
            else:
                raise Exception("Could not connect with any of the attempted connection strings")
                
        except Exception as e:
            self.disp_log_info(f"Failed to connect to DG2052: {str(e)}")
            self.disp_log_info("Please check: 1) Device is connected via USB, 2) Device is powered on, 3) No other software is using the device")
            self.is_connected = False
            if self.dg2052:
                try:
                    self.dg2052.close()
                except:
                    pass
                self.dg2052 = None
    
    def disconnect_device(self):
        """Disconnect from DG2052 device"""
        try:
            if self.is_connected and self.dg2052:
                # Turn off output before disconnecting
                try:
                    self.dg2052.write(':OUTP1 OFF')
                except:
                    pass
                
                self.dg2052.close()
                self.dg2052 = None
                self.is_connected = False
                
                # Update button states
                self.connect_button.setEnabled(True)
                self.disconnect_button.setEnabled(False)
                self.output_on_button.setEnabled(False)
                self.output_off_button.setEnabled(False)
                self.set_vpp_button.setEnabled(False)
                
                # Clean up timers
                self.stop_countdown_display()
                if self.output_timer:
                    self.output_timer.cancel()
                    self.output_timer = None
                
                self.disp_log_info("DG2052 disconnected and cleared.")
            else:
                self.disp_log_info("DG2052 is not connected.")
        except Exception as e:
            self.disp_log_info(f"Error during disconnect: {str(e)}")
            self.is_connected = False
            self.connect_button.setEnabled(True)
            self.disconnect_button.setEnabled(False)
    
    def output_on(self):
        """Turn on output 1"""
        if not self.is_connected or not self.dg2052:
            self.disp_log_info("Error: DG2052 not connected. Please connect first.")
            return
        
        try:
            self.disp_log_info("Output 1 ON.")
            self.output_on_button.setEnabled(False)
            self.output_off_button.setEnabled(True)
            
            # Turn on the signal source
            self.dg2052.write(':OUTP1 ON')
            
            # Check if we need to set up an automatic turn-off timer
            try:
                lasting_time = float(self.lasting_entry.text())
                
                if lasting_time > 0:
                    # Clean up any existing timer
                    if self.output_timer:
                        self.output_timer.cancel()
                    
                    # Create and start the auto turn-off timer
                    self.output_timer = threading.Timer(lasting_time, self.auto_turn_off_output)
                    self.output_timer.daemon = True
                    self.output_timer.start()
                    
                    # Start countdown display
                    self.remaining_time = lasting_time
                    self.start_countdown_display()
                    
                    self.disp_log_info(f"Auto turn-off timer set for {lasting_time:.1f} seconds.")
            except ValueError:
                self.disp_log_info("Warning: Invalid lasting time value. Timer not set.")
                
        except Exception as e:
            self.disp_log_info(f"Error turning on output: {str(e)}")
            self.output_on_button.setEnabled(True)
            self.output_off_button.setEnabled(False)
    
    def output_off(self):
        """Turn off output 1"""
        if not self.is_connected or not self.dg2052:
            self.disp_log_info("Error: DG2052 not connected. Please connect first.")
            return
        
        try:
            self.disp_log_info("Output 1 OFF.")
            self.output_on_button.setEnabled(True)
            self.output_off_button.setEnabled(False)
            
            # Clean up any active timers
            if self.output_timer:
                self.output_timer.cancel()
                self.output_timer = None
            
            self.stop_countdown_display()
            
            # Turn off the signal source
            self.dg2052.write(':OUTP1 OFF')
            
        except Exception as e:
            self.disp_log_info(f"Error turning off output: {str(e)}")
    
    def auto_turn_off_output(self):
        """Automatically turn off the output when timer expires"""
        if not self.is_connected or not self.dg2052:
            self.disp_log_info("Error: DG2052 not connected during auto turn-off.")
            return
        
        try:
            self.disp_log_info("Output 1 OFF (auto).")
            
            # Update UI in main thread using signals
            self.output_on_button.setEnabled(True)
            self.output_off_button.setEnabled(False)
            
            # Clean up timers
            if self.output_timer:
                self.output_timer = None
            
            # Stop countdown display (thread-safe - don't call timer.stop() from worker thread)
            self.timer_running = False
            self.timer_entry.setText("0")
            self.remaining_time = 0.0
            
            # Turn off the signal source
            self.dg2052.write(':OUTP1 OFF')
            
        except Exception as e:
            self.disp_log_info(f"Error during auto turn-off: {str(e)}")
    
    def start_countdown_display(self):
        """Start the countdown timer that updates every 0.1 seconds"""
        self.timer_running = True
        self.countdown_timer.start(100)  # 100ms interval
    
    def update_countdown_display(self):
        """Update the countdown display"""
        if not self.timer_running:
            return
        
        if self.remaining_time > 0:
            self.timer_entry.setText(f"{self.remaining_time:.1f}")
            self.remaining_time -= 0.1
        else:
            self.timer_entry.setText("0")
            self.stop_countdown_display()
    
    def stop_countdown_display(self):
        """Stop and clean up the countdown timer"""
        self.timer_running = False
        self.countdown_timer.stop()
        self.timer_entry.setText("0")
        self.remaining_time = 0.0
    
    def read_parameters(self):
        """Read current DG2052 settings"""
        if not self.is_connected or not self.dg2052:
            self.disp_log_info("Error: DG2052 not connected. Please connect first.")
            return
        
        try:
            self.disp_log_info("Reading DG2052 current settings...")
            
            # Read waveform type
            waveform = self.dg2052.query(':SOUR1:FUNC?').strip()
            
            # Read high level voltage
            high_volt = float(self.dg2052.query(':SOUR1:VOLT:HIGH?'))
            
            # Read low level voltage
            low_volt = float(self.dg2052.query(':SOUR1:VOLT:LOW?'))
            
            # Read frequency
            frequency = float(self.dg2052.query(':SOUR1:FREQ?'))
            
            # Read pulse width
            pulse_width = float(self.dg2052.query(':SOUR1:PULS:WIDT?'))
            
            # Read output status
            output_status_raw = self.dg2052.query(':OUTP1?').strip()
            # Convert string status to integer (1 for ON, 0 for OFF)
            if output_status_raw == '1' or output_status_raw.upper() == 'ON':
                output_status = 1
            else:
                output_status = 0
            
            # Convert width from seconds to microseconds for display
            width_us = pulse_width * 1e6
            
            # Display current settings in log
            self.disp_log_info("=== Current DG2052 Settings ===")
            self.disp_log_info(f"Waveform: {waveform}")
            self.disp_log_info(f"High Level: {high_volt:.3f} V")
            self.disp_log_info(f"Low Level: {low_volt:.3f} V")
            self.disp_log_info(f"Frequency: {frequency:.1f} Hz")
            self.disp_log_info(f"Pulse Width: {width_us:.1f} us")
            status_str = "ON" if output_status == 1 else "OFF"
            self.disp_log_info(f"Output Status: {status_str}")
            self.disp_log_info("===============================")
            
        except Exception as e:
            self.disp_log_info(f"Error reading DG2052 settings: {str(e)}")
    
    def set_vpp(self):
        """Set CH1 Vpp (peak-to-peak voltage)"""
        if not self.is_connected or not self.dg2052:
            self.disp_log_info("Error: DG2052 not connected. Please connect first.")
            return
        
        try:
            # Get and validate Vpp value
            vpp_value = float(self.vpp_entry.text())
            
            if vpp_value < 0 or vpp_value > 20:
                self.disp_log_info("Error: Vpp must be between 0 and 20 Vpp.")
                return
            
            # Set the voltage amplitude (Vpp) for channel 1
            # SCPI command: :SOURce1:VOLTage:AMPLitude <value>
            self.dg2052.write(f':SOUR1:VOLT {vpp_value}')
            
            self.disp_log_info(f"CH1 Vpp set to {vpp_value:.3f} Vpp")
            
        except ValueError:
            self.disp_log_info("Error: Invalid Vpp value. Please enter a number between 0 and 20.")
        except Exception as e:
            self.disp_log_info(f"Error setting CH1 Vpp: {str(e)}")
    
    def save_log(self):
        """Save log content to file"""
        try:
            # Generate timestamp for filename
            timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            filename = f'log_{timestamp}.txt'
            
            # Get current working directory
            current_dir = os.getcwd()
            full_path = os.path.join(current_dir, filename)
            
            # Write log content to file
            if self.log:
                with open(full_path, 'w') as f:
                    f.write(self.log)
                
                self.disp_log_info(f"Log saved to: {full_path}")
            else:
                self.disp_log_info("No log content to save.")
                
        except Exception as e:
            self.disp_log_info(f"Error saving log: {str(e)}")
    
    def closeEvent(self, event):
        """Handle window close event"""
        # Disconnect device if connected
        if self.is_connected:
            self.disconnect_device()
        
        # Close resource manager
        if self.rm:
            try:
                self.rm.close()
            except:
                pass
        
        event.accept()


def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    window = SignalSourceController()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
