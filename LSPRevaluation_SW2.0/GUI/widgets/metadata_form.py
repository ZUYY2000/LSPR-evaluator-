# -*- coding: utf-8 -*-
"""
Created on Tue Aug 19 13:59:10 2025

@author: Zu Yangyue
"""

# widgets/metadata_form.py
from PyQt5.QtWidgets import QWidget, QFormLayout, QLineEdit, QTextEdit

class MetadataForm(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ed_instrument = QLineEdit()
        self.ed_operator = QLineEdit()
        self.ed_sample = QLineEdit()
        self.ed_notes = QTextEdit()
        lay = QFormLayout(self)
        lay.addRow("Instrument", self.ed_instrument)
        lay.addRow("Operator", self.ed_operator)
        lay.addRow("Sample ID", self.ed_sample)
        lay.addRow("Notes", self.ed_notes)

    def get_dict(self):
        return dict(instrument=self.ed_instrument.text(),
                    operator=self.ed_operator.text(),
                    sample_id=self.ed_sample.text(),
                    notes=self.ed_notes.toPlainText())

    def set_dict(self, d:dict):
        self.ed_instrument.setText(str(d.get("instrument","")))
        self.ed_operator.setText(str(d.get("operator","")))
        self.ed_sample.setText(str(d.get("sample_id","")))
        self.ed_notes.setPlainText(str(d.get("notes","")))
