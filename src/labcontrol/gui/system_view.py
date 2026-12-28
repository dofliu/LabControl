"""檢視工作區中的一個線性系統：極零點圖、極點與零點的表格，以及需要注意的事。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QSplitter, QVBoxLayout, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.apps.system_tool import summary
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.analysis_dialog import ChartView, fill_table, result_table
from labcontrol.gui.labels import Hint


class SystemView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._shown: NamedSystem | None = None
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.chart = ChartView()
        self.table = result_table()
        self.note = Hint()
        parts = QSplitter(Qt.Orientation.Vertical)
        parts.addWidget(self.chart)
        parts.addWidget(self.table)
        parts.setSizes([300, 200])
        parts.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(parts, 1)
        layout.addWidget(self.note)

    def show_system(self, item: NamedSystem | None, others: int = 0) -> None:
        """``others`` 是同時選取、但沒有顯示的系統個數。"""
        self.title.setText("" if item is None else visible(f"{item.name}：{item.describe()}"))
        if item is None:
            self.chart.show_chart(None)
            fill_table(self.table, (), ())
            self.note.show_text("")
            return
        try:
            found = summary(item.system)
        except LabControlError as error:
            self.chart.show_chart(None)
            fill_table(self.table, (), ())
            self.note.show_text(str(error), problem=True)
            return
        self.chart.show_chart(found.charts[0] if found.charts else None)
        self.chart.setVisible(bool(found.charts))
        fill_table(self.table, found.titles, found.rows)
        notes = list(found.notes)
        if others:
            notes.append(f"只顯示第一個選取的系統，另有 {others} 個")
        self.note.show_text("\n".join(notes))
