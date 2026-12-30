"""一排放不下就自动换行的布局。窗口窄、屏幕小、文字放大时，按钮不会被挤出去。"""
from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout


class Flow(QLayout):
    def __init__(self, parent=None, gap=5):
        super().__init__(parent)
        self.items, self.gap = [], gap

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        m = self.contentsMargins()
        size = QSize()
        for i in self.items:
            size = size.expandedTo(i.minimumSize())
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _arrange(self, rect, move):
        """从左到右排，放不下就换行。返回总高度。"""
        m = self.contentsMargins()
        left, right = rect.x() + m.left(), rect.right() - m.right()
        x, y = left, rect.y() + m.top()
        row = []

        def place():
            high = max((s.height() for _, _, s in row), default=0)
            if move:
                for item, at, s in row:                      # 同一排的上下居中
                    item.setGeometry(QRect(QPoint(at, y + (high - s.height()) // 2), s))
            return high
        for item in self.items:
            s = item.sizeHint()
            if row and x + s.width() > right + 1:
                y += place() + self.gap
                x, row = left, []
            row.append((item, x, s))
            x += s.width() + self.gap
        return y + place() + m.bottom() - rect.y()
