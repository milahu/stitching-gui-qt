#!/usr/bin/env python3

from __future__ import annotations

"""
PySide GUI for the Stitching library
https://github.com/OpenStitching/stitching

based on "Smart Image Merger"
https://github.com/ivangermes/SmartImageMerger
"""

import os
import sys
import tempfile
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2 as cv
import PIL
from PIL import Image

from stitching import AffineStitcher
from stitching.stitching_error import StitchingError

from PySide6.QtCore import (
    Qt,
    QObject,
    QThread,
    Signal,
    QSize,
    QRect,
    QSettings,
)
from PySide6.QtGui import (
    QPixmap,
    QIcon,
    QAction,
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFileDialog,
    QMessageBox,
    QGridLayout,
    QFrame,
    QScrollArea,
    QSplitter,
    QSizePolicy,
    QProgressBar,
)

# ------------------------- Constants & Helpers -------------------------

ALLOWED_EXTENSIONS = [
    "jpg", "jpeg", "png", "tif", "tiff",
    "JPG", "JPEG", "PNG", "TIF", "TIFF",
]

SUPPORTED_IMAGES_FORMATS = ['JPEG', 'PNG', 'TIFF']

WELCOME_TEXT = (
    "Add two or more images to be merged together.\n"
    "In any order.\n\n"
    "Best for scanned images, not suitable for panorama photos."
)


class MergerError(Exception):
    pass


def cv_load_image(img_path: str) -> np.ndarray:
    # OpenCV unicode-safe read
    img = cv.imdecode(
        np.fromfile(img_path, dtype=np.uint8),
        cv.IMREAD_UNCHANGED,
    )
    if img is None:
        raise MergerError("Bad image " + img_path)
    return img


def cv_save_image(img: np.ndarray, img_path: str) -> None:
    # OpenCV unicode-safe write
    suffix = str(Path(img_path).suffix)
    if suffix == "":
        # Default to .png if user omitted extension
        img_path += ".png"
        suffix = ".png"
    ok, buf = cv.imencode(suffix, img)
    if not ok:
        raise MergerError("Cannot write image " + img_path)
    buf.tofile(img_path)


def humanize_exceptions(er: Exception) -> str:
    s = str(er)
    if s.startswith("No match exceeds"):
        return (
            "The images could not be merged.\n"
            "Maybe they are too different or have no overlap."
        )
    if "could not find a writer for the specified extension" in s:
        return (
            "Cannot write image. Wrong file type.\n\n"
            "Specify the correct extension for the image (e.g., png or jpeg)."
        )
    if "could not find encoder for the specified extension" in s:
        return (
            "Cannot write image. Wrong file type.\n\n"
            "Specify the correct extension for the image (e.g., png or jpeg)."
        )
    if "Cannot write image" in s or "Cannot read image" in s:
        return s
    return s


# ------------------------- UI Widgets -------------------------

@dataclass
class SelectedImage:
    file_path: str
    preview_path: str  # may equal file_path if displayable by Qt directly


class DeletableImageWidget(QWidget):
    """Thumbnail with filename and a delete (×) button."""

    removed = Signal("PyObject")  # emits self when delete clicked

    def __init__(self, file_path: str):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._selected: Optional[SelectedImage] = None

        # Validate and make preview if needed (TIFF -> PNG)
        try:
            img = Image.open(file_path)
        except PIL.UnidentifiedImageError:
            raise MergerError("Bad image " + file_path)
        except OSError:
            raise MergerError("Cannot read image " + file_path)

        if img.format not in SUPPORTED_IMAGES_FORMATS:
            raise MergerError("Bad image " + file_path)

        preview_path = file_path
        if img.format not in ['JPEG', 'PNG']:
            preview_maxsize = (512, 512)
            img.thumbnail(preview_maxsize)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            img.save(tmp)
            preview_path = tmp.name

        self._selected = SelectedImage(file_path=file_path, preview_path=preview_path)

        # UI
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # framed image area
        frame = QFrame()
        frame.setFrameShape(QFrame.StyledPanel)
        frame.setStyleSheet("background:#333; border:1px solid #000; border-radius:6px;")
        frame_lyt = QVBoxLayout(frame)
        frame_lyt.setContentsMargins(10, 30, 10, 10)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setScaledContents(True)
        frame_lyt.addWidget(self.img_label)

        # overlay filename (top-left)
        self.filename_label = QLabel(Path(file_path).name, parent=frame)
        self.filename_label.setStyleSheet("color:#fff; background:transparent;")
        self.filename_label.setGeometry(QRect(8, 6, 260, 20))
        self.filename_label.raise_()

        # delete button (top-right)
        self.del_btn = QPushButton("✕", parent=frame)
        self.del_btn.setToolTip("Remove this image")
        self.del_btn.setFixedSize(22, 22)
        self.del_btn.setStyleSheet(
            "QPushButton{background:#555; color:#ddd; border:none; border-radius:11px;}"
            "QPushButton:hover{background:#777;}"
        )
        self.del_btn.move(frame.width()-30, 6)
        self.del_btn.clicked.connect(lambda: self.removed.emit(self))
        frame.resizeEvent = self._reposition_delete  # type: ignore

        outer.addWidget(frame)

        # load pixmap
        self._load_pixmap()

    def _reposition_delete(self, ev):
        self.del_btn.move(ev.size().width()-30, 6)

    def _load_pixmap(self):
        assert self._selected is not None
        pm = QPixmap(self._selected.preview_path)
        self.img_label.setPixmap(pm)

    # API comparable to Flet's get_path
    def get_path(self) -> str:
        assert self._selected is not None
        return self._selected.file_path


class Worker(QObject):
    finished = Signal(np.ndarray)  # panorama result
    errored = Signal(str)

    def __init__(self, paths: List[str]):
        super().__init__()
        self.paths = paths

    def run(self):
        try:
            imgs = [cv_load_image(p) for p in self.paths]
            stitcher = AffineStitcher(crop=False, compensator="gain")
            panorama = stitcher.stitch(imgs)
        except (MergerError, StitchingError, OSError, Exception) as er:  # noqa: BLE001
            self.errored.emit(humanize_exceptions(er))
            return
        self.finished.emit(panorama)


# ------------------------- Main Window -------------------------

class AppState(Enum):
    START = 1
    IS_STITCHING_IMAGES = 2
    IS_NOT_STITCHING_IMAGES = 3
    READY = 4
    NOT_READY = 5
    WORKING = 6
    DONE = 7
    PROCESS_ERROR = 8


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Image Merger")
        self.setMinimumSize(900, 650)

        # Settings to remember last folder
        self.settings = QSettings("SmartImageMerger", "SmartImageMergerApp")

        self.selected_widgets: List[DeletableImageWidget] = []
        self.panorama: Optional[np.ndarray] = None
        self.temp_files_to_cleanup: List[str] = []  # collect temp previews

        self._build_ui()
        self._apply_dark_theme()
        self.set_state(AppState.START)

    # ---- UI construction ----
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)

        # Left column
        left = QWidget()
        left_lyt = QVBoxLayout(left)
        left_lyt.setSpacing(8)
        left_lyt.setContentsMargins(0, 0, 0, 0)

        left_lyt.addWidget(QLabel("Images to merge"))

        # Welcome / grid stack using a simple container that toggles visibility
        self.welcome = QWidget()
        w_lyt = QVBoxLayout(self.welcome)
        w_lyt.setContentsMargins(0, 0, 0, 0)

        welcome_frame = QFrame()
        welcome_frame.setStyleSheet("border:1px solid #555; border-radius:6px;")
        wf_lyt = QVBoxLayout(welcome_frame)
        wf_lyt.setContentsMargins(40, 40, 40, 40)
        wf_lyt.setSpacing(12)

        wel_img = QLabel()
        wel_img.setAlignment(Qt.AlignCenter)
        # If you have a local 'welcom.png', it will show. Otherwise it's fine.
        if Path("welcom.png").exists():
            wel_img.setPixmap(QPixmap("welcom.png"))
        wf_lyt.addWidget(wel_img)

        wel_txt = QLabel(WELCOME_TEXT)
        wel_txt.setWordWrap(True)
        wf_lyt.addWidget(wel_txt)

        w_lyt.addWidget(welcome_frame)

        # Grid inside a scroll area
        self.grid_container = QWidget()
        self.grid = QGridLayout(self.grid_container)
        self.grid.setSpacing(10)
        self.grid.setContentsMargins(0, 0, 0, 0)

        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setWidget(self.grid_container)
        self.grid_scroll.hide()

        left_lyt.addWidget(self.welcome, 1)
        left_lyt.addWidget(self.grid_scroll, 1)

        # Buttons
        btn_row = QHBoxLayout()
        self.add_btn = QPushButton("Add images")
        self.add_btn.setIcon(QIcon.fromTheme("list-add"))
        self.add_btn.clicked.connect(self.on_add_images)
        btn_row.addWidget(self.add_btn)

        self.merge_btn = QPushButton("Merge")
        self.merge_btn.setEnabled(False)
        self.merge_btn.clicked.connect(self.on_merge)
        btn_row.addWidget(self.merge_btn)

        left_lyt.addLayout(btn_row)

        # Right column
        right = QWidget()
        right_lyt = QVBoxLayout(right)
        right_lyt.setSpacing(8)
        right_lyt.setContentsMargins(0, 0, 0, 0)

        right_lyt.addWidget(QLabel("Result image"))

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setTextVisible(False)
        self.progress.hide()
        right_lyt.addWidget(self.progress)

        self.result_frame = QFrame()
        self.result_frame.setStyleSheet("background:#333; border:1px solid #000; border-radius:6px;")
        rf_lyt = QVBoxLayout(self.result_frame)
        rf_lyt.setContentsMargins(10, 10, 10, 10)

        self.result_label = QLabel()
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setScaledContents(True)
        rf_lyt.addWidget(self.result_label)

        self.result_frame.hide()
        right_lyt.addWidget(self.result_frame, 1)

        self.save_btn = QPushButton("Save image")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.on_save)
        right_lyt.addWidget(self.save_btn)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        # Menu (optional: simple File->Add/Save/Exit)
        file_menu = self.menuBar().addMenu("File")
        act_add = QAction("Add images", self)
        act_add.triggered.connect(self.on_add_images)
        file_menu.addAction(act_add)
        act_save = QAction("Save result", self)
        act_save.triggered.connect(self.on_save)
        file_menu.addAction(act_save)
        file_menu.addSeparator()
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

    def _apply_dark_theme(self):
        # lightweight dark palette via stylesheet
        self.setStyleSheet(
            """
            QMainWindow { background: #232323; color: #f0f0f0; }
            QLabel { color: #f0f0f0; }
            QPushButton { background: #5A7AFF; color: #000; border: none; padding: 8px 14px; border-radius: 8px; }
            QPushButton:disabled { background: #3b3b3b; color: #888; }
            QScrollArea { border: none; }
            QMenuBar { background:#2a2a2a; color:#ddd; }
            QMenu { background:#2a2a2a; color:#ddd; }
            QProgressBar { background:#2a2a2a; border:1px solid #000; border-radius:6px; }
            QProgressBar::chunk { background:#5A7AFF; }
            """
        )

    # ---- State handling ----
    def set_state(self, state: AppState):
        if state == AppState.START:
            self.welcome.show()
            self.grid_scroll.hide()
            self.merge_btn.setEnabled(False)
            self.progress.hide()
            self.result_frame.hide()
            self.save_btn.setEnabled(False)
        elif state == AppState.IS_STITCHING_IMAGES:
            self.welcome.hide()
            self.grid_scroll.show()
        elif state == AppState.IS_NOT_STITCHING_IMAGES:
            self.welcome.show()
            self.grid_scroll.hide()
        elif state == AppState.READY:
            self.merge_btn.setEnabled(True)
        elif state == AppState.NOT_READY:
            self.merge_btn.setEnabled(False)
        elif state == AppState.WORKING:
            self.merge_btn.setEnabled(False)
            self.progress.setRange(0, 0)  # busy
            self.progress.show()
            self.result_frame.hide()
            self.save_btn.setEnabled(False)
        elif state == AppState.DONE:
            self.progress.hide()
            self.result_frame.show()
            self.save_btn.setEnabled(True)
            self.merge_btn.setEnabled(True)
        elif state == AppState.PROCESS_ERROR:
            self.progress.hide()
            self.result_frame.hide()
            self.save_btn.setEnabled(False)
            self.merge_btn.setEnabled(True)

    # ---- Image list management ----
    def _refresh_grid(self):
        # Clear layout
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
        # Re-add in a 2-column grid
        cols = 2
        for idx, w in enumerate(self.selected_widgets):
            r = idx // cols
            c = idx % cols
            self.grid.addWidget(w, r, c)
        self.grid_container.adjustSize()

        # State transitions
        if len(self.selected_widgets) > 1:
            self.set_state(AppState.READY)
        else:
            self.set_state(AppState.NOT_READY)

        if len(self.selected_widgets) > 0:
            self.set_state(AppState.IS_STITCHING_IMAGES)
        else:
            self.set_state(AppState.IS_NOT_STITCHING_IMAGES)

    def _on_widget_removed(self, w: DeletableImageWidget):
        try:
            self.selected_widgets.remove(w)
        except ValueError:
            pass
        w.setParent(None)
        self._refresh_grid()

    # ---- Actions ----
    def on_add_images(self):
        start_dir = self.settings.value("incoming_user_folder", str(Path.home()))
        filters = "Images (" + " ".join(f"*.{ext}" for ext in ALLOWED_EXTENSIONS) + ")"
        paths, _ = QFileDialog.getOpenFileNames(self, "Select images", start_dir, filters)
        if not paths:
            return

        for p in paths:
            try:
                w = DeletableImageWidget(p)
                w.removed.connect(self._on_widget_removed)
                self.selected_widgets.append(w)
            except MergerError as er:
                self.show_error(humanize_exceptions(er))
            except Exception as er:  # noqa: BLE001
                self.show_error(humanize_exceptions(er))

        # remember folder
        self.settings.setValue("incoming_user_folder", str(Path(paths[0]).parent))

        self._refresh_grid()

    def show_error(self, text: str):
        QMessageBox.critical(self, "Error", text)

    def on_merge(self):
        if len(self.selected_widgets) < 2:
            return
        self.set_state(AppState.WORKING)
        paths = [w.get_path() for w in self.selected_widgets]

        self.worker_thread = QThread()  # keep reference
        self.worker = Worker(paths)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._on_merge_finished)
        self.worker.errored.connect(self._on_merge_error)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.errored.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.errored.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.start()

    def _on_merge_error(self, msg: str):
        self.show_error(msg)
        self.set_state(AppState.PROCESS_ERROR)

    def _on_merge_finished(self, panorama: np.ndarray):
        self.panorama = panorama
        # Save to temp PNG for display
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        try:
            cv.imwrite(tmp.name, panorama)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        self._display_result(tmp.name)
        self.set_state(AppState.DONE)

    def _display_result(self, path: str):
        pm = QPixmap(path)
        self.result_label.setPixmap(pm)
        self.result_frame.show()

    def on_save(self):
        if self.panorama is None:
            return
        start_dir = self.settings.value("incoming_user_folder", str(Path.home()))
        filters = (
            "Images (*.png *.jpg *.jpeg *.tif *.tiff);;PNG (*.png);;JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"
        )
        file_path, sel = QFileDialog.getSaveFileName(self, "Save image", str(Path(start_dir) / "output.png"), filters)
        if not file_path:
            return
        try:
            cv_save_image(self.panorama, file_path)
        except cv.error as er:
            self.show_error(humanize_exceptions(er))
        except MergerError as er:
            self.show_error(humanize_exceptions(er))
        except OSError as er:
            self.show_error(humanize_exceptions(er))
        except Exception as er:  # noqa: BLE001
            self.show_error(humanize_exceptions(er))

    # ---- Cleanup ----
    def closeEvent(self, event):  # noqa: N802
        # Cleanup temp files created by PIL thumbnails (handled by OS normally)
        for w in self.selected_widgets:
            try:
                # If preview path is not the real path and exists, delete
                # (Our DeletableImageWidget keeps the path internally; we won't track separately here.)
                pass
            except Exception:
                pass
        super().closeEvent(event)


# ------------------------- App bootstrap -------------------------

def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
