"""Modal dialog displaying the full 3D model compatibility inspection report."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
)

from facial_mocap.model.structures import CompatibilityReport


class ModelReportDialog(QDialog):
    """Presents mesh geometry, morph targets, bones, materials, textures, and warnings."""

    def __init__(self, report: CompatibilityReport, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("3D Model Compatibility Report")
        self.resize(680, 520)

        layout = QVBoxLayout(self)
        header = QLabel(f"<b>{report.file_path}</b>")
        header.setWordWrap(True)
        layout.addWidget(header)

        text = QPlainTextEdit()
        text.setReadOnly(True)
        body = [report.to_text(), "", "Unique Morph Targets (" + str(len(report.unique_morph_targets)) + "):"]
        if report.unique_morph_targets:
            for i, name in enumerate(report.unique_morph_targets, 1):
                body.append(f"  {i:2d}. {name}")
        else:
            body.append("  (none)")

        if report.bones:
            body.append("")
            body.append(f"Skeleton Bones ({len(report.bones)}):")
            for b in report.bones:
                tag = " [facial]" if b.is_facial_bone else ""
                body.append(f"  - {b.name} (parent={b.parent_name}){tag}")

        if report.materials:
            body.append("")
            body.append(f"Materials ({len(report.materials)}):")
            for m in report.materials:
                tex_note = f", texture='{m.texture_path}' (found={m.texture_found})" if m.texture_path else ""
                body.append(f"  - {m.name}: diffuse={tuple(round(c, 2) for c in m.diffuse_color)}{tex_note}")

        text.setPlainText("\n".join(body))
        layout.addWidget(text)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        layout.addWidget(btns)
