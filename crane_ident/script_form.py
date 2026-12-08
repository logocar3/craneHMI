"""Forms and process panels for the command-line scripts (used by ``igor_gui.py``).

``ScriptForm`` builds one field per option of an ``argparse`` parser (check box for flags, list for
choices, text otherwise; the parser's help is the tooltip), so the GUI always offers exactly what the
script accepts. ``ProcessPanel`` runs a command in a separate process and streams its output.
``ScriptPanel`` puts both together: form, command preview, Run/Stop, log and the output folder the
script reported.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Sequence

from PySide6 import QtCore, QtGui, QtWidgets

MUTED = "#6b6b6b"
# lines with which the scripts report where they wrote their results
OUTPUT_RE = re.compile(r"(?:[Rr]esults in|->)\s+(.+?)\s*$")


def open_path(path: Path | str) -> bool:
    """Open a file or folder with the system's default application."""
    p = Path(path)
    if not p.exists():
        return False
    return QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(p)))


def script_parser(path: Path) -> argparse.ArgumentParser:
    """``build_parser()`` of a script file, imported under a private module name."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_igor_script_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_parser()


def subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for a in parser._actions:                       # noqa: SLF001 (argparse has no public accessor)
        if isinstance(a, argparse._SubParsersAction):  # noqa: SLF001
            return dict(a.choices)
    return {}


def subcommand_help(parser: argparse.ArgumentParser) -> dict[str, str]:
    for a in parser._actions:                       # noqa: SLF001
        if isinstance(a, argparse._SubParsersAction):  # noqa: SLF001
            return {c.dest: c.help or "" for c in a._choices_actions}  # noqa: SLF001
    return {}


def _is_pathlike(action: argparse.Action) -> bool:
    if action.type is Path:
        return True
    d = action.default
    items = d if isinstance(d, (list, tuple)) else [d]
    return any(isinstance(x, (str, Path)) and ("/" in str(x) or "\\" in str(x)) for x in items)


class _Field:
    """One option of the parser and its widget."""

    def __init__(self, action: argparse.Action):
        self.action = action
        self.positional = not action.option_strings
        self.flag = isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction))  # noqa: SLF001
        self.option = max(action.option_strings, key=len) if action.option_strings else action.dest
        self.listy = action.nargs in ("+", "*")
        self.numeric = action.type in (int, float)
        self.paths = _is_pathlike(action)
        self.sep = "; " if (self.listy and self.paths) else " "
        self.browse: QtWidgets.QPushButton | None = None
        if self.flag:
            self.widget = QtWidgets.QCheckBox()
            self.widget.setChecked(bool(action.default) if isinstance(action, argparse._StoreFalseAction)  # noqa: SLF001
                                   else False)
        elif action.choices:
            self.widget = QtWidgets.QComboBox()
            if action.default is None:
                self.widget.addItem("(default)", None)
            for c in action.choices:
                self.widget.addItem(str(c), c)
            if action.default is not None:
                self.widget.setCurrentText(str(action.default))
        else:
            self.widget = QtWidgets.QLineEdit(self.default_text())
            if action.default is None:
                self.widget.setPlaceholderText("default" if not action.help or "default" not in action.help
                                               else action.help[action.help.index("default"):].strip("() "))
            if self.paths:
                self.browse = QtWidgets.QPushButton("…")
                self.browse.setFixedWidth(28)
                self.browse.setToolTip("Choose a folder" + (" (adds to the list)" if self.listy else ""))
                self.browse.clicked.connect(self._choose)
        self.widget.setToolTip(action.help or "")

    def default_text(self) -> str:
        d = self.action.default
        if d is None or d is argparse.SUPPRESS:
            return ""
        if isinstance(d, (list, tuple)):
            return self.sep.join(str(x) for x in d)
        return str(d)

    def _choose(self):
        start = self.items()[-1] if self.items() else str(Path.cwd())
        path = QtWidgets.QFileDialog.getExistingDirectory(self.widget, self.option, start)
        if not path:
            return
        path = str(Path(path))
        if self.listy and self.widget.text().strip():
            self.widget.setText(self.widget.text().strip() + self.sep + path)
        else:
            self.widget.setText(path)

    def items(self) -> list[str]:
        if not isinstance(self.widget, QtWidgets.QLineEdit):
            return []
        text = self.widget.text().strip()
        if not text:
            return []
        if not self.listy:
            return [text]
        if self.paths or ";" in text:
            return [t.strip() for t in text.split(";") if t.strip()]
        return text.split()

    def set_text(self, value: str | Sequence[str]):
        if isinstance(self.widget, QtWidgets.QLineEdit):
            self.widget.setText(self.sep.join(value) if isinstance(value, (list, tuple)) else str(value))

    def reset(self):
        if self.flag:
            self.widget.setChecked(False)
        elif isinstance(self.widget, QtWidgets.QComboBox):
            self.widget.setCurrentIndex(0 if self.action.default is None else
                                        self.widget.findText(str(self.action.default)))
        else:
            self.widget.setText(self.default_text())

    def check(self) -> str | None:
        """Error message, or None when the value parses."""
        if self.numeric:
            for t in self.items():
                try:
                    self.action.type(t)
                except ValueError:
                    return f"{self.option}: '{t}' is not a number"
        return None

    def argv(self) -> list[str]:
        """Command-line words; nothing when the value equals the default."""
        if self.flag:
            return [self.option] if self.widget.isChecked() else []
        if isinstance(self.widget, QtWidgets.QComboBox):
            v = self.widget.currentData()
            return [] if v is None or v == self.action.default else [self.option, str(v)]
        items = self.items()
        if not items or self.widget.text().strip() == self.default_text():
            return [items[0]] if (self.positional and items) else []
        return items if self.positional else [self.option] + items


class ScriptForm(QtWidgets.QWidget):
    """One field per option of ``parser`` (help options and sub-commands are left out)."""
    changed = QtCore.Signal()

    def __init__(self, parser: argparse.ArgumentParser, order: Sequence[str] = (), parent=None):
        super().__init__(parent)
        self.fields: dict[str, _Field] = {}
        lay = QtWidgets.QFormLayout(self)
        lay.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        actions = [a for a in parser._actions                                   # noqa: SLF001
                   if not isinstance(a, (argparse._HelpAction, argparse._SubParsersAction))]  # noqa: SLF001
        rank = {d: i for i, d in enumerate(order)}
        actions.sort(key=lambda a: rank.get(a.dest, len(rank)))
        for a in actions:
            f = _Field(a)
            self.fields[a.dest] = f
            label = QtWidgets.QLabel(f"<b>{html.escape(f.option.lstrip('-'))}</b>")
            label.setToolTip(a.help or "")
            box = QtWidgets.QWidget()
            vl = QtWidgets.QVBoxLayout(box)
            vl.setContentsMargins(0, 0, 0, 4)
            vl.setSpacing(1)
            hl = QtWidgets.QHBoxLayout()
            hl.addWidget(f.widget, 0 if f.flag else 1)
            if f.browse is not None:
                hl.addWidget(f.browse)
            if f.flag:
                hl.addStretch(1)
            vl.addLayout(hl)
            if a.help:
                hint = QtWidgets.QLabel(html.escape(a.help))
                hint.setWordWrap(True)
                hint.setStyleSheet(f"color: {MUTED}")
                vl.addWidget(hint)
            lay.addRow(label, box)
            sig = (f.widget.toggled if f.flag else f.widget.currentIndexChanged
                   if isinstance(f.widget, QtWidgets.QComboBox) else f.widget.textChanged)
            sig.connect(lambda *_: self.changed.emit())

    def argv(self) -> list[str]:
        pos = [w for f in self.fields.values() if f.positional for w in f.argv()]
        opt = [w for f in self.fields.values() if not f.positional for w in f.argv()]
        return pos + opt

    def errors(self) -> list[str]:
        return [e for f in self.fields.values() if (e := f.check())]

    def set(self, dest: str, value) -> bool:
        f = self.fields.get(dest)
        if f is None:
            return False
        if f.flag:
            f.widget.setChecked(bool(value))
        elif isinstance(f.widget, QtWidgets.QComboBox):
            i = f.widget.findText(str(value))
            if i >= 0:
                f.widget.setCurrentIndex(i)
        else:
            f.set_text(value)
        return True

    def reset(self):
        for f in self.fields.values():
            f.reset()


def _quote(word: str) -> str:
    return f'"{word}"' if (" " in word or not word) else word


class ProcessPanel(QtWidgets.QWidget):
    """Run one command at a time in its own process; stream the output to a log."""
    finished = QtCore.Signal(int)
    output_found = QtCore.Signal(str)

    def __init__(self, cwd: Path, parent=None):
        super().__init__(parent)
        self.cwd = Path(cwd)
        self.proc: QtCore.QProcess | None = None
        self.output: Path | None = None
        self._stopped = False
        self._t0 = 0.0
        self._partial = ""
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.status = QtWidgets.QLabel("idle")
        self.status.setStyleSheet(f"color: {MUTED}")
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(20000)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        lay.addWidget(self.status)
        lay.addWidget(self.log, 1)
        self.clock = QtCore.QTimer(self)
        self.clock.timeout.connect(self._tick)

    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning

    def start(self, argv: Sequence[str], program: str | None = None, label: str = "") -> bool:
        if self.running():
            self.log.appendPlainText("Already running; stop it first.")
            return False
        program = program or sys.executable
        self.output = None
        self._partial = ""
        self._stopped = False
        self.proc = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(self.cwd))
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(lambda e: self.log.appendPlainText(f"Process error: {e}"))
        shown = "python" if program == sys.executable else _quote(program)
        self.log.appendPlainText(f"$ {shown} " + " ".join(_quote(a) for a in argv))
        self._t0 = time.perf_counter()
        self.status.setText(f"running {label}".strip())
        self.clock.start(1000)
        self.proc.start(program, list(argv))
        return True

    def stop(self):
        if self.running():
            self._stopped = True
            self.log.appendPlainText("--- stopped by the user")
            if sys.platform == "win32":     # also end the worker processes of the script
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.processId())], capture_output=True)
            self.proc.kill()

    def _tick(self):
        if self.running():
            s = int(time.perf_counter() - self._t0)
            self.status.setText(f"running · {s // 60}:{s % 60:02d}")

    def _read(self):
        text = self._partial + bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        lines = text.replace("\r\n", "\n").split("\n")
        self._partial = lines.pop()
        for ln in lines:
            self.log.appendPlainText(ln)
            self._scan(ln)

    def _scan(self, line: str):
        m = OUTPUT_RE.search(line)
        if m:
            p = Path(m.group(1).strip().strip("'\""))
            if not p.is_absolute():
                p = self.cwd / p
            if p.is_dir():
                self.output = p
                self.output_found.emit(str(p))

    def _done(self, code: int, _status=None):
        if self._partial:
            self.log.appendPlainText(self._partial)
            self._scan(self._partial)
            self._partial = ""
        self.clock.stop()
        s = int(time.perf_counter() - self._t0)
        ok = "stopped" if self._stopped else ("finished" if code == 0 else f"failed (exit code {code})")
        self.status.setText(f"{ok} after {s // 60}:{s % 60:02d}")
        self.log.appendPlainText(f"--- {ok}")
        self.finished.emit(code)

    def kill(self):
        if self.running():
            self.proc.kill()
            self.proc.waitForFinished(2000)


class ScriptPanel(QtWidgets.QWidget):
    """A script's form, its command line, Run/Stop and the log of the run."""
    finished = QtCore.Signal(int)

    def __init__(self, script: Path, parser: argparse.ArgumentParser, prefix: Sequence[str] = (),
                 intro: str = "", order: Sequence[str] = (), cwd: Path | None = None, parent=None):
        super().__init__(parent)
        self.script = Path(script)
        self.prefix = list(prefix)
        lay = QtWidgets.QVBoxLayout(self)
        if intro:
            lab = QtWidgets.QLabel(intro)
            lab.setWordWrap(True)
            lab.setTextFormat(QtCore.Qt.RichText)
            lay.addWidget(lab)
        self.form = ScriptForm(parser, order)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.form)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(scroll)
        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        self.cmd = QtWidgets.QLineEdit()
        self.cmd.setReadOnly(True)
        self.cmd.setToolTip("The command that Run executes (copy it to run it in a terminal)")
        bl.addWidget(self.cmd)
        row = QtWidgets.QHBoxLayout()
        self.b_run = QtWidgets.QPushButton("Run")
        self.b_run.setDefault(True)
        self.b_run.clicked.connect(self.run)
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.clicked.connect(lambda: self.proc.stop())
        self.b_stop.setEnabled(False)
        b_copy = QtWidgets.QPushButton("Copy command")
        b_copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.cmd.text()))
        b_reset = QtWidgets.QPushButton("Defaults")
        b_reset.clicked.connect(self.form.reset)
        self.b_out = QtWidgets.QPushButton("Open output folder")
        self.b_out.setEnabled(False)
        self.b_out.clicked.connect(lambda: open_path(self.proc.output) if self.proc.output else None)
        for b in (self.b_run, self.b_stop, b_copy, b_reset):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.b_out)
        self.extra_row = row
        bl.addLayout(row)
        self.proc = ProcessPanel(cwd or self.script.parent)
        bl.addWidget(self.proc, 1)
        split.addWidget(bottom)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        lay.addWidget(split, 1)
        self.form.changed.connect(self._update_cmd)
        self.proc.finished.connect(self._finished)
        self.proc.output_found.connect(lambda _p: self.b_out.setEnabled(True))
        self._update_cmd()

    def argv(self) -> list[str]:
        return [self.script.name] + self.prefix + self.form.argv()

    def _update_cmd(self):
        self.cmd.setText("python " + " ".join(_quote(a) for a in self.argv()))

    def run(self) -> bool:
        errs = self.form.errors()
        if errs:
            self.proc.log.appendPlainText("Not started: " + "; ".join(errs))
            return False
        argv = [str(self.script)] + self.prefix + self.form.argv()
        if self.proc.start(argv, label=" ".join([self.script.stem] + self.prefix)):
            self.b_run.setEnabled(False)
            self.b_stop.setEnabled(True)
            self.b_out.setEnabled(False)
            return True
        return False

    def _finished(self, code: int):
        self.b_run.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.b_out.setEnabled(self.proc.output is not None)
        self.finished.emit(code)


__all__ = ["ProcessPanel", "ScriptForm", "ScriptPanel", "open_path", "script_parser", "subcommand_help",
           "subcommands"]
