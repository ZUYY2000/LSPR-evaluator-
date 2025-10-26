# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 18:56:30 2025

@author: Zu Yangyue
"""

# -*- coding: utf-8 -*-
# tasks/import_task.py
from __future__ import annotations

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import h5py

from PyQt5.QtCore import QObject, pyqtSignal

# 复用公共读取/转换工具
from converters.file_readers import (
    parse_raw_light_source,
    load_time_series,
    load_matrix_any,
)
from converters.pump_plan_io import std_to_internal


class ImportTask(QObject):
    """
    后台导入任务：
    - 解析 Raw Light / Time Series / Spectra Matrix
    - 解析 Pump Plan（标准CSV -> 内部格式）
    - 写入 HDF5 (/data/* 与 /metadata/pump_plan)
    """
    progress = pyqtSignal(int, str)
    error = pyqtSignal(str)
    finished = pyqtSignal(dict)
    cancelled = pyqtSignal()

    def __init__(self, ctx: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    # ---------- HDF5 写入工具 ----------
    def _write_1d(self, f: h5py.File, path: str, data: np.ndarray, dtype, attrs: Dict[str, Any]):
        tmp = path + "_tmp"
        if tmp in f:
            del f[tmp]
        dset = f.create_dataset(tmp, data=data.astype(dtype), compression="gzip")
        for k, v in attrs.items():
            try:
                if isinstance(v, (list, tuple)):
                    v = np.array([str(x) for x in v], dtype=h5py.string_dtype('utf-8'))
                elif isinstance(v, str):
                    v = np.string_(v)
                dset.attrs[k] = v
            except Exception:
                pass
        if path in f:
            del f[path]
        f.move(tmp, path)

    def _write_2d(self, f: h5py.File, path: str, data: np.ndarray, dtype, attrs: Dict[str, Any]):
        tmp = path + "_tmp"
        if tmp in f:
            del f[tmp]
        dset = f.create_dataset(tmp, data=data.astype(dtype), compression="gzip")
        for k, v in attrs.items():
            try:
                if isinstance(v, (list, tuple)):
                    v = np.array([str(x) for x in v], dtype=h5py.string_dtype('utf-8'))
                elif isinstance(v, str):
                    v = np.string_(v)
                dset.attrs[k] = v
            except Exception:
                pass
        if path in f:
            del f[path]
        f.move(tmp, path)

    def _write_pump_plan(self, f: h5py.File, df_pp: pd.DataFrame, imported_from: str, coerce_colors: bool):
        path = "/metadata/pump_plan"
        tmp = path + "_tmp"
        if tmp in f:
            del f[tmp]

        # 内部列顺序：让上层传入的 df_pp 已经对齐；这里仅字符串化写入
        df = df_pp.copy()
        arr = df.astype(str).to_numpy()
        dt = h5py.string_dtype('utf-8', None)

        dset = f.create_dataset(tmp, data=arr.astype(dt), compression="gzip")
        # 尝试把列名也写到 attrs["columns"]
        try:
            cols = list(df.columns)
            dset.attrs["columns"] = np.array(cols, dtype=h5py.string_dtype('utf-8'))
        except Exception:
            pass
        dset.attrs["cleaned_by"] = np.string_("std_to_internal")
        dset.attrs["imported_from"] = np.string_(imported_from or "")
        dset.attrs["coerce_colors"] = bool(coerce_colors)

        # 兼容：把 JSON 放在 /metadata.attrs["pump_plan"]（不强制）
        try:
            import json
            payload = {"rows": df.to_dict(orient="records")}
            f.require_group("/metadata").attrs["pump_plan"] = json.dumps(payload, ensure_ascii=False)
        except Exception:
            pass

        if path in f:
            del f[path]
        f.move(tmp, path)

    # ---------- 主流程 ----------
    def run(self):
        try:
            h5_path: str = self.ctx["h5_path"]
            raw_light_csv: str = self.ctx["raw_light_csv"]
            time_csv: str = self.ctx["time_csv"]
            pump_csv: str = self.ctx["pump_csv"]
            ext_path: Optional[str] = self.ctx.get("ext_path", None)
            fix = self.ctx.get("fix", {})
            prepend_zero = bool(fix.get("prepend_zero", True))
            align_strategy = fix.get("align_strategy", "trim")
            coerce_colors = bool(fix.get("coerce_colors", True))

            if self._cancel:
                self.cancelled.emit()
                return

            self.progress.emit(2, "Parsing Raw Light Source…")
            wl, I0, D = parse_raw_light_source(raw_light_csv)
            if self._cancel:
                self.cancelled.emit()
                return

            self.progress.emit(6, "Parsing Time Series…")
            time_arr = load_time_series(time_csv, prepend_zero_if_needed=prepend_zero)
            if self._cancel:
                self.cancelled.emit()
                return

            X_mat = None
            used_ext = False
            if ext_path:
                self.progress.emit(9, "Loading spectra matrix…")
                X_mat = load_matrix_any(ext_path)
                # 对齐波长维度
                if X_mat.shape[1] != wl.size:
                    nmin = min(X_mat.shape[1], wl.size)
                    X_mat = X_mat[:, :nmin]
                    wl = wl[:nmin]
                    I0 = I0[:nmin]
                    D = D[:nmin]
                # 时间长度对齐（trim/pad）
                dt = X_mat.shape[0] - time_arr.size
                if dt == 1 and align_strategy == "trim":
                    X_mat = X_mat[:time_arr.size, :]
                elif dt == -1 and align_strategy == "pad":
                    pad = np.full((1, X_mat.shape[1]), np.nan, dtype=np.float32)
                    X_mat = np.vstack([X_mat, pad])
                used_ext = True

            self.progress.emit(12, "Parsing Pump Plan (standard)…")
            df_std = pd.read_csv(pump_csv)
            df_pp = std_to_internal(df_std)

            if coerce_colors and "color" in df_pp.columns:
                try:
                    import matplotlib.colors as mcolors
                    def ok_hex(s):
                        try:
                            mcolors.to_rgba(s)
                            return True
                        except Exception:
                            return False
                    df_pp["color"] = df_pp["color"].apply(lambda s: s if ok_hex(str(s)) else "#cccccc")
                except Exception:
                    pass

            if self._cancel:
                self.cancelled.emit()
                return

            self.progress.emit(20, "Opening HDF5…")
            with h5py.File(h5_path, "a") as f:
                self.progress.emit(28, "Writing /data/wavelengths …")
                self._write_1d(f, "/data/wavelengths", wl, np.float64, {
                    "columns": ["wavelength_nm"], "units": "nm", "source_path": raw_light_csv
                })
                if self._cancel:
                    self.cancelled.emit()
                    return

                self.progress.emit(34, "Writing /data/light_intensity (I0)…")
                self._write_1d(f, "/data/light_intensity", I0, np.float32, {
                    "columns": ["I0"], "units": "a.u.", "source_path": raw_light_csv
                })
                if self._cancel:
                    self.cancelled.emit()
                    return

                self.progress.emit(40, "Writing /data/dark_intensity (D)…")
                self._write_1d(f, "/data/dark_intensity", D, np.float32, {
                    "columns": ["D"], "units": "a.u.", "source_path": raw_light_csv
                })
                if self._cancel:
                    self.cancelled.emit()
                    return

                self.progress.emit(46, "Writing /data/time_series …")
                self._write_1d(f, "/data/time_series", time_arr, np.float64, {
                    "columns": ["time_s"], "units": "s", "source_path": time_csv, "prepend_zero": bool(prepend_zero)
                })
                if self._cancel:
                    self.cancelled.emit()
                    return

                if X_mat is not None:
                    self.progress.emit(58, "Processing spectra matrix…")
                    if used_ext:
                        self.progress.emit(66, "Computing intensity from extinction + I0/D …")
                        with np.errstate(over='ignore', invalid='ignore'):
                            ten_pow = np.power(10.0, -X_mat.astype(np.float64))
                            base = (I0 - D).astype(np.float64)[None, :]
                            I = D.astype(np.float64)[None, :] + base * ten_pow
                            I = np.where(np.isfinite(I), I, np.nan).astype(np.float32)
                        self._write_2d(f, "/data/intensity", I, np.float32, {
                            "units": "a.u.", "source": "computed(ext+I0+D)", "align_strategy": str(align_strategy)
                        })
                        self.progress.emit(72, "Writing /data/raw_spectra_extinction …")
                        self._write_2d(f, "/data/raw_spectra_extinction", X_mat, np.float32, {
                            "units": "a.u.", "note": "as provided"
                        })
                    else:
                        self.progress.emit(66, "Writing /data/intensity …")
                        self._write_2d(f, "/data/intensity", X_mat, np.float32, {
                            "units": "a.u.", "source": "device", "align_strategy": str(align_strategy)
                        })
                if self._cancel:
                    self.cancelled.emit()
                    return

                self.progress.emit(82, "Writing /metadata/pump_plan …")
                self._write_pump_plan(f, df_pp, pump_csv, coerce_colors)

            if self._cancel:
                self.cancelled.emit()
                return

            summary = {
                "n_time": int(time_arr.size),
                "n_wl": int(wl.size),
                "used_ext": bool(X_mat is not None and used_ext),
                "computed_intensity": bool(X_mat is not None and used_ext),
                "align_strategy": str(align_strategy),
                "prepend_zero": bool(prepend_zero),
                "pump_rows": int(len(df_pp)),
                "h5": h5_path,
            }
            self.progress.emit(100, "Done.")
            self.finished.emit(summary)

        except Exception as e:
            self.error.emit(str(e))
