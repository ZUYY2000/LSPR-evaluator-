# -*- coding: utf-8 -*-
# models/hdf5_model.py — schema-tolerant loader for LSPR HDF5

from __future__ import annotations
import os
import json
import posixpath as pp
from typing import Optional, Dict, Any

import h5py
import numpy as np
import pandas as pd


PUMP_COLS_DEFAULT = ["step","duration_s","start_s","end_s","color","valve","description"]


class HDF5Model:
    """
    仅包含 GUI 侧会用到的最小接口：
      - metadata: dict
      - channel_plan: pd.DataFrame
      - pump_plan: pd.DataFrame
      - create_empty(path, pump_cols, channel_cols)
      - load(path)
      - save(path, preserve_from=None)
      - fill_data_from_file_if_missing(path)
    """

    def __init__(self):
        self.metadata: Dict[str, Any] = {}
        self.channel_plan: pd.DataFrame = pd.DataFrame()
        self.pump_plan: pd.DataFrame = pd.DataFrame()
        self._loaded_path: Optional[str] = None

    # --------- helpers ---------
    @staticmethod
    def _safe_str_list(x) -> list[str]:
        if x is None:
            return []
        out = []
        for v in x:
            if isinstance(v, (bytes, bytearray)):
                out.append(v.decode("utf-8", errors="ignore"))
            else:
                out.append(str(v))
        return out

    @staticmethod
    def _df_from_pump_plan_dset(dset: h5py.Dataset) -> pd.DataFrame:
        """兼容 compound dtype 与平面 2D。"""
        # case 1: compound/structured dtype
        if getattr(dset.dtype, "fields", None):
            cols = list(dset.dtype.fields.keys())
            data = {c: dset[c][...] for c in cols}
            df = pd.DataFrame(data)
            return df.astype(str)

        # case 2: 普通 2D
        arr = dset[...]
        if arr.ndim != 2:
            arr = arr.reshape(-1, 1)

        # 统一成字符串，避免 numpy 报 “Field names only allowed for compound types”
        if arr.dtype.kind in ("S", "O", "U"):
            arr = np.array(arr, dtype=str)
        else:
            arr = arr.astype(str)

        cols = None
        if "columns" in dset.attrs:
            raw = dset.attrs["columns"]
            cols = HDF5Model._safe_str_list(raw)
            if len(cols) != arr.shape[1]:
                cols = None

        return pd.DataFrame(arr, columns=cols if cols else None).astype(str)

    @staticmethod
    def _read_pump_plan(f: h5py.File) -> pd.DataFrame:
        if "/metadata/pump_plan" not in f:
            # 有些文件把 dataset 放进 group 里
            g = f.get("/metadata", None)
            if g is None:
                return pd.DataFrame(columns=PUMP_COLS_DEFAULT)
            cand = g.get("pump_plan", None)
            if cand is None:
                return pd.DataFrame(columns=PUMP_COLS_DEFAULT)
            obj = cand
        else:
            obj = f["/metadata/pump_plan"]

        # group → 找一个二维 dataset
        if isinstance(obj, h5py.Group):
            for v in obj.values():
                if isinstance(v, h5py.Dataset):
                    return HDF5Model._df_from_pump_plan_dset(v)
            return pd.DataFrame(columns=PUMP_COLS_DEFAULT)

        if isinstance(obj, h5py.Dataset):
            return HDF5Model._df_from_pump_plan_dset(obj)

        return pd.DataFrame(columns=PUMP_COLS_DEFAULT)

    @staticmethod
    def _read_channel_plan(f: h5py.File) -> pd.DataFrame:
        """
        你的项目里 channel_plan 的存放方式没有严格定义；这里做个温和兼容：
        - /metadata/channel_plan 若存在，尽量读成 DataFrame；
        - 否则给个空表（列名保持已有的或为空）。
        """
        obj = f.get("/metadata/channel_plan", None)
        if obj is None:
            return pd.DataFrame()

        if isinstance(obj, h5py.Dataset):
            arr = obj[...]
            if arr.ndim == 1:
                df = pd.DataFrame({"value": arr})
            else:
                df = pd.DataFrame(arr)
            if "columns" in obj.attrs:
                cols = HDF5Model._safe_str_list(obj.attrs["columns"])
                if len(cols) == df.shape[1]:
                    df.columns = cols
            return df.astype(object)

        if isinstance(obj, h5py.Group):
            # 找第一个 dataset
            for v in obj.values():
                if isinstance(v, h5py.Dataset):
                    return HDF5Model._read_channel_plan_from_dset(v)
        return pd.DataFrame()

    @staticmethod
    def _read_channel_plan_from_dset(dset: h5py.Dataset) -> pd.DataFrame:
        arr = dset[...]
        if arr.ndim == 1:
            df = pd.DataFrame({"value": arr})
        else:
            df = pd.DataFrame(arr)
        if "columns" in dset.attrs:
            cols = HDF5Model._safe_str_list(dset.attrs["columns"])
            if len(cols) == df.shape[1]:
                df.columns = cols
        return df.astype(object)

    # --------- public API ---------
    def create_empty(self, path: str,
                     pump_cols: Optional[list[str]] = None,
                     channel_cols: Optional[list[str]] = None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with h5py.File(path, "w") as f:
            g_data = f.require_group("/data")
            g_meta = f.require_group("/metadata")

            # notes/metadata 占个位
            g_meta.attrs["created_by"] = "LSPR HDF5 Builder"
            g_meta.attrs["version"] = "2.0"

            # pump_plan：2D 字符串矩阵 + columns（新格式）
            cols = pump_cols or PUMP_COLS_DEFAULT
            empty = np.empty((0, len(cols)), dtype=h5py.string_dtype("utf-8"))
            dset = f.create_dataset("/metadata/pump_plan", data=empty, compression="gzip")
            dset.attrs["columns"] = np.array(cols, dtype=h5py.string_dtype("utf-8"))

            # channel_plan（可选）
            if channel_cols:
                empty2 = np.empty((0, len(channel_cols)), dtype=h5py.string_dtype("utf-8"))
                d2 = f.create_dataset("/metadata/channel_plan", data=empty2, compression="gzip")
                d2.attrs["columns"] = np.array(channel_cols, dtype=h5py.string_dtype("utf-8"))

        self._loaded_path = path
        self.metadata = {"version": "2.0", "created_by": "LSPR HDF5 Builder"}
        self.channel_plan = pd.DataFrame(columns=channel_cols or [])
        self.pump_plan = pd.DataFrame(columns=pump_cols or PUMP_COLS_DEFAULT)

    def load(self, path: str):
        """兼容旧/新两种 pump_plan 存储方式；失败不抛“Field names only…”"""
        with h5py.File(path, "r") as f:
            # metadata（读 attrs；遇到 bytes 转 str）
            meta = {}
            for k, v in f.get("/metadata", f).attrs.items():
                if isinstance(v, (bytes, bytearray)):
                    meta[k] = v.decode("utf-8", errors="ignore")
                else:
                    meta[k] = v
            self.metadata = meta

            # pump plan（关键修复）
            self.pump_plan = self._read_pump_plan(f)

            # channel plan（可选）
            try:
                self.channel_plan = self._read_channel_plan(f)
            except Exception:
                self.channel_plan = pd.DataFrame()

        self._loaded_path = path  # 成功读取就记录，不再抛旧错误

    def save(self, path: str, preserve_from: Optional[str] = None):
        """
        把 metadata / pump_plan / channel_plan 写回。数据区 /data 保留（若指定 preserve_from）。
        """
        if preserve_from and os.path.abspath(preserve_from) != os.path.abspath(path):
            # 拷贝原数据树
            with h5py.File(preserve_from, "r") as src, h5py.File(path, "w") as dst:
                # 复制所有 /data
                if "/data" in src:
                    src.copy("/data", dst)
                # 先创建 /metadata
                g_meta = dst.require_group("/metadata")
                # 回填其余内容在下面统一写
        else:
            with h5py.File(path, "a") as _:
                pass  # 仅确保文件存在

        with h5py.File(path, "a") as f:
            g_meta = f.require_group("/metadata")

            # 写 attrs
            for k, v in (self.metadata or {}).items():
                try:
                    if isinstance(v, str):
                        g_meta.attrs[k] = np.string_(v)
                    else:
                        g_meta.attrs[k] = v
                except Exception:
                    pass

            # pump_plan（写成 2D 字符串 + columns；兼容 GUI 2.0）
            cols = list(self.pump_plan.columns) if isinstance(self.pump_plan, pd.DataFrame) and not self.pump_plan.empty else PUMP_COLS_DEFAULT
            arr = (self.pump_plan.astype(str).reindex(columns=cols, fill_value="") if isinstance(self.pump_plan, pd.DataFrame) else
                   pd.DataFrame(columns=cols)).to_numpy()
            dt = h5py.string_dtype("utf-8", None)

            path_pp = "/metadata/pump_plan"
            tmp = path_pp + "_tmp"
            if tmp in f: del f[tmp]
            dset = f.create_dataset(tmp, data=arr.astype(dt), compression="gzip")
            dset.attrs["columns"] = np.array(cols, dtype=h5py.string_dtype("utf-8"))
            if path_pp in f: del f[path_pp]
            f.move(tmp, path_pp)

            # channel_plan（若有）
            if isinstance(self.channel_plan, pd.DataFrame):
                cols2 = list(self.channel_plan.columns)
                arr2 = self.channel_plan.astype(str).to_numpy()
                dt2 = h5py.string_dtype("utf-8", None)
                path_ch = "/metadata/channel_plan"
                tmp2 = path_ch + "_tmp"
                if tmp2 in f: del f[tmp2]
                d2 = f.create_dataset(tmp2, data=arr2.astype(dt2), compression="gzip")
                if cols2:
                    d2.attrs["columns"] = np.array(cols2, dtype=h5py.string_dtype("utf-8"))
                if path_ch in f: del f[path_ch]
                f.move(tmp2, path_ch)

        self._loaded_path = path

    def fill_data_from_file_if_missing(self, src_path: str):
        """占位实现：GUI 里只是调用以保持旧行为；此处不做额外复制。"""
        return
