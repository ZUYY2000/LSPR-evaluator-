# widgets/file_tree.py
from PyQt5.QtWidgets import QTreeWidget, QTreeWidgetItem, QMenu, QMessageBox, QInputDialog
from PyQt5.QtCore import Qt, QTimer
import h5py, os
import posixpath as pp  # 统一用POSIX风格路径

class HDF5Tree(QTreeWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        # 两列：Path / Type
        self.setColumnCount(2)
        self.setHeaderLabels(["Path", "Type"])
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setExpandsOnDoubleClick(True)
        self.setRootIsDecorated(True)
        self.setColumnWidth(0, 260)

        self._h5_path = None

        # 右键菜单
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self.on_context_menu)

        # 双击重命名 & inline 编辑提交后同步到 HDF5
        self.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.itemChanged.connect(self._on_item_changed)

        # —— 拖拽设置（关键）——
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QTreeWidget.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)

    # ---------- 加载/构建 ----------
    def load_h5(self, path: str):
        self.clear()
        self._h5_path = path
        if not path:
            return
        try:
            with h5py.File(path, "r") as f:
                root_label = os.path.basename(path) or path
                root = QTreeWidgetItem([root_label, "File"])
                root.setData(0, Qt.UserRole, "/")

                if "data" in f:
                    data_item = QTreeWidgetItem(["data", "Group"])
                    data_item.setData(0, Qt.UserRole, "/data")
                    # 允许作为拖拽目标（但不允许重命名/删除）
                    data_item.setFlags(data_item.flags() | Qt.ItemIsDropEnabled)
                    root.addChild(data_item)
                    self._populate_group(f, "/data", data_item)

                if "metadata" in f:
                    meta_item = QTreeWidgetItem(["metadata", "Group"])
                    meta_item.setData(0, Qt.UserRole, "/metadata")
                    root.addChild(meta_item)
                    self._populate_group(f, "/metadata", meta_item)

                self.addTopLevelItem(root)
                self.expandItem(root)
                self.expandToDepth(2)
        except Exception as e:
            print("HDF5Tree.load_h5 error:", e)
    
    def _populate_group(self, f: h5py.File, gpath: str, parent_item: QTreeWidgetItem):
        g = f[gpath]
    
        # —— 新增：跳过 channel_plan 和 pump_plan 的递归展开 ——
        if gpath in ("/metadata/channel_plan", "/metadata/pump_plan"):
            # 只显示一行，不继续展开
            return
    
        # 先 group 后 dataset
        for name, obj in g.items():
            if isinstance(obj, h5py.Group):
                p = pp.join(gpath, name)
                disp = "Notes" if (gpath == "/metadata" and name == "attrs") else name
                it = QTreeWidgetItem([disp, "Group"])
                it.setData(0, Qt.UserRole, p)
                if p.startswith("/data/"):
                    it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled)
                parent_item.addChild(it)
                # 递归继续展开
                self._populate_group(f, p, it)
    
        for name, obj in g.items():
            if isinstance(obj, h5py.Dataset):
                p = pp.join(gpath, name)
                # 只在 Dataset 节点的第二列显示 shape
                shape_str = f"Dataset {obj.shape}" if hasattr(obj, "shape") else "Dataset"
                it = QTreeWidgetItem([name, shape_str])
                it.setData(0, Qt.UserRole, p)
                if p.startswith("/data/"):
                    it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsDragEnabled)
                parent_item.addChild(it)

    # ---------- 公共工具 ----------
    def select_path(self, h5_path: str):
        def _dfs(it):
            if it.data(0, Qt.UserRole) == h5_path:
                self.setCurrentItem(it)
                self.scrollToItem(it)
                return True
            for i in range(it.childCount()):
                if _dfs(it.child(i)):
                    return True
            return False
        for i in range(self.topLevelItemCount()):
            if _dfs(self.topLevelItem(i)):
                break

    def _is_protected(self, path: str) -> bool:
        return path in ("/", "/data", "/metadata", "/metadata/attrs")

    # ---------- 拖拽持久化 ----------
    def dropEvent(self, event):
        """把拖拽在 UI 中的移动，持久化为 HDF5 的 move，并在下一拍刷新 UI。"""
        if not self._h5_path:
            return super().dropEvent(event)
    
        pos_item = self.itemAt(event.pos())
        if pos_item is None:
            event.ignore()
            return
    
        target_path = pos_item.data(0, Qt.UserRole) or "/"
        target_type = pos_item.text(1)
        if target_type != "Group":
            target_path = pp.dirname(target_path) if target_path != "/" else "/"
        if not target_path.startswith("/data"):
            event.ignore()
            return
    
        src_items = self.selectedItems()
        if not src_items:
            event.ignore()
            return
    
        moved_any = False
        last_new_path = None
        try:
            with h5py.File(self._h5_path, "a") as f:
                for it in src_items:
                    src_path = it.data(0, Qt.UserRole)
                    if not src_path or not src_path.startswith("/data/") or self._is_protected(src_path):
                        continue
                    # 禁止把父拖到子里
                    if target_path == src_path or target_path.startswith(src_path + "/"):
                        continue
                    base = pp.basename(src_path)
                    cand = pp.join(target_path, base)
                    i = 1
                    while pp.basename(cand) in f[target_path]:
                        i += 1
                        cand = pp.join(target_path, f"{base}_{i}")
                    if src_path in f:
                        f.move(src_path, cand)
                        moved_any = True
                        last_new_path = cand
        except Exception as e:
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Move failed", str(e))
            event.ignore()
            return
    
        # 让 QTreeWidget 完成自己的 drop
        super().dropEvent(event)
    
        if moved_any:
            # ★ 关键：下一拍刷新并选中新路径，避免旧 item 信号滞后
            QTimer.singleShot(0, lambda: (self.load_h5(self._h5_path),
                                          self.select_path(last_new_path) if last_new_path else None))
        else:
            event.ignore()

    # ---------- 右键菜单 ----------
    def on_context_menu(self, pos):
        item = self.itemAt(pos)
        if not item:
            return
        path = item.data(0, Qt.UserRole) or "/"
        menu = QMenu(self)
        act_new = menu.addAction("New Branch")
        act_ren = menu.addAction("Rename")
        act_del = menu.addAction("Delete")
        chosen = menu.exec_(self.viewport().mapToGlobal(pos))
        if chosen == act_new:
            self.create_branch(item)
        elif chosen == act_ren:
            self.rename_selected(dialog=True)
        elif chosen == act_del:
            self.delete_selected()

    # ---------- 双击重命名 ----------
    def _on_item_double_clicked(self, item: QTreeWidgetItem, col: int):
        path = item.data(0, Qt.UserRole) or "/"
        if path.startswith("/data/"):
            self.editItem(item, 0)

    # ---------- inline 编辑完成 → 移动实际 HDF5 节点 ----------
    def _on_item_changed(self, item: QTreeWidgetItem, col: int):
        if col != 0 or not self._h5_path:
            return
        new_name = item.text(0).strip()
        if not new_name:
            return
        old_path = item.data(0, Qt.UserRole)
        if not old_path or self._is_protected(old_path):
            return
        parent = pp.dirname(old_path) if pp.dirname(old_path) else "/"
        if not old_path.startswith("/data/"):
            return
        if pp.basename(old_path) == new_name:
            return
        if "/" in new_name:
            QMessageBox.warning(self, "Invalid name", "Name cannot contain '/'.")
            item.setText(0, pp.basename(old_path))
            return
        new_path = pp.join(parent, new_name)
        try:
            with h5py.File(self._h5_path, "a") as f:
                base = new_name; i = 1
                cand = new_path
                while pp.basename(cand) in f[parent]:
                    i += 1
                    cand = pp.join(parent, f"{base}_{i}")
                f.move(old_path, cand)
                item.setData(0, Qt.UserRole, cand)
                item.setText(0, pp.basename(cand))
        except Exception as e:
            QMessageBox.warning(self, "Rename failed", str(e))
            item.setText(0, pp.basename(old_path))

    # ---------- 新建/删除/重命名 ----------
    def create_branch(self, parent_item: QTreeWidgetItem):
        """仅允许在 /data 子树下新建 group；无弹窗，自动命名 new_branch(_n)。"""
        if not self._h5_path:
            return
        parent_path = parent_item.data(0, Qt.UserRole) or "/"
        with h5py.File(self._h5_path, "r") as f:
            target_parent = "/data"
            obj = f.get(parent_path, None)
            if obj is not None:
                if isinstance(obj, h5py.Group):
                    target_parent = parent_path
                else:
                    target_parent = pp.dirname(parent_path)
        if not target_parent.startswith("/data"):
            QMessageBox.information(self, "Info", "New Branch is only allowed under /data.")
            return
        with h5py.File(self._h5_path, "a") as f:
            base = "new_branch"
            name = base
            i = 1
            while name in f[target_parent]:
                i += 1
                name = f"{base}_{i}"
            new_path = pp.join(target_parent, name)
            f.require_group(new_path)
        self.load_h5(self._h5_path)
        self.select_path(new_path)

    def delete_selected(self):
        """删除选中的节点（仅允许 /data 子树），同时更新 HDF5 文件。"""
        if not self._h5_path:
            return
        item = self.currentItem()
        if not item:
            return
        path = item.data(0, Qt.UserRole)
        if not path or self._is_protected(path):
            QMessageBox.information(self, "Info", "Root and metadata cannot be deleted.")
            return
        if not path.startswith("/data/"):
            QMessageBox.information(self, "Info", "Only items under /data can be deleted.")
            return
        rep = QMessageBox.question(self, "Delete",
                                   f"Delete '{path}' and all its children from HDF5?",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if rep != QMessageBox.Yes:
            return
        try:
            with h5py.File(self._h5_path, "a") as f:
                if path in f:
                    del f[path]
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to delete: {e}")
            return
        self.load_h5(self._h5_path)
        self.select_path("/data")

    def rename_selected(self, dialog=True):
        """右键触发的重命名：弹窗输入新名，然后 move。"""
        if not self._h5_path:
            return
        item = self.currentItem()
        if not item:
            return
        old_path = item.data(0, Qt.UserRole)
        if not old_path or self._is_protected(old_path) or not old_path.startswith("/data/"):
            return
        old_name = pp.basename(old_path)
        parent = pp.dirname(old_path) if pp.dirname(old_path) else "/"
        if dialog:
            new_name, ok = QInputDialog.getText(self, "Rename", "New name:", text=old_name)
            if not ok:
                return
            new_name = new_name.strip()
        else:
            new_name = item.text(0).strip()
        if not new_name or "/" in new_name:
            QMessageBox.warning(self, "Invalid name", "Name cannot be empty or contain '/'.")
            return
        if new_name == old_name:
            return
        new_path = pp.join(parent, new_name)
        try:
            with h5py.File(self._h5_path, "a") as f:
                base = new_name; i = 1
                cand = new_path
                while pp.basename(cand) in f[parent]:
                    i += 1
                    cand = pp.join(parent, f"{base}_{i}")
                f.move(old_path, cand)
            item.setText(0, pp.basename(cand))
            item.setData(0, Qt.UserRole, cand)
        except Exception as e:
            QMessageBox.warning(self, "Rename failed", str(e))
