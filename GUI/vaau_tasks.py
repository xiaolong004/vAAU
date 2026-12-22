# -*- coding: utf-8 -*-
"""
功能：轻量项目管理与任务跟踪（供 vAAU GUI 的「任务跟踪」窗口使用）
实现：
  1. Task / TaskStore：记录每次仿真的任务名、负责人、状态、进度、预估时间与耗时；
  2. TaskWindow：Toplevel 窗口，Treeview 展示任务看板，每秒刷新一次；
     已用时超过预估时间时标红提示，但不强制终止任务；
  3. 耗时由 time.monotonic() 计算，不逐次累加，避免界面卡顿带来误差。
用法：
  store = TaskStore()
  tid = store.add("TC-00 · 基础OTA用例", owner="标准NR协议AAU", budget_s=60, total=1)
  store.start(tid); store.set_progress(tid, 1, 1); store.finish(tid, "done")
  win = TaskWindow(root, store)
作者：RCH系统部算法团队
版本：V1.0
日期：2026/12/22
"""

# region 导入库
import time
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import ttk
# endregion

# region 任务状态与耗时格式化
STATUS_TEXT = {
    "pending": "待运行",
    "running": "运行中",
    "done": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}
FINAL_STATUS = ("done", "failed", "cancelled")


def fmt_duration(seconds: float) -> str:
    """把秒数格式化为 mm:ss（超过 1 小时为 h:mm:ss）。"""
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
# endregion


# region 任务数据模型
@dataclass
class Task:
    """一次被跟踪的任务（通常是一次仿真用例运行）。"""
    task_id: int
    name: str
    owner: str = "—"
    budget_s: float | None = None
    status: str = "pending"
    total: int = 0
    done: int = 0
    created_at: float = field(default_factory=time.time)
    elapsed_s: float = 0.0
    _start_mono: float | None = field(default=None, repr=False)

    def elapsed(self, now: float | None = None) -> float:
        """返回累计已用秒数（运行中任务实时累加，结束后冻结）。"""
        if self.status == "running" and self._start_mono is not None:
            if now is None:
                now = time.monotonic()
            return self.elapsed_s + max(0.0, now - self._start_mono)
        return self.elapsed_s

    def progress_text(self) -> str:
        """返回进度文本，如 3/8；无进度时显示 —。"""
        if self.total > 0:
            return f"{min(self.done, self.total)}/{self.total}"
        return str(self.done) if self.done else "—"


class TaskStore:
    """内存任务表；约定只在 Tk 主线程修改。"""

    def __init__(self):
        self.tasks: list[Task] = []
        self._next_id = 1

    def add(self, name: str, owner: str = "—", budget_s: float | None = None,
            total: int = 0) -> int:
        """新增一条待运行任务，返回任务编号。"""
        task = Task(self._next_id, name, owner, budget_s, total=total)
        self._next_id += 1
        self.tasks.append(task)
        return task.task_id

    def _get(self, task_id: int) -> Task:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(task_id)

    def start(self, task_id: int):
        """开始计时（已结束的任务不再重复开始）。"""
        task = self._get(task_id)
        if task.status in FINAL_STATUS:
            return
        task.status = "running"
        task._start_mono = time.monotonic()

    def set_progress(self, task_id: int, done: int, total: int | None = None):
        """更新任务进度。"""
        task = self._get(task_id)
        task.done = max(0, int(done))
        if total is not None:
            task.total = max(0, int(total))

    def finish(self, task_id: int, status: str = "done"):
        """结束任务并冻结耗时；status 应为 done / failed / cancelled。"""
        task = self._get(task_id)
        if task._start_mono is not None:
            task.elapsed_s += max(0.0, time.monotonic() - task._start_mono)
            task._start_mono = None
        task.status = status
# endregion


# region 任务跟踪窗口
class TaskWindow(tk.Toplevel):
    """「项目管理 · 任务跟踪」看板窗口。

    耗时预算取用例的预估运行时间；超时仅标红提醒，不影响测试进程。
    窗口关闭后由调用方清理引用，再次打开会新建并保留 TaskStore 中的历史。
    """

    def __init__(self, master, store: TaskStore, on_close=None):
        super().__init__(master)
        self.store = store
        self._on_close_cb = on_close
        self._after_id = None
        self.title("项目管理 · 任务跟踪")
        self.geometry("980x440")
        self.minsize(820, 320)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_ui()
        self._refresh()
        self._after_id = self.after(1000, self._tick)

    def _build_ui(self):
        wrap = ttk.Frame(self, padding=10)
        wrap.pack(fill="both", expand=True)
        ttk.Label(wrap, text="项目任务跟踪看板",
                  font=("Microsoft YaHei", 12, "bold")).pack(anchor="w")
        self.summary_var = tk.StringVar(value="")
        ttk.Label(wrap, textvariable=self.summary_var, foreground="#1565c0",
                  font=("Microsoft YaHei", 9)).pack(anchor="w", pady=(4, 6))

        body = ttk.Frame(wrap)
        body.pack(fill="both", expand=True)
        cols = ("id", "name", "owner", "status", "progress", "elapsed", "budget", "compare")
        self.tree = ttk.Treeview(body, columns=cols, show="headings", height=11)
        headings = {
            "id": ("#", 40, "center"), "name": ("任务", 330, "w"),
            "owner": ("责任方案", 150, "w"), "status": ("状态", 70, "center"),
            "progress": ("进度", 60, "center"), "elapsed": ("已用时", 70, "center"),
            "budget": ("预估时间", 76, "center"), "compare": ("时间余量", 110, "center"),
        }
        for col, (text, width, anchor) in headings.items():
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor=anchor, stretch=(col == "name"))
        vsb = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self.tree.tag_configure("running", foreground="#1565c0")
        self.tree.tag_configure("done", foreground="#2e7d32")
        self.tree.tag_configure("failed", foreground="#c62828")
        self.tree.tag_configure("cancelled", foreground="#757575")
        self.tree.tag_configure("over", foreground="#c62828")
        ttk.Label(wrap, text="说明：每次点击「开始测试」自动登记任务；预估时间取该用例的参考运行时间，"
                             "超时仅标红提醒，不会终止仿真。",
                  foreground="#666666").pack(anchor="w", pady=(6, 0))

    def _refresh(self):
        """刷新任务表格与总用时/总预算摘要。"""
        now = time.monotonic()
        tasks = self.store.tasks
        ids = {str(t.task_id) for t in tasks}
        for iid in self.tree.get_children():
            if iid not in ids:
                self.tree.delete(iid)
        for task in tasks:
            elapsed = task.elapsed(now)
            over = task.budget_s is not None and elapsed > task.budget_s
            if task.budget_s is None:
                budget_text, compare_text = "—", "—"
            else:
                remaining = task.budget_s - elapsed
                budget_text = fmt_duration(task.budget_s)
                compare_text = ("剩余 " + fmt_duration(remaining) if remaining >= 0
                                else "超时 +" + fmt_duration(-remaining))
            values = (task.task_id, task.name, task.owner, STATUS_TEXT.get(task.status, task.status),
                      task.progress_text(), fmt_duration(elapsed), budget_text, compare_text)
            tags = ("over",) if over else (task.status,)
            iid = str(task.task_id)
            if self.tree.exists(iid):
                self.tree.item(iid, values=values, tags=tags)
            else:
                self.tree.insert("", "end", iid=iid, values=values, tags=tags)

        total_elapsed = sum(t.elapsed(now) for t in tasks)
        running = sum(t.status == "running" for t in tasks)
        done = sum(t.status == "done" for t in tasks)
        budgets = [t.budget_s for t in tasks if t.budget_s is not None]
        summary = f"任务 {len(tasks)} 项 ｜ 运行中 {running} 项 ｜ 已完成 {done} 项 ｜ 累计用时 {fmt_duration(total_elapsed)}"
        if budgets:
            total_budget = sum(budgets)
            remain = total_budget - total_elapsed
            summary += (f" ｜ 时间预算合计 {fmt_duration(total_budget)} ｜ "
                        + ("剩余 " + fmt_duration(remain) if remain >= 0
                           else "超时 +" + fmt_duration(-remain)))
        elif not tasks:
            summary = "尚无任务：在「测试」页点击「开始测试」后，将自动加入跟踪。"
        self.summary_var.set(summary)

    def _tick(self):
        self._after_id = None
        if not self.winfo_exists():
            return
        self._refresh()
        self._after_id = self.after(1000, self._tick)

    def _cancel_tick(self):
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _on_close(self):
        self._cancel_tick()
        callback = self._on_close_cb
        self._on_close_cb = None
        self.destroy()
        if callback is not None:
            callback()

    def destroy(self):
        self._cancel_tick()
        super().destroy()
# endregion
