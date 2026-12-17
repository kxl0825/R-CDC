import os
from typing import TYPE_CHECKING

from rich import print as rprint

from .constants import IS_GLOBAL_ZERO

if TYPE_CHECKING:
    from lightning.pytorch.loggers import Logger

    from src.config import Config

__all__ = ["get_loggers", "print_error", "print_info", "print_warning", "print", "print_warning_once"]

printed_warnings = set()


def print_error(text="", only_zero_rank=False):
    if only_zero_rank and not IS_GLOBAL_ZERO:
        return
    rprint(f"[red bold]ERROR: [/red bold]{text}")


def print_warning(text="", only_zero_rank=False):
    if only_zero_rank and not IS_GLOBAL_ZERO:
        return
    rprint(f"[yellow bold]WARNING: [/yellow bold]{text}")


def print_warning_once(text="", only_zero_rank=False):
    global printed_warnings
    if text in printed_warnings:
        return
    printed_warnings.add(text)
    print_warning(text, only_zero_rank)


def print_info(text="", only_zero_rank=True):
    if only_zero_rank and not IS_GLOBAL_ZERO:
        return
    rprint(f"[blue bold]INFO: [/blue bold]{text}")


def print(text="", only_zero_rank=True):
    if only_zero_rank and not IS_GLOBAL_ZERO:
        return
    rprint(text)

def print_header(text: str):
    """打印一个带醒目格式的标题文本"""
    # 将 console.print 改为 rprint
    rprint(f"\n[bold cyan]=== {text} ===[/bold cyan]\n")

def print_success(text: str):
    """打印一条成功的消息，通常是绿色的。"""
    # 将 console.print 改为 rprint
    rprint(f"[bold green]✔ {text}[/bold green]")


def get_loggers(config: "Config") -> "list[Logger]":
    """Create the TensorBoard and CSV loggers for a run."""
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
    from rich.console import Console

    run_path = os.path.join(config.run_dir, config.run_name)
    tb_log_dir = os.path.join(run_path, "tb_logs")
    csv_log_dir = os.path.join(run_path, "csv_logs")
    tb_logger = TensorBoardLogger(save_dir=tb_log_dir, name="")
    csv_logger = CSVLogger(save_dir=csv_log_dir, name="")

    console = Console()
    console.print(f"--- [Loggers] TensorBoard Logger 已启用, 路径: {tb_log_dir} ---", style="dim")
    console.print(f"--- [Loggers] CSV Logger 已启用, 路径: {csv_log_dir} ---", style="dim")
    return [tb_logger, csv_logger]
