# train_with_tb.py

import sys
import os

#  ---  Cоздаём TBShim  --- 
from torch.utils.tensorboard import SummaryWriter

class TBShim:
    def __init__(self):
        self.writer = None

    def init(self, *args, **kwargs):
        log_dir = f"tensorboard/{kwargs.get('project', 'sparsify')}/{kwargs.get('name', 'run')}"
        self.writer = SummaryWriter(log_dir=log_dir)
        return self

    def add_hparams(self, hparams, metric_dict=None):
        # Этот метод обычно вызывается в конце для логирования гиперпараметров и финальных метрик.
        # Он создает отдельный эксперимент в TensorBoard.
        if metric_dict is None:
            metric_dict = {}
        # Преобразуем metric_dict, чтобы ключи были строками, если это необходимо для add_hparams.

        self.writer.add_hparams(hparams, {str(k): v for k, v in metric_dict.items()})

    def log(self, info, step=None):
        # Логируем КАЖДУЮ метрику отдельно с помощью add_scalar
        for metric_name, metric_value in info.items():
            # Убедимся, что значение является скаляром (int, float). Пропускаем, если нет.
            if isinstance(metric_value, (int, float)):
                self.writer.add_scalar(metric_name, metric_value, global_step=step)
            else:
                # Опционально: можно добавить логирование или пропуск нескалярных значений
                # print(f"Skipping non-scalar metric: {metric_name} = {metric_value}")
                pass

    def finish(self):
        if self.writer:
            self.writer.close()

# --- Подмена wandb на ваш TBShim ---
import types
import importlib.machinery

# Создаём поддельный модуль wandb
wandb_module = types.ModuleType("wandb")
wandb_module.__spec__ = importlib.machinery.ModuleSpec("wandb", loader=None)

shim = TBShim()
wandb_module.init = shim.init
wandb_module.log = shim.log
wandb_module.add_hparams = shim.add_hparams
wandb_module.finish = shim.finish

# Регистрируем в sys.modules — теперь любой import wandb получит ваш shim
sys.modules["wandb"] = wandb_module

# --- Теперь импортируем и запускаем sparsify ---
from sparsify.__main__ import run

if __name__ == "__main__":
    # Передаём все аргументы командной строки в main()
    # Это эквивалентно запуску `python -m sparsify --arg1 --arg2 ...`
    
    # import sys
    sys.argv = [sys.argv[0]] + sys.argv[1:]  # на всякий случай сохраняем argv

    run()  # <-- запускаем основную логику sparsify