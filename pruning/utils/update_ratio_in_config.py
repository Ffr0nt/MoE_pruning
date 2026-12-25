#!/usr/bin/env python3
import yaml
import argparse
import sys

def update_ratio_in_config(input_path, output_path, new_ratio):
    # 1. Читаем конфиг
    with open(input_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 2. Безопасно обновляем вложенное значение
    try:
        config['pruning_choice']['clustered']['keep_top_cluster_ratio'] = new_ratio
    except KeyError as e:
        print(f"❌ Ошибка: В конфиге отсутствует ключ {e}")
        sys.exit(1)
    except (TypeError, ValueError) as e:
        print(f"❌ Ошибка: Неверный формат числа. Ожидается float (например, 0.15), получено {new_ratio}, типа {type(new_ratio)}")
        sys.exit(1)

    # 3. Сохраняем результат
    with open(output_path, 'w', encoding='utf-8') as f:
        # sort_keys=False сохраняет порядок ключей, default_flow_style=None делает вывод читаемым
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    
    print(f"✅ Обновлено: keep_top_cluster_ratio = {new_ratio} -> {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обновляет keep_top_cluster_ratio в YAML конфиге прунинга")
    parser.add_argument("input_yaml", help="Путь к исходному YAML файлу")
    parser.add_argument("--ratio", type=float, required=True, help="Новое значение для keep_top_cluster_ratio")
    parser.add_argument("--output", "-o", default=None, help="Путь для сохранения (по умолчанию перезапишет исходный)")
    args = parser.parse_args()

    out_path = args.output if args.output else args.input_yaml
    update_ratio_in_config(args.input_yaml, out_path, float(args.ratio) / 100)