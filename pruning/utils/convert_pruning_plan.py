import yaml
import sys
import os

def convert_pruning_config(input_path, output_path):
    """
    Читает YAML со списком экспертов, оборачивает его в структуру конфига LM-Harness/Eval
    и сохраняет в новый файл.
    """
    
    # 1. Читаем исходный файл
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            # safe_load предотвращает выполнение произвольного кода
            source_data = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Ошибка: Файл '{input_path}' не найден.")
        return
    except yaml.YAMLError as e:
        print(f"Ошибка парсинга YAML: {e}")
        return

    # Проверка, что ключ существует
    if 'pruned_experts_by_layer' not in source_data:
        print("Ошибка: В исходном файле отсутствует ключ 'pruned_experts_by_layer'")
        return

    experts_data = source_data['pruned_experts_by_layer']

    # 2. Формируем новую структуру
    # Важно: Ключи слоев ("12", "13"...) должны остаться строками, если так было в оригинале,
    # или стать int, если того требует модель. Обычно в YAML keys могут быть int или str.
    # Здесь мы сохраняем их как есть (или приводим к str для единообразия, если нужно).
    
    final_config = {
        'model': 'hf',
        'model_args': {
            'pretrained': 'ffront/qwen1_5_moe_pruned',
            'trust_remote_code': True,
            'pruned_experts_by_layer': experts_data,
            'tokenizer': 'Qwen/Qwen1.5-MoE-A2.7B'
        }
    }

    # 3. Сохраняем в новый файл
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            # default_flow_style=False делает вывод более читаемым (списки вертикально)
            # allow_unicode=True для корректной обработки спецсимволов
            yaml.dump(final_config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        print(f"✅ Успешно сохранено в: {output_path}")
    except IOError as e:
        print(f"Ошибка записи файла: {e}")

if __name__ == "__main__":
    # Если аргументы переданы через командную строку
    if len(sys.argv) == 3:
        input_file = sys.argv[1]
        output_file = sys.argv[2]
    else:
        # Дефолтные значения для быстрого теста
        input_file = "input_pruning.yaml"
        output_file = "output_config.yaml"
        print(f"Использование файлов по умолчанию: {input_file} -> {output_file}")
        print("Для своих файлов запустите: python script.py <input.yaml> <output.yaml>")

    convert_pruning_config(input_file, output_file)

