import argparse
import os
import shutil
import time
from pathlib import Path
import gc
import logging
import torch

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Book_Illustration")

# Импорты из других модулей
try:
    from book_analyzer_offline import (
        detect_encoding, convert_fb2_to_text,
        split_text_into_chunks, generate_scene_prompt,
        generate_lora_prompt, save_prompt
    )
except ImportError as e:
    print(f"Ошибка импорта book_analyzer_offline: {e}")
    exit(1)

try:
    from flux_generation import FluxModelManager
except ImportError as e:
    print(f"Ошибка импорта flux_generation: {e}")
    exit(1)


def get_user_input():
    """Интерактивный ввод параметров"""
    print("=" * 60)
    print("Добро пожаловать в генератор иллюстрированных книг!")
    print("=" * 60)

    while True:
        book_path = input("\nВведите путь к файлу книги (FB2 или TXT) [или 'default' для примера]: ").strip()
        if book_path.lower() == 'default' or not book_path:
            book_path = "books/белка.fb2"
            print(f"Используется путь по умолчанию: {book_path}")

        if os.path.exists(book_path):
            if book_path.lower().endswith(('.fb2', '.txt')):
                break
            else:
                print("Ошибка: файл должен быть в формате FB2 или TXT")
        else:
            print("Ошибка: файл не найден")

    model_path = input(
        "\nВведите путь к модели LLM (GGUF файл) [или 'default' для models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf]: ").strip()
    if model_path.lower() == 'default' or not model_path:
        model_path = 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
        print(f"Используется путь по умолчанию: {model_path}")

    if not os.path.exists(model_path):
        print(f"Предупреждение: файл модели не найден по пути {model_path}")
        confirm = input("Продолжить? (y/n): ").strip().lower()
        if confirm != 'y':
            return None

    while True:
        chunk_input = input("\nВведите размер блока текста в словах [или 'default' для 200]: ").strip()
        if chunk_input.lower() == 'default' or not chunk_input:
            chunk_size = 200
            print(f"Используется размер блока по умолчанию: {chunk_size} слов")
            break

        try:
            chunk_size = int(chunk_input)
            if chunk_size > 0:
                break
            else:
                print("Размер блока должен быть положительным числом")
        except ValueError:
            print("Пожалуйста, введите целое число")

    flux_model_path = input(
        "\nВведите путь к модели Flux [или 'default' для C:\\Users\\rogac\\PycharmProjects\\fb2picgen\\models\\FLUX.1-dev]: ").strip()
    if flux_model_path.lower() == 'default' or not flux_model_path:
        flux_model_path = r"C:\Users\rogac\PycharmProjects\fb2picgen\models\FLUX.1-dev"
        print(f"Используется путь к модели Flux по умолчанию: {flux_model_path}")

    if not os.path.exists(flux_model_path):
        print(f"Предупреждение: директория с моделью Flux не найдена по пути {flux_model_path}")
        confirm = input("Продолжить? (y/n): ").strip().lower()
        if confirm != 'y':
            return None

    print("\nВыберите размер изображения:")
    print("1. 256x256 (по умолчанию)")
    print("2. 384x384")
    print("3. 512x512")

    while True:
        size_choice = input("Выберите вариант [1/2/3 или 'default' для 1]: ").strip()
        if size_choice.lower() == 'default' or size_choice == '1' or not size_choice:
            image_size = 256
            print("Выбран размер: 256x256")
            break
        elif size_choice == '2':
            image_size = 384
            print("Выбран размер: 384x384")
            break
        elif size_choice == '3':
            image_size = 512
            print("Выбран размер: 512x512")
            break
        else:
            print("Пожалуйста, выберите 1, 2, 3 или 'default'")

    steps_input = input("\nВведите количество шагов генерации [или 'default' для 20]: ").strip()
    if steps_input.lower() == 'default' or not steps_input:
        num_steps = 20
        print(f"Используется количество шагов по умолчанию: {num_steps}")
    else:
        try:
            num_steps = int(steps_input)
            if num_steps <= 0:
                num_steps = 20
                print("Некорректное значение, используется по умолчанию: 20")
        except ValueError:
            num_steps = 20
            print("Некорректное значение, используется по умолчанию: 20")

    guidance_input = input("\nВведите guidance scale (0.1-20.0) [или 'default' для 3.5]: ").strip()
    if guidance_input.lower() == 'default' or not guidance_input:
        guidance_scale = 3.5
        print(f"Используется guidance scale по умолчанию: {guidance_scale}")
    else:
        try:
            guidance_scale = float(guidance_input)
            if guidance_scale < 0.1 or guidance_scale > 20.0:
                guidance_scale = 3.5
                print("Значение вне допустимого диапазона, используется по умолчанию: 3.5")
        except ValueError:
            guidance_scale = 3.5
            print("Некорректное значение, используется по умолчанию: 3.5")

    print("\n" + "=" * 60)
    print("Выбранные параметры:")
    print(f"Путь к книге: {book_path}")
    print(f"Путь к модели LLM: {model_path}")
    print(f"Размер блока: {chunk_size} слов")
    print(f"Путь к модели Flux: {flux_model_path}")
    print(f"Размер изображения: {image_size}x{image_size}")
    print(f"Количество шагов: {num_steps}")
    print(f"Guidance scale: {guidance_scale}")
    print("=" * 60)

    confirm = input("\nНачать обработку с этими параметрами? (y/n): ").strip().lower()
    if confirm != 'y':
        return None

    return {
        'book_path': book_path,
        'model_path': model_path,
        'chunk_size': chunk_size,
        'flux_model_path': flux_model_path,
        'image_size': image_size,
        'num_steps': num_steps,
        'guidance_scale': guidance_scale
    }


def clear_gpu_memory():
    """Очистка видеопамяти"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()


def process_book_with_illustrations(book_path, model_path, chunk_size=200, flux_model_path=None,
                                    image_size=256, num_steps=20, guidance_scale=3.5):
    """
    Основная функция обработки книги: генерация промтов, изображений и создание иллюстрированной версии
    """
    Path("./prompts").mkdir(exist_ok=True)
    Path("./ready_prompts").mkdir(exist_ok=True)
    Path("./illustrations").mkdir(exist_ok=True)
    Path("./illustrated_books").mkdir(exist_ok=True)

    book_ext = os.path.splitext(book_path)[1].lower()
    book_name = os.path.splitext(os.path.basename(book_path))[0]

    print(f"Обработка книги: {book_name}")
    print(f"Размер блока текста: {chunk_size} слов")

    if book_ext == '.fb2':
        text = convert_fb2_to_text(book_path)
    else:
        encoding = detect_encoding(book_path)
        with open(book_path, 'r', encoding=encoding, errors='ignore') as f:
            text = f.read()

    chunks = split_text_into_chunks(text, chunk_size)
    print(f"Книга разделена на {len(chunks)} блоков по {chunk_size} слов")

    print("Генерация LoRA промта...")
    lora_prompt = generate_lora_prompt(text[:200000], model_path)

    if not lora_prompt:
        print("Ошибка: не удалось сгенерировать LoRA промт")
        return

    lora_prompt_path = save_prompt(book_name, lora_prompt)
    print(f"LoRA промт сохранен: {lora_prompt_path}")
    print(f"Длина LoRA промта: {len(lora_prompt)} символов")

    flux_manager = FluxModelManager(flux_model_path)

    print("Загрузка модели Flux в память...")
    try:
        flux_manager.load_model()
        print("Модель Flux загружена в память")
    except Exception as e:
        print(f"Ошибка при загрузке модели Flux: {e}")
        return

    successful_generations = 0

    for i, chunk in enumerate(chunks):
        print(f"Обработка блока {i + 1}/{len(chunks)}...")

        scene_prompt = generate_scene_prompt(chunk, model_path)
        combined_prompt = f"{lora_prompt}, {scene_prompt}"

        print(f"Длина сценарного промта: {len(scene_prompt)} символов")
        print(f"Общая длина промта: {len(combined_prompt)} символов")

        prompt_path = f"./ready_prompts/{book_name}_block_{i + 1}.txt"
        with open(prompt_path, 'w', encoding='utf-8') as f:
            f.write(combined_prompt)

        clear_gpu_memory()

        image_path = f"./illustrations/{book_name}_block_{i + 1}.png"
        try:
            flux_manager.generate_image(
                prompt=combined_prompt,
                output_path=image_path,
                height=image_size,
                width=image_size,
                guidance_scale=guidance_scale,
                num_inference_steps=num_steps
            )
            successful_generations += 1
            time.sleep(1)
        except Exception as e:
            print(f"Ошибка при генерации изображения для блока {i + 1}: {str(e)}")
            create_placeholder_image(image_path, f"Ошибка генерации: {str(e)[:50]}...")
            continue

    print("Выгрузка модели Flux из памяти...")
    try:
        flux_manager.unload_model()
        clear_gpu_memory()
        print("Модель Flux выгружена из памяти")
    except Exception as e:
        print(f"Предупреждение: не удалось выгрузить модель: {e}")

    if successful_generations > 0:
        create_illustrated_book(book_path, chunks, book_name, chunk_size)
        print(f"Успешно сгенерировано {successful_generations} из {len(chunks)} изображений")
    else:
        print("Не удалось сгенерировать ни одного изображения")

    print("Обработка книги завершена!")


def create_placeholder_image(image_path, error_message):
    """Создает изображение-заглушку с сообщением об ошибке"""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import textwrap

        img = Image.new('RGB', (512, 512), color='black')
        d = ImageDraw.Draw(img)

        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()

        wrapped_text = textwrap.fill(error_message, width=30)
        d.text((10, 256), wrapped_text, fill=(255, 0, 0), font=font)
        d.text((10, 10), "Ошибка генерации изображения", fill=(255, 255, 255), font=font)

        img.save(image_path)
    except Exception as e:
        print(f"Ошибка при создании заглушки: {e}")
        with open(image_path, 'w') as f:
            f.write("")


def create_illustrated_book(original_book_path, chunks, book_name, chunk_size):
    """Создает иллюстрированную версию книги"""
    book_ext = os.path.splitext(original_book_path)[1].lower()
    output_book_path = f"./illustrated_books/{book_name}_illustrated{book_ext}"

    if book_ext == '.fb2':
        create_illustrated_fb2(original_book_path, chunks, book_name, output_book_path)
    else:
        create_illustrated_txt(original_book_path, chunks, book_name, output_book_path, chunk_size)


def create_illustrated_fb2(original_path, chunks, book_name, output_path):
    """Создает иллюстрированную FB2 версию книги"""
    try:
        import xml.etree.ElementTree as ET
        import base64

        tree = ET.parse(original_path)
        root = tree.getroot()

        namespaces = {
            'fb': 'http://www.gribuser.ru/xml/fictionbook/2.0',
            'l': 'http://www.w3.org/1999/xlink'
        }

        body = root.find('.//fb:body', namespaces)
        if body is None:
            raise Exception("Не найден элемент body в FB2 файле")

        body.clear()

        for i in range(len(chunks)):
            image_file_path = f"./illustrations/{book_name}_block_{i + 1}.png"
            image_id = f"image_{i + 1}"

            if os.path.exists(image_file_path):
                try:
                    with open(image_file_path, "rb") as img_file:
                        encoded_image = base64.b64encode(img_file.read()).decode('utf-8')
                    binary_elem = ET.SubElement(root, f'{{{namespaces["fb"]}}}binary')
                    binary_elem.set('id', image_id)
                    binary_elem.set('content-type', 'image/png')
                    binary_elem.text = encoded_image
                except Exception as e:
                    print(f"Ошибка при чтении изображения {image_file_path}: {e}")
                    continue

            image_p = ET.SubElement(body, f'{{{namespaces["fb"]}}}p')
            image_elem = ET.SubElement(image_p, f'{{{namespaces["fb"]}}}image')
            image_elem.set(f'{{{namespaces["l"]}}}href', f"#{image_id}")

            text_p = ET.SubElement(body, f'{{{namespaces["fb"]}}}p')
            text_p.text = chunks[i]

        tree.write(output_path, encoding='utf-8', xml_declaration=True)
        print(f"Иллюстрированная FB2 версия сохранена: {output_path}")

    except Exception as e:
        print(f"Ошибка при создании иллюстрированного FB2: {e}")
        try:
            backup_path = output_path.replace('.fb2', '_backup.fb2')
            shutil.copy2(original_path, backup_path)
            print(f"Создана резервная копия: {backup_path}")
        except:
            pass


def create_illustrated_txt(original_path, chunks, book_name, output_path, chunk_size):
    """Создает иллюстрированную TXT версию книги"""
    illustrated_text = ""

    for i in range(len(chunks)):
        image_path = f"illustrations/{book_name}_block_{i + 1}.png"
        illustrated_text += f"[Иллюстрация: {image_path}]\n\n"
        illustrated_text += chunks[i] + "\n\n"

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(illustrated_text)

    print(f"Иллюстрированная TXT версия сохранена: {output_path}")


if __name__ == "__main__":
    params = get_user_input()

    if params is None:
        print("Обработка отменена пользователем")
        exit(0)

    process_book_with_illustrations(
        book_path=params['book_path'],
        model_path=params['model_path'],
        chunk_size=params['chunk_size'],
        flux_model_path=params['flux_model_path'],
        image_size=params['image_size'],
        num_steps=params['num_steps'],
        guidance_scale=params['guidance_scale']
    )