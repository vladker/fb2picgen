import os
import shutil
import time
from pathlib import Path
from book_analyzer_offline import (
    detect_encoding, convert_fb2_to_text,
    split_text_into_chunks, generate_scene_prompt,
    generate_lora_prompt, save_prompt
)
from flux_generation import generate_image_from_prompt as generate_image_with_memory_optimization
import torch
import gc
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Book_Illustration")


def process_book_with_illustrations(book_path, model_path, chunk_size=200):
    """
    Основная функция обработки книги: генерация промтов, изображений и создание иллюстрированной версии

    Args:
        book_path: путь к файлу книги
        model_path: путь к модели LLM
        chunk_size: размер блока текста в словах (по умолчанию 200)
    """
    # Создание необходимых директорий
    Path("./prompts").mkdir(exist_ok=True)
    Path("./ready_prompts").mkdir(exist_ok=True)
    Path("./illustrations").mkdir(exist_ok=True)
    Path("./illustrated_books").mkdir(exist_ok=True)

    # Определение формата книги и чтение содержимого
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

    # Разделение текста на блоки
    chunks = split_text_into_chunks(text, chunk_size)
    print(f"Книга разделена на {len(chunks)} блоков по {chunk_size} слов")

    # Генерация LoRA промта
    print("Генерация LoRA промта...")
    lora_prompt = generate_lora_prompt(text[:5000], model_path)  # Используем первые 5000 символов для контекста

    if not lora_prompt:
        print("Ошибка: не удалось сгенерировать LoRA промт")
        return

    # Сохранение LoRA промта
    lora_prompt_path = save_prompt(book_name, lora_prompt)
    print(f"LoRA промт сохранен: {lora_prompt_path}")
    print(f"Длина LoRA промта: {len(lora_prompt)} символов")

    # Генерация промтов для каждого блока и создание изображений
    successful_generations = 0
    for i, chunk in enumerate(chunks):
        print(f"Обработка блока {i + 1}/{len(chunks)}...")

        # Генерация промта сцены
        scene_prompt = generate_scene_prompt(chunk, model_path)

        # Объединение с LoRA промтом
        combined_prompt = f"{lora_prompt}, {scene_prompt}"

        print(f"Длина сценарного промта: {len(scene_prompt)} символов")
        print(f"Общая длина промта: {len(combined_prompt)} символов")

        # Сохранение промта
        prompt_path = f"./ready_prompts/{book_name}_block_{i + 1}.txt"
        with open(prompt_path, 'w', encoding='utf-8') as f:
            f.write(combined_prompt)

        # Очистка памяти перед генерацией
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Генерация изображения с задержкой для избежания перегрузки
        image_path = f"./illustrations/{book_name}_block_{i + 1}.png"
        try:
            generate_image_with_memory_optimization(combined_prompt, image_path)
            successful_generations += 1
            time.sleep(5)  # Увеличиваем задержку между генерациями
        except Exception as e:
            print(f"Ошибка при генерации изображения для блока {i + 1}: {str(e)}")
            # Создаем заглушку вместо изображения
            create_placeholder_image(image_path, f"Ошибка генерации: {str(e)[:50]}...")
            continue

    # Создание иллюстрированной версии книги только если есть успешные генерации
    if successful_generations > 0:
        create_illustrated_book(book_path, chunks, book_name, chunk_size)
        print(f"Успешно сгенерировано {successful_generations} из {len(chunks)} изображений")
    else:
        print("Не удалось сгенерировать ни одного изображения")

    print("Обработка книги завершена!")


def create_placeholder_image(image_path, error_message):
    """
    Создает изображение-заглушку с сообщением об ошибке
    """
    from PIL import Image, ImageDraw, ImageFont
    import textwrap

    # Создаем черное изображение
    img = Image.new('RGB', (512, 512), color='black')
    d = ImageDraw.Draw(img)

    # Пытаемся использовать шрифт, или используем стандартный
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    # Разбиваем текст на строки
    wrapped_text = textwrap.fill(error_message, width=30)

    # Добавляем текст
    d.text((10, 256), wrapped_text, fill=(255, 0, 0), font=font)
    d.text((10, 10), "Ошибка генерации изображения", fill=(255, 255, 255), font=font)

    # Сохраняем
    img.save(image_path)


def create_illustrated_book(original_book_path, chunks, book_name, chunk_size):
    """
    Создает иллюстрированную версию книги с добавлением изображений после каждого блока
    """
    # Определяем формат исходной книги
    book_ext = os.path.splitext(original_book_path)[1].lower()
    output_book_path = f"./illustrated_books/{book_name}_illustrated{book_ext}"

    if book_ext == '.fb2':
        create_illustrated_fb2(original_book_path, chunks, book_name, output_book_path)
    else:
        create_illustrated_txt(original_book_path, chunks, book_name, output_book_path, chunk_size)


def create_illustrated_fb2(original_path, chunks, book_name, output_path):
    """
    Создает иллюстрированную FB2 версию книги с использованием XML-парсера
    """
    try:
        import xml.etree.ElementTree as ET

        tree = ET.parse(original_path)
        root = tree.getroot()

        # Находим элемент body
        namespaces = {'fb': 'http://www.gribuser.ru/xml/fictionbook/2.0'}
        body = root.find('.//fb:body', namespaces)

        if body is not None:
            # Добавляем иллюстрации после каждого раздела
            for i in range(len(chunks)):
                illustration_elem = ET.Element('p')
                illustration_elem.text = f'[Иллюстрация: illustrations/{book_name}_block_{i + 1}.png]'
                body.append(illustration_elem)

            tree.write(output_path, encoding='utf-8')
            print(f"Иллюстрированная FB2 версия сохранена: {output_path}")
        else:
            raise Exception("Не найден элемент body в FB2 файле")

    except ImportError:
        print("Для обработки FB2 требуется XML-парсер. Установите lxml: pip install lxml")
        # Резервный вариант обработки
        with open(original_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

        illustrated_content = content.replace('</body>', '')
        for i in range(len(chunks)):
            img_reference = f'\n[Иллюстрация: illustrations/{book_name}_block_{i + 1}.png]\n'
            illustrated_content += img_reference
        illustrated_content += '</body></FictionBook>'

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(illustrated_content)
        print(f"Иллюстрированная FB2 версия сохранена (упрощенная): {output_path}")


def create_illustrated_txt(original_path, chunks, book_name, output_path, chunk_size):
    """
    Создает иллюстрированную TXT версию книги с ссылками на изображения
    """
    # Чтение оригинального текста
    with open(original_path, 'r', encoding='utf-8', errors='ignore') as f:
        original_text = f.read()

    # Создание иллюстрированной версии
    illustrated_text = ""
    words = original_text.split()
    image_counter = 1

    for i in range(0, len(words), chunk_size):
        chunk = ' '.join(words[i:i + chunk_size])
        illustrated_text += chunk + "\n\n"
        illustrated_text += f"[Иллюстрация: illustrations/{book_name}_block_{image_counter}.png]\n\n"
        image_counter += 1

    # Сохранение иллюстрированной версии
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(illustrated_text)

    print(f"Иллюстрированная TXT версия сохранена: {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Создание иллюстрированной книги с AI-генерацией')
    parser.add_argument('book_path', help='Путь к файлу книги (FB2 или TXT)')
    parser.add_argument('--model-path', default='models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
                        help='Путь к модели LLM')
    parser.add_argument('--chunk-size', type=int, default=200,
                        help='Размер блока текста в словах (по умолчанию: 200)')

    args = parser.parse_args()

    if not os.path.exists(args.book_path):
        print("Ошибка: файл книги не найден!")
        exit(1)

    if not os.path.exists(args.model_path):
        print("Ошибка: файл модели не найден!")
        exit(1)

    if args.chunk_size <= 0:
        print("Ошибка: размер блока должен быть положительным числом!")
        exit(1)

    process_book_with_illustrations(args.book_path, args.model_path, args.chunk_size)