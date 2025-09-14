import argparse
import os
import shutil
import time
from pathlib import Path
from book_analyzer_offline import (
    detect_encoding, convert_fb2_to_text,
    split_text_into_chunks, generate_scene_prompt,
    generate_lora_prompt, save_prompt
)
from flux_generation import generate_image_with_memory_optimization, load_flux_model, unload_flux_model
import torch
import gc
import logging
import base64
import xml.etree.ElementTree as ET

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
    lora_prompt = generate_lora_prompt(text[:200000], model_path)  # Увеличено до 200000 символов

    if not lora_prompt:
        print("Ошибка: не удалось сгенерировать LoRA промт")
        return

    # Сохранение LoRA промта
    lora_prompt_path = save_prompt(book_name, lora_prompt)
    print(f"LoRA промт сохранен: {lora_prompt_path}")
    print(f"Длина LoRA промта: {len(lora_prompt)} символов")

    # Явно загружаем модель один раз в начале
    print("Загрузка модели Flux в память...")
    try:
        load_flux_model()
        print("Модель Flux загружена в память")
    except Exception as e:
        print(f"Предупреждение: не удалось заранее загрузить модель: {e}")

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

    # Явно выгружаем модель в конце
    print("Выгрузка модели Flux из памяти...")
    try:
        unload_flux_model()
        print("Модель Flux выгружена из памяти")
    except Exception as e:
        print(f"Предупреждение: не удалось выгрузить модель: {e}")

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
    Создает иллюстрированную версию книги с добавлением изображений перед каждым блоком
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
    Создает иллюстрированную FB2 версию книги с встраиванием изображений как binary данные
    Изображения вставляются перед каждым соответствующим блоком текста
    """
    try:
        import xml.etree.ElementTree as ET
        import base64

        tree = ET.parse(original_path)
        root = tree.getroot()

        # Определяем пространства имён
        namespaces = {
            'fb': 'http://www.gribuser.ru/xml/fictionbook/2.0',
            'l': 'http://www.w3.org/1999/xlink'
        }

        # Находим тело книги
        body = root.find('.//fb:body', namespaces)
        if body is None:
            raise Exception("Не найден элемент body в FB2 файле")

        # Находим все секции в теле книги
        sections = body.findall('.//fb:section', namespaces)

        # Добавляем изображения в корень документа и собираем их IDs
        binary_images = []
        for i in range(len(chunks)):
            image_file_path = f"./illustrations/{book_name}_block_{i + 1}.png"
            if not os.path.exists(image_file_path):
                continue  # Пропустить, если изображение не создано

            # Читаем изображение и кодируем в base64
            try:
                with open(image_file_path, "rb") as img_file:
                    encoded_image = base64.b64encode(img_file.read()).decode('utf-8')

                # Создаём ID для изображения
                image_id = f"image_{i + 1}"

                # Добавляем binary-тег в корень документа
                binary_elem = ET.SubElement(root, f'{{{namespaces["fb"]}}}binary')
                binary_elem.set('id', image_id)
                binary_elem.set('content-type', 'image/png')
                binary_elem.text = encoded_image

                binary_images.append(image_id)
            except Exception as e:
                print(f"Ошибка при чтении изображения {image_file_path}: {e}")
                continue

        # Вставляем изображения в книгу
        if binary_images:
            if sections and len(sections) > 0:
                # Если есть секции, вставляем изображения перед секциями
                for i, section in enumerate(sections[:len(binary_images)]):
                    # Создаем элемент с изображением
                    image_p = ET.Element(f'{{{namespaces["fb"]}}}p')
                    image_elem = ET.SubElement(image_p, f'{{{namespaces["fb"]}}}image')
                    image_elem.set(f'{{{namespaces["l"]}}}href', f"#{binary_images[i]}")

                    # Вставляем изображение в начало секции
                    section.insert(0, image_p)

                # Если изображений больше, чем секций, добавляем оставшиеся в конец последней секции
                if len(binary_images) > len(sections):
                    last_section = sections[-1] if sections else body
                    for i in range(len(sections), len(binary_images)):
                        image_p = ET.Element(f'{{{namespaces["fb"]}}}p')
                        image_elem = ET.SubElement(image_p, f'{{{namespaces["fb"]}}}image')
                        image_elem.set(f'{{{namespaces["l"]}}}href', f"#{binary_images[i]}")
                        last_section.append(image_p)
            else:
                # Если нет секций, вставляем все изображения в начало тела
                for image_id in binary_images:
                    # Создаем элемент с изображением
                    image_p = ET.Element(f'{{{namespaces["fb"]}}}p')
                    image_elem = ET.SubElement(image_p, f'{{{namespaces["fb"]}}}image')
                    image_elem.set(f'{{{namespaces["l"]}}}href', f"#{image_id}")

                    # Вставляем изображение в начало тела
                    body.insert(0, image_p)

        # Сохраняем обновлённый FB2
        tree.write(output_path, encoding='utf-8', xml_declaration=True)
        print(f"Иллюстрированная FB2 версия сохранена: {output_path}")

    except Exception as e:
        print(f"Ошибка при создании иллюстрированного FB2: {e}")
        # Создаем резервную копию оригинального файла
        try:
            backup_path = output_path.replace('.fb2', '_backup.fb2')
            shutil.copy2(original_path, backup_path)
            print(f"Создана резервная копия: {backup_path}")
        except:
            pass


def create_illustrated_txt(original_path, chunks, book_name, output_path, chunk_size):
    """
    Создает иллюстрированную TXT версию книги с изображениями перед каждым блоком текста
    """
    # Чтение оригинального текста
    with open(original_path, 'r', encoding='utf-8', errors='ignore') as f:
        original_text = f.read()

    # Разделение оригинального текста на блоки по словам
    words = original_text.split()
    illustrated_text = ""

    # Добавляем изображения перед каждым блоком текста
    total_chunks = len(chunks)
    for i in range(total_chunks):
        # Добавляем изображение перед блоком
        image_path = f"illustrations/{book_name}_block_{i + 1}.png"
        illustrated_text += f"[Иллюстрация: {image_path}]\n\n"

        # Добавляем соответствующий блок текста
        start_word = i * chunk_size
        end_word = min((i + 1) * chunk_size, len(words))
        chunk_text = ' '.join(words[start_word:end_word])
        illustrated_text += chunk_text + "\n\n"

    # Сохранение иллюстрированной версии
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(illustrated_text)

    print(f"Иллюстрированная TXT версия сохранена: {output_path}")


if __name__ == "__main__":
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