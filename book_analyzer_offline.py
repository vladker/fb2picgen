import argparse
import os
import re
import chardet
from pathlib import Path
from datetime import datetime
from llama_cpp import Llama


def detect_encoding(file_path):
    """Определяет кодировку файла"""
    with open(file_path, 'rb') as f:
        raw_data = f.read(10000)
        result = chardet.detect(raw_data)
        return result['encoding']


def convert_fb2_to_text(fb2_path):
    """Конвертирует FB2 в простой текст с удалением тегов"""
    encoding = detect_encoding(fb2_path)
    try:
        with open(fb2_path, 'r', encoding=encoding) as f:
            content = f.read()
    except UnicodeDecodeError:
        with open(fb2_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()

    content = re.sub('<[^>]*>', '', content)
    content = re.sub('\s+', ' ', content)
    return content.strip()


def prepare_context(text, max_chars=200000):
    """Подготавливает текст для контекста модели"""
    return text[:max_chars].strip()


def save_prompt(book_title, prompt, output_dir="./prompts"):
    """Сохраняет промт в файл"""
    Path(output_dir).mkdir(exist_ok=True)
    current_time = datetime.now().strftime("%d%m%y%H%M%S")
    filename = f"LoRa_{re.sub('[^a-zA-Z0-9]', '_', book_title)}_{current_time}.txt"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(prompt)

    return filepath


def optimize_lora_prompt(raw_prompt):
    """
    Оптимизирует сырой промт, заменяя общие термины на более конкретные
    и обеспечивая соответствие стандартным форматам
    """
    # Удаляем общие и ненужные слова
    term_improvements = {
        r'\bdigital\b': '',
        r'\bart\b': '',
        r'\bpainting\b': '',
        r'\bstyle\b': '',
        r'\bimage\b': '',
        r'\blooking\b': '',
        r'\bfeeling\b': '',
        r'\bvery\b': '',
        r'\breally\b': '',
        r'\bextremely\b': '',
    }

    # Улучшенные альтернативы
    improved_terms = {
        r'\bfantasy\b': 'fantasy art',
        r'\bsci-fi\b': 'sci-fi environment',
        r'\bcyberpunk\b': 'cyberpunk cityscape',
        r'\bdetailed\b': 'highly detailed',
        r'\bcolorful\b': 'vibrant colors',
        r'\bdark\b': 'dark atmosphere',
        r'\bbright\b': 'bright lighting',
        r'\bepic\b': 'epic scale',
    }

    # Применяем улучшения
    for pattern, replacement in term_improvements.items():
        raw_prompt = re.sub(pattern, replacement, raw_prompt)

    for pattern, replacement in improved_terms.items():
        raw_prompt = re.sub(pattern, replacement, raw_prompt)

    # Удаляем лишние запятые и пробелы
    raw_prompt = re.sub(r',\s+,', ',', raw_prompt)
    raw_prompt = re.sub(r'\s+', ' ', raw_prompt)
    raw_prompt = re.sub(r'^,\s*', '', raw_prompt)
    raw_prompt = re.sub(r',\s*$', '', raw_prompt)

    return raw_prompt.strip()


def validate_lora_prompt(prompt):
    """
    Проверяет качество сгенерированного промта
    Возвращает True если промт соответствует критериям качества
    """
    # Проверяем длину
    if len(prompt) < 30 or len(prompt) > 300:
        return False

    # Проверяем, что содержит только допустимые символы
    if not re.match(r'^[a-zA-Z0-9,\s]+$', prompt):
        return False

    # Проверяем количество терминов (должно быть от 4 до 20)
    terms = [t.strip() for t in prompt.split(',') if t.strip()]
    if len(terms) < 4 or len(terms) > 20:
        return False

    # Проверяем, что нет слишком длинных терминов
    for term in terms:
        if len(term) > 35:
            return False

    return True


# Глобальная переменная для хранения модели
llm_model = None
current_model_path = None


def get_or_load_model(model_path):
    """Получает существующую модель или загружает новую"""
    global llm_model, current_model_path

    if llm_model is None or current_model_path != model_path:
        # Освобождаем предыдущую модель если она есть
        if llm_model is not None:
            del llm_model
            import gc
            gc.collect()

        # Загружаем новую модель с оптимизациями для GPU
        llm_model = Llama(
            model_path=model_path,
            n_ctx=262144,  # Уменьшаем контекст для лучшей производительности
            n_gpu_layers=-1,  # Все слои на GPU
            n_threads=8,
            n_batch=512,  # Увеличиваем размер батча
            use_mlock=True,  # Блокируем модель в памяти
            verbose=False,
            flash_attn=True,  # Используем flash attention если доступно
            offload_kqv=True,  # Offload key/value cache to GPU
        )
        current_model_path = model_path

    return llm_model


def generate_lora_prompt(book_content, model_path):
    """Генерация краткого и точного промта для LoRA на английском языке"""
    system_prompt = """Ты - технический специалист по генерации изображений AI. 
Проанализируй предоставленный текст книги и создай максимально краткий и точный промт для LoRA 
в формате ключевых терминов на английском языке.

Формат: только перечень терминов через запятую, без пояснений и описаний.

Обязательные элементы (в порядке приоритета):
1. Основной художественный стиль (1-3 термина)
2. Ключевые визуальные характеристики (3-5 терминов)
3. Цветовая палитра и освещение (2-3 термина)
4. Дополнительные детали (2-4 термина)

Примеры хороших промтов:
- "fantasy art, detailed environment, magical atmosphere, warm lighting, epic scale, mystical creatures, ancient castle, glowing effects"
- "sci-fi environment, cyberpunk cityscape, neon lights, futuristic technology, cinematic, rain effects, flying vehicles, holographic displays"
- "oil painting, renaissance style, dramatic lighting, historical accuracy, rich colors, detailed textures, classical composition, golden hour"

ВАЖНО: 
- Только английские термины
- Максимальная длина: 200-300 символов
- Без предложений, только термины через запятую
- Без лишних слов типа "style of", "in the manner of"

Книга для анализа:
"""

    # Уменьшаем длину контекста для лучшей производительности
    max_context_length = 50000
    book_content = book_content[:max_context_length]

    full_prompt = f"{system_prompt}\n\n{book_content}"

    # Получаем или загружаем модель
    llm = get_or_load_model(model_path)

    # Генерация ответа
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "Ты — технический специалист по созданию промтов для AI."},
            {"role": "user", "content": full_prompt}
        ],
        max_tokens=200,
        temperature=0.3,
        top_p=0.9,
        repeat_penalty=1.1,
    )

    # Получаем ответ и очищаем его
    prompt = response['choices'][0]['message']['content'].strip()

    # Удаляем все, что не является английскими словами, цифрами или запятыми
    prompt = re.sub(r'[^a-zA-Z0-9,\s]', '', prompt)
    prompt = re.sub(r'\s+', ' ', prompt)
    prompt = re.sub(r',\s+,', ',', prompt)

    # Убедимся, что промт начинается с буквы
    prompt = re.sub(r'^[^a-zA-Z]*', '', prompt)

    # Ограничиваем длину
    words = prompt.split(',')
    if len(words) > 20:
        prompt = ','.join(words[:20])

    # Оптимизируем промт
    prompt = optimize_lora_prompt(prompt)

    # Проверяем качество промта
    if not validate_lora_prompt(prompt):
        # Если промт не прошел проверку, используем запасной вариант
        prompt = "digital painting, detailed, atmospheric, professional artwork, vibrant colors, cinematic lighting"

    return prompt.strip()


def split_text_into_chunks(text, words_per_chunk=200):
    """Разделяет текст на блоки по заданному количеству слов"""
    words = text.split()
    chunks = []

    for i in range(0, len(words), words_per_chunk):
        chunk = ' '.join(words[i:i + words_per_chunk])
        chunks.append(chunk)

    return chunks


def generate_scene_prompt(chunk, model_path):
    """Генерирует промт для конкретного блока текста на английском языке"""
    # Уменьшаем длину чанка для лучшей производительности
    max_chunk_length = 10000
    chunk = chunk[:max_chunk_length]

    system_prompt = "Ты - опытный иллюстратор. Создай подробное описание визуальной сцены на английском языке для следующего отрывка текста. Описание должно быть достаточно полным (не более 300 символов) и подходить для генерации изображения AI. Используй только ключевые термины через запятую."

    # Получаем или загружаем модель
    llm = get_or_load_model(model_path)

    # Генерация ответа
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Отрывок текста: {chunk}"}
        ],
        max_tokens=150,
        temperature=0.7,
        top_p=0.9,
        repeat_penalty=1.1,
    )

    prompt = response['choices'][0]['message']['content'].strip()

    # Убедимся, что промт на английском
    if not re.search(r'[a-zA-Z]', prompt):
        # Если промт не содержит английских букв, создаем простой английский промт
        prompt = "a detailed scene from the book, cinematic composition"

    return prompt


def main():
    parser = argparse.ArgumentParser(description='Generate detailed Lora prompts from books offline')
    parser.add_argument('file_path', help='Path to FB2 or TXT file')
    parser.add_argument('--model-path', default='models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
                        help='Path to the local GGUF model file')
    parser.add_argument('--chunk-size', type=int, default=200,
                        help='Size of text chunks in words (default: 200)')
    args = parser.parse_args()

    # Проверка наличия модели
    if not os.path.exists(args.model_path):
        print(f"Ошибка: файл модели не найден по пути {args.model_path}")
        return

    # Чтение и подготовка текста
    if args.file_path.endswith('.fb2'):
        text = convert_fb2_to_text(args.file_path)
    else:
        encoding = detect_encoding(args.file_path)
        with open(args.file_path, 'r', encoding=encoding, errors='ignore') as f:
            text = f.read()

    # Генерация LoRA промта
    context = prepare_context(text)
    book_title = Path(args.file_path).stem
    print(f"Анализирую книгу для создания LoRA промта (размер блоков: {args.chunk_size} слов)...")
    lora_prompt = generate_lora_prompt(context, args.model_path)

    if lora_prompt:
        saved_path = save_prompt(book_title, lora_prompt)
        print(f"LoRA промт сохранен в: {saved_path}")
        print(f"Длина промта: {len(lora_prompt)} символов")
        print(f"Содержание промта: {lora_prompt}")

        # Разделение текста на блоки
        chunks = split_text_into_chunks(text, args.chunk_size)
        print(f"Текст разделен на {len(chunks)} блоков по {args.chunk_size} слов")

        # Создание папки для готовых промтов
        ready_prompts_dir = "./ready_prompts"
        Path(ready_prompts_dir).mkdir(exist_ok=True)

        # Генерация промтов для каждого блока
        for i, chunk in enumerate(chunks):
            print(f"Генерация промта для блока {i + 1}/{len(chunks)}...")
            scene_prompt = generate_scene_prompt(chunk, args.model_path)

            # Объединение с LoRA промтом
            combined_prompt = f"{lora_prompt}, {scene_prompt}"

            # Сохранение объединенного промта
            prompt_filename = f"{book_title}_block_{i + 1}.txt"
            prompt_path = os.path.join(ready_prompts_dir, prompt_filename)

            with open(prompt_path, 'w', encoding='utf-8') as f:
                f.write(combined_prompt)

        print(f"Все промты сохранены в папку: {ready_prompts_dir}")

        # Освобождаем модель по завершении
        global llm_model
        if llm_model is not None:
            del llm_model
            import gc
            gc.collect()

    else:
        print("Не удалось сгенерировать LoRA промт")


if __name__ == "__main__":
    main()