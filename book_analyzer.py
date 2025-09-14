# book_analyzer_offline.py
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


def prepare_context(text, max_chars=12000):
    """Подготавливает текст для контекста модели (увеличено для более полного анализа)"""
    return text[:max_chars].strip()


def save_prompt(book_title, prompt, output_dir="./prompts"):
    """Сохраняет промт в файл с новым форматом имени, включающим дату и время"""
    Path(output_dir).mkdir(exist_ok=True)

    # Получаем текущую дату и время в формате DDMMYYHHMMSS
    current_time = datetime.now().strftime("%d%m%y%H%M%S")

    # Формируем имя файла: LoRa_BOOKNAME_DDMMYYHHMMSS.txt
    filename = f"LoRa_{re.sub('[^a-zA-Z0-9]', '_', book_title)}_{current_time}.txt"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(prompt)

    return filepath


def generate_prompt_with_llm(book_content, model_path):
    """Генерация подробного промта для LoRA на английском языке"""
    system_prompt = """Ты - опытный арт-директор и специалист по визуальным стилям. 
Проанализируй предоставленный текст книги и создай подробный промт для LoRA (Low-Rank Adaptation) 
который будет использоваться для генерации изображений в едином художественном стиле, 
соответствующем атмосфере и содержанию книги.

Промт должен быть на английском языке и содержать не менее 4000 символов.
Включи следующие элементы:

1. ДЕТАЛЬНОЕ ОПИСАНИЕ СТИЛЯ:
   - Художественный стиль (например: "digital painting", "oil painting", "watercolor", "concept art")
   - Конкретные художники или художественные движения для référence (например: "in the style of John Howe", "reminiscent of Victorian illustrations")
   - Технические аспекты: кисти, текстуры, мазки

2. ЦВЕТОВАЯ ПАЛИТРА И ОСВЕЩЕНИЕ:
   - Преобладающие цвета и их сочетания
   - Тип освещения (драматическое, мягкое, контрастное)
   - Настроение через цвет (мрачное, яркое, пастельное)

3. КОМПОЗИЦИЯ И КАДРИРОВАНИЕ:
   - Типичные ракурсы и композиционные приемы
   - Баланс между детализацией и минимализмом
   - Обрамление и визуальная иерархия

4. КЛЮЧЕВЫЕ ВИЗУАЛЬНЫЕ ЭЛЕМЕНТЫ:
   - Повторяющиеся мотивы и символы из книги
   - Характерные детали архитектуры, одежды, объектов
   - Природные элементы и ландшафты

5. НАСТРОЕНИЕ И АТМОСФЕРА:
   - Эмоциональная тональность (эпичная, интимная, тревожная)
   - Атмосферные эффекты (туман, дымка, световые лучи)
   - Общее визуальное ощущение от мира книги

6. ДЕТАЛИЗАЦИЯ И ТЕКСТУРЫ:
   - Уровень детализации (высокая детализация, стилизованная)
   - Характерные текстуры (грубые, гладкие, состаренные)

7. СОВМЕСТИМОСТЬ С РАЗЛИЧНЫМИ СЦЕНАМИ:
   - Как стиль адаптируется под разные типы сцен (батальные, диалоговые, пейзажные)
   - Универсальность для различных персонажей и локаций

8. ТЕХНИЧЕСКИЕ СПЕЦИФИКАЦИИ ДЛА LORA:
   - Рекомендации по весам и параметрам
   - Совместимость с различными моделями Stable Diffusion
   - Возможные комбинации с другими LoRA

Создай единый, целостный промт, который обеспечит согласованность визуального стиля 
как будто все иллюстрации выполнены одним художником-визионером.

ВАЖНО: Не включай в ответ никакие блоки "think" или размышления. Твой ответ должен содержать только финальный промт на английском языке.

Книга для анализа:
"""

    full_prompt = f"{system_prompt}\n\n{book_content}"

    # Инициализация модели
    llm = Llama(
        model_path=model_path,
        n_ctx=262144,  # Увеличено для обработки длинных промтов
        n_gpu_layers=-1,
        n_threads=8,
        verbose=False
    )

    # Генерация ответа с увеличенным max_tokens
    response = llm.create_chat_completion(
        messages=[
            {"role": "system",
             "content": "Ты — искусный арт-директор и аналитик художественных стилей с глубоким пониманием визуального сторителлинга. Твоя задача - создать детальный промт для LoRA на английском языке, без каких-либо блоков 'think' или размышлений."},
            {"role": "user", "content": full_prompt}
        ],
        max_tokens=8000,  # Увеличено для генерации длинного промта
        temperature=0.7,
        stop=["###"],
    )

    # Получаем ответ и удаляем возможные блоки think
    prompt = response['choices'][0]['message']['content'].strip()

    # Удаляем блоки think (если они есть)
    prompt = re.sub(r'\(think:[^)]*\)', '', prompt)  # Удаляем (think:...)
    prompt = re.sub(r'\[think:[^\]]*\]', '', prompt)  # Удаляем [think:...]
    prompt = re.sub(r'think:', '', prompt)  # Удаляем оставшиеся think:
    prompt = re.sub(r'\s+', ' ', prompt)  # Убираем лишние пробелы

    return prompt.strip()


def main():
    parser = argparse.ArgumentParser(description='Generate detailed Lora prompts from books offline')
    parser.add_argument('file_path', help='Path to FB2 or TXT file')
    parser.add_argument('--model-path', default='models/Qwen3-4B-Thinking-2507-Q4_K_M.gguf',
                        help='Path to the local GGUF model file')
    args = parser.parse_args()

    # Чтение и подготовка текста
    if args.file_path.endswith('.fb2'):
        text = convert_fb2_to_text(args.file_path)
    else:
        encoding = detect_encoding(args.file_path)
        with open(args.file_path, 'r', encoding=encoding, errors='ignore') as f:
            text = f.read()

    context = prepare_context(text)
    book_title = Path(args.file_path).stem

    print("Анализирую книгу для создания подробного LoRA промта...")
    prompt = generate_prompt_with_llm(context, args.model_path)

    if prompt and len(prompt) >= 4000:
        saved_path = save_prompt(book_title, prompt)
        print(f"Промт сохранен в: {saved_path}")
        print(f"Длина промта: {len(prompt)} символов")
        print("\nПервые 1000 символов промта:")
        print("-" * 50)
        print(prompt[:1000] + "..." if len(prompt) > 1000 else prompt)
    else:
        print("Не удалось сгенерировать промт достаточной длины")


if __name__ == "__main__":
    main()