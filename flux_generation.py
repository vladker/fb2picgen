from diffusers import FluxPipeline
import torch
import logging
import os
from PIL import Image
import re
import gc
import time

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Flux_Generation")

# Сохраняем оригинальную функцию
_original_generate_image_from_prompt = None

def truncate_prompt_to_token_limit(prompt, max_tokens=77):
    """
    Улучшенная функция для сокращения промта до ограничения токенов.
    """
    # Эмпирическое приближение: в среднем 1 токен ≈ 4 символа на английском
    max_length = max_tokens * 4
    if len(prompt) > max_length:
        logger.warning(f"Промт слишком длинный ({len(prompt)} символов), сокращаем до {max_length}")
        # Находим последний пробел перед ограничением, чтобы не обрезать слово
        truncated = prompt[:max_length]
        last_space = truncated.rfind(' ')
        if last_space > 0:
            truncated = truncated[:last_space]
        return truncated + "..."
    return prompt


def generate_image_from_prompt(prompt, output_path="generated_image.png"):
    """
    Генерирует изображение по промту с помощью модели Flux с оптимизацией памяти
    """
    # Путь к локальной директории с моделью
    model_path = r"C:\Users\rogac\PycharmProjects\fb2picgen\models\FLUX.1-dev"

    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Директория с моделью не найдена: {model_path}")

        # Сокращаем промт до ограничения модели
        short_prompt = truncate_prompt_to_token_limit(prompt)
        logger.info(f"Используется промт длиной {len(short_prompt)} символов")

        # Очистка памяти перед загрузкой модели
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Загрузка пайплайна с оптимизацией для GPU
        pipe = FluxPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="cuda",
            local_files_only=True,
            low_cpu_mem_usage=True  # Добавляем экономию памяти CPU
        )

        logger.info("Модель Flux успешно загружена из локальных файлов")

        # Генерация изображения с оптимизированными параметрами
        image = pipe(
            prompt=short_prompt,
            height=256,  # Оптимальное разрешение для баланса качества/памяти
            width=256,
            guidance_scale=3.5,
            num_inference_steps=20,
            max_sequence_length=77,
        ).images[0]

        # Сохранение изображения
        image.save(output_path)
        logger.info(f"Изображение успешно сгенерировано и сохранено: {output_path}")

        # Очистка памяти
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return image

    except Exception as e:
        logger.error(f"Ошибка при генерации изображения: {str(e)}")
        # Очистка памяти даже при ошибке
        if 'pipe' in locals():
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


def _generate_image_reduced_resolution(prompt, output_path):
    """
    Вспомогательная функция для генерации с уменьшенным разрешением (384x384)
    """
    model_path = r"C:\Users\rogac\PycharmProjects\fb2picgen\models\FLUX.1-dev"

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        pipe = FluxPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            local_files_only=True
        )

        image = pipe(
            prompt=truncate_prompt_to_token_limit(prompt),
            height=384,
            width=384,
            guidance_scale=3.5,
            num_inference_steps=15,
        ).images[0]

        image.save(output_path)

        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return image

    except Exception as e:
        logger.error(f"Ошибка при генерации с уменьшенным разрешением: {str(e)}")
        if 'pipe' in locals():
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


def generate_image_with_memory_optimization(prompt, output_path, max_retries=3):
    """
    Функция генерации изображения с повторными попытками и оптимизацией памяти
    """
    global _original_generate_image_from_prompt  # Теперь мы работаем с глобальной переменной, но ТОЛЬКО один раз

    # Инициализируем оригинальную функцию, если ещё не сделано
    if _original_generate_image_from_prompt is None:
        _original_generate_image_from_prompt = generate_image_from_prompt

    for attempt in range(max_retries):
        try:
            # Увеличиваем задержку между попытками
            if attempt > 0:
                wait_time = 10 * attempt
                logger.info(f"Повторная попытка {attempt}/{max_retries} через {wait_time} секунд...")
                time.sleep(wait_time)

            # Вызываем оригинальную функцию
            return _original_generate_image_from_prompt(prompt, output_path)

        except torch.cuda.OutOfMemoryError:
            logger.warning(f"Нехватка памяти GPU при попытке {attempt + 1}")

            # Если это вторая или третья попытка — используем уменьшенное разрешение
            if attempt >= 1:
                logger.info("Переключаемся на режим уменьшенного разрешения (384x384)")
                return _generate_image_reduced_resolution(prompt, output_path)

            # Очистка памяти
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            logger.error(f"Ошибка при попытке {attempt + 1}: {str(e)}")
            if attempt == max_retries - 1:
                raise

    # Этот код никогда не достигнется, но для полноты
    return None