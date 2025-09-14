from diffusers import FluxPipeline
import torch
import logging
import os
from PIL import Image
import gc
import time

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Flux_Generation")


class FluxModelManager:
    def __init__(self, model_path=None):
        self.model_path = model_path or r"C:\Users\rogac\PycharmProjects\fb2picgen\models\FLUX.1-dev"
        self.pipe = None
        self.is_loaded = False

    def load_model(self):
        """Загружает модель один раз и сохраняет в памяти"""
        if self.is_loaded and self.pipe is not None:
            logger.info("Модель уже загружена в памяти")
            return self.pipe

        try:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Директория с моделью не найдена: {self.model_path}")

            # Очистка памяти перед загрузкой модели
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Загрузка пайплайна с оптимизацией для GPU
            self.pipe = FluxPipeline.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="cuda",
                local_files_only=True,
                low_cpu_mem_usage=True
            )

            # Увеличиваем максимальную длину последовательности для текстового энкодера
            if hasattr(self.pipe, 'text_encoder') and hasattr(self.pipe.text_encoder.config, 'max_position_embeddings'):
                self.pipe.text_encoder.config.max_position_embeddings = 128

            if hasattr(self.pipe, 'tokenizer'):
                self.pipe.tokenizer.model_max_length = 128

            self.is_loaded = True
            logger.info("Модель Flux успешно загружена и сохранена в памяти")
            return self.pipe

        except Exception as e:
            logger.error(f"Ошибка при загрузке модели: {str(e)}")
            raise

    def generate_image(self, prompt, output_path="generated_image.png", height=256, width=256):
        """Генерирует изображение с использованием загруженной модели"""
        if not self.is_loaded or self.pipe is None:
            self.load_model()

        try:
            # Сокращаем промт до увеличенного ограничения модели (128 токенов)
            short_prompt = truncate_prompt_to_token_limit(prompt, max_tokens=128)
            logger.info(f"Используется промт длиной {len(short_prompt)} символов")

            # Генерация изображения с оптимизированными параметрами
            image = self.pipe(
                prompt=short_prompt,
                height=height,
                width=width,
                guidance_scale=3.5,
                num_inference_steps=20,
                max_sequence_length=128,  # Увеличено с 256 до 128
            ).images[0]

            # Сохранение изображения
            image.save(output_path)
            logger.info(f"Изображение успешно сгенерировано и сохранено: {output_path}")

            return image

        except Exception as e:
            logger.error(f"Ошибка при генерации изображения: {str(e)}")
            raise

    def unload_model(self):
        """Выгружает модель из памяти"""
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            self.is_loaded = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Модель Flux успешно выгружена из памяти")


# Глобальный экземпляр менеджера модели
flux_manager = FluxModelManager()


def truncate_prompt_to_token_limit(prompt, max_tokens=128):
    """
    Улучшенная функция для сокращения промта до ограничения токенов.
    """
    # Эмпирическое приближение: в среднем 1 токен ≈ 4 символа на английском
    # Для русского языка используем ≈ 3 символа на токен
    max_length = max_tokens * 3  # Уменьшено для лучшей точности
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
    return flux_manager.generate_image(prompt, output_path)


def _generate_image_reduced_resolution(prompt, output_path):
    """
    Вспомогательная функция для генерации с уменьшенным разрешением (384x384)
    """
    return flux_manager.generate_image(prompt, output_path, height=384, width=384)


def generate_image_with_memory_optimization(prompt, output_path, max_retries=3):
    """
    Функция генерации изображения с повторными попытками и оптимизацией памяти
    """
    for attempt in range(max_retries):
        try:
            # Увеличиваем задержку между попытками
            if attempt > 0:
                wait_time = 10 * attempt
                logger.info(f"Повторная попытка {attempt}/{max_retries} через {wait_time} секунд...")
                time.sleep(wait_time)

            # Вызываем функцию генерации
            return generate_image_from_prompt(prompt, output_path)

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

    return None


# Функция для явной загрузки модели (опционально)
def load_flux_model():
    """Явно загружает модель Flux в память"""
    return flux_manager.load_model()


# Функция для явной выгрузки модели (опционально)
def unload_flux_model():
    """Явно выгружает модель Flux из памяти"""
    flux_manager.unload_model()