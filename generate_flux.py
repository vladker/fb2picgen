from diffusers import FluxPipeline
import torch
import logging
import os

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Flux_Generation")

# Путь к локальной директории с моделью
model_path = r"C:\Users\rogac\PycharmProjects\fb2picgen\models\FLUX.1-dev"

try:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Директория с моделью не найдена: {model_path}")

    # Убираем variant="fp16", оставляем torch_dtype=torch.float16
    pipe = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,  # Преобразование весов в float16
        # variant="fp16",  # Этот параметр удаляем
        local_files_only=True
    )
    logger.info("Модель Flux успешно загружена из локальных файлов")

except Exception as e:
    logger.error(f"Ошибка при загрузке модели: {str(e)}")
    raise

# Для экономии памяти используем cpu offload
pipe.enable_model_cpu_offload()

# Генерация изображения
prompt = "Warhammer 40000, epic space battle, cosmic horror, intricate details, 8K resolution"

try:
    image = pipe(
        prompt=prompt,
        height=768,
        width=768,
        guidance_scale=3.5,
        num_inference_steps=20,
        max_sequence_length=512,
    ).images[0]

    image.save("generated_image_flux.png")
    logger.info("Изображение успешно сгенерировано и сохранено!")

except Exception as e:
    logger.error(f"Ошибка при генерации изображения: {str(e)}")
    raise