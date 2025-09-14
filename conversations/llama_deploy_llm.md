Отличная идея! Создание автономного проекта с локальной LLM — это мощный подход для изолированных сред и гарантии конфиденциальности данных. Вот подробное руководство, как встроить `llama.cpp` в виртуальное окружение вашего проекта, чтобы всё работало без интернет-подключения.

### 🛠️ Подготовка автономного проекта

Для начала создайте структуру папок вашего проекта. Это поможет организовать зависимости, модели и код.

```bash
your_project/
├── venv/                 # Виртуальное окружение Python (создастся позже)
├── lib/                  # Для сторонних библиотек, требующих сборки
│   ├── llama.cpp/        # Исходный код llama.cpp
│   └── llama-cpp-python/ # Исходный код Python-биндингов (опционально)
├── models/               # Директория для хранения моделей GGUF
│   └── qwen3-4b-thinking-2507.Q4_K_M.gguf
├── src/                  # Код вашего приложения
│   └── book_analyzer.py
└── requirements.txt      # Файл зависимостей Python
```

### 📦 Шаг 1: Предварительная загрузка всех компонентов

Вам понадобится заранее скачать следующие компоненты на машине с интернет-подключением:

1.  **Модель**: Найдите и скачайте квантованную версию модели `Qwen3 4B Thinking 2507` в формате `.gguf`. Рекомендуется использовать квантизацию `Q4_K_M` или `Q5_K_M`  как оптимальный баланс между качеством, скоростью и размером модели. Например, `qwen3-4b-thinking-2507.Q4_K_M.gguf`. Положите файл модели в папку `your_project/models/`.

2.  **Исходный код llama.cpp**: Это основа для офлайн-работы.
    ```bash
    cd your_project/lib
    git clone https://github.com/ggerganov/llama.cpp
    ```

3.  **Исходный код llama-cpp-python (опционально, но рекомендуется)**: Если вы планируете использовать GPU или хотите избежать потенциальных проблем с совместимостью предсобранных wheels, клонируйте репозиторий.
    ```bash
    git clone https://github.com/abetlen/llama-cpp-python
    ```

### 🔧 Шаг 2: Сборка llama.cpp и подготовка офлайн-пакета

Теперь нужно собрать `llama.cpp` и создать переносимый пакет.

1.  **Соберите `llama.cpp`** :
    Перейдите в директорию `lib/llama.cpp` и выполните сборку.

    *   **Для CPU (базовый вариант)**:
        ```bash
        mkdir build
        cd build
        cmake ..
        cmake --build . --config Release -j
        ```
        После успешной сборки в `build/bin/` появятся бинарные файлы (`main`, `server`, `quantize`).

    *   **Для GPU (рекомендуется для скорости)**:
        Используйте флаги для поддержки вашего GPU (CUDA для NVIDIA, Metal для Apple Silicon и т.д.) .
        ```bash
        # Для NVIDIA CUDA
        cmake -B build -DGGML_CUDA=ON
        cmake --build build --config Release -j

        # Для Apple Metal
        CMAKE_ARGS="-DGGML_METAL=on" cmake -B build
        cmake --build build --config Release -j
        ```

2.  **Подготовьте пакет `llama-cpp-python`**:
    *   **Способ A: Использование предварительно собранного wheel** (проще):
        На машине с интернетом найдите подходящий wheel файл (`.whl`) для вашей ОС и архитектуры Python. Это можно сделать на сайте проекта или через `pip download`:
        ```bash
        pip download llama-cpp-python --platform manylinux2014_x86_64 --python-version 3.10 --abi cp310 --only-binary=:all: -d "wheels"
        ```
        Скопируйте скачанный `.whl`-файл в папку вашего проекта, например, `your_project/wheels/`.

    *   **Способ B: Сборка из исходников** (надежнее для офлайн-среды):
        Используйте заранее клонированный репозиторий `lib/llama-cpp-python`. На целевой машине вы сможете установить его, указав путь к локальной копии и скомпилированной библиотеке `libllama`.

### 🐍 Шаг 3: Создание виртуального окружения и офлайн-установка

Перенесите всю папку проекта на целевую машину. Теперь работаем там.

1.  **Создайте виртуальное окружение**:
    ```bash
    cd your_project
    python -m venv venv
    source venv/bin/activate  # Для Linux/macOS
    # или
    .\venv\Scripts\activate   # Для Windows
    ```

2.  **Установите `llama-cpp-python` офлайн**:
    *   **Если используете предварительно скачанный wheel**:
        ```bash
        pip install --no-index --find-links=./wheels/ llama_cpp_python-0.2.79-cp310-cp310-manylinux_2_31_x86_64.whl
        ```
        *Имя файла может отличаться.*

    *   **Если используете локальные исходники**:
        Этот способ требует, чтобы в системе были установлены компилятор C++ и CMake .
        ```bash
        # Укажите путь к собранной библиотеке llama.cpp
        export CMAKE_PREFIX_PATH=./lib/llama.cpp/build/bin/cmake/install_prefix  # Пример для Linux
        # Или скопируйте файлы libllama.a/.so/.dll в нужные места

        # Установите пакет из локальной директории
        pip install ./lib/llama-cpp-python/ --verbose
        ```
        Это скомпилирует Python-биндинги против уже собранной библиотеки `llama.cpp`.

3.  **Установите остальные зависимости**:
    Создайте файл `requirements.txt`:
    ```txt
    # requirements.txt
    requests
    # langchain  # Опционально, если решите использовать LangChain
    ```
    Установите их. Если и эти пакеты нужны офлайн, предварительно скачайте их wheels аналогичным образом.

### 🤖 Шаг 4: Модификация скрипта для работы с локальной моделью

Ваш скрипт нужно адаптировать для использования локального файла модели и, при необходимости, локального сервера.

**Основной вариант: Прямое использование `llama-cpp-python`**

Этот способ надежнее для офлайн-среды, так как не требует поднятия HTTP-сервера.

```python
# book_analyzer_offline.py
import argparse
import os
import re
from pathlib import Path
from llama_cpp import Llama  # Импортируем напрямую

# ... (функции convert_fb2_to_text, prepare_context, save_prompt остаются без изменений)

def generate_prompt_with_llm(book_content, model_path):
    """Генерация промта с использованием локальной модели через llama-cpp-python"""
    system_prompt = """Проанализируй книгу и создай промт для Lora (нейросети для генерации изображений). 
Промт должен описывать единый визуальный стиль для иллюстраций к книге, включая:
- Стиль художника (например: "в стиле Ван Гога")
- Технику исполнения (масло, акварель, цифровая живопись)
- Цветовую палитру
- Настроение и атмосферу
- Ключевые визуальные элементы
Промт должен быть на английском языке и содержать 50-80 слов."""

    full_prompt = f"{system_prompt}\n\nТекст книги:\n{book_content}"

    # Инициализация модели
    llm = Llama(
        model_path=model_path,
        n_ctx=8192,  # Размер контекста
        n_gpu_layers=-1,  # Загрузить все слои на GPU (если доступно)
        n_threads=8,      # Количество потоков для CPU
        verbose=False
    )

    # Формирование сообщения для модели с инструкцией
    response = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": "Ты — искусный арт-директор и аналитик художественных стилей."},
            {"role": "user", "content": full_prompt}
        ],
        max_tokens=500,
        temperature=0.7,
        stop=["###"],
    )

    return response['choices'][0]['message']['content'].strip()

def main():
    parser = argparse.ArgumentParser(description='Generate Lora prompts from books offline')
    parser.add_argument('file_path', help='Path to FB2 or TXT file')
    parser.add_argument('--model-path', default='./models/qwen3-4b-thinking-2507.Q4_K_M.gguf',
                       help='Path to the local GGUF model file')
    args = parser.parse_args()

    # ... (логика чтения файла и подготовки контекста остается прежней)

    print("Анализирую книгу локальной моделью...")
    prompt = generate_prompt_with_llm(context, args.model_path)

    if prompt:
        saved_path = save_prompt(book_title, prompt)
        print(f"Промт сохранен в: {saved_path}")
        print("\nСгенерированный промт:")
        print("-" * 50)
        print(prompt)
    else:
        print("Не удалось сгенерировать промт")

if __name__ == "__main__":
    main()
```

**Альтернативный вариант: Запуск локального сервера API**

Если вы хотите использовать LangChain или привыкли работать через API, вы можете запустить сервер из скрипта .

1.  **Запустите сервер в фоновом режиме**:
    Вам потребуется запустить бинарный файл `server` из собранной `llama.cpp`.
    ```bash
    ./lib/llama.cpp/build/bin/server -m ./models/qwen3-4b-thinking-2507.Q4_K_M.gguf -c 8192 --host 127.0.0.1 --port 8080
    ```

2.  **Модифицируйте скрипт для отправки запросов на localhost**:
    В функции `generate_prompt_with_llm` из вашего исходного скрипта просто измените `api_url` на `"http://localhost:8080/v1/completions"`.

### ✅ Шаг 5: Запуск и проверка

1.  Активируйте виртуальное окружение.
2.  Убедитесь, что модель лежит по правильному пути.
3.  Запустите ваш скрипт:
    ```bash
    python src/book_analyzer_offline.py path/to/your/book.fb2
    ```

Всё должно работать полностью автономно.

### ⚠️ Ключевые моменты и возможные проблемы

*   **Системные зависимости**: Даже в venv, таким библиотекам как `llama-cpp-python` могут потребоваться системные библиотеки (например, `libstdc++`, `CUDA drivers`, `Metal Framework`). Убедитесь, что они установлены на целевой машине .
*   **Совместимость**: Квантованная модель, собранная библиотека `llama.cpp` и Python-биндинги должны быть совместимы по версиям. Использование последних стабильных версий на момент создания проекта минимизирует риски.
*   **Производительность**: Для ускорения inference используйте доступные GPU (через флаги `n_gpu_layers` и `-DGGML_CUDA=ON` или `-DGGML_METAL=ON` при сборке) .
*   **Память**: Убедитесь, что на целевой машине достаточно оперативной памяти и VRAM (для GPU) для загрузки выбранной модели.

Этот подход требует больше первоначальных усилий для настройки, но в результате вы получите полностью самодостаточный и портативный проект, способный работать в полностью изолированных средах.