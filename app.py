import json
import numpy as np
from pathlib import Path

import tensorflow as tf
from werkzeug.utils import secure_filename
from flask import Flask, request, render_template, url_for

# Визначаємо кореневу директорію проєкту (тека, де лежить цей файл app.py)
# Path(__file__).resolve().parent гарантує абсолютний шлях незалежно від місця запуску
BASE_DIR = Path(__file__).resolve().parent

# Шляхи до навченої моделі та файлу з назвами класів
# Модель зберігається у форматі .keras (архітектура + ваги + вбудований preprocess)
MODEL_PATH = BASE_DIR / 'model' / 'cats_dogs.keras'
CLASSES_PATH = BASE_DIR / 'model' / 'class_names.json'

# Тека, куди будуть зберігатися завантажені користувачем зображення
UPLOAD_FOLDER = BASE_DIR / 'static' / 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# Створюємо екземпляр Flask-додатку
# https://flask.palletsprojects.com/en/latest/api/#flask.Flask
app = Flask(__name__)

# Налаштування: тека для завантажень і максимальний розмір файлу (10 МБ)
# https://flask.palletsprojects.com/en/latest/config/#MAX_CONTENT_LENGTH
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 МБ

# Завантажуємо модель один раз при старті додатку (а не при кожному запиті)
# Це економить час і пам'ять
# https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model
model = tf.keras.models.load_model(MODEL_PATH)

# Завантажуємо список класів у тому ж порядку, в якому модель видає індекси
# (наприклад, 0 -> 'cats', 1 -> 'dogs')
with open(CLASSES_PATH, 'r', encoding='utf-8') as f:
    class_names = json.load(f)


def allowed_file(filename: str) -> bool:
    """
    Перевіряє, чи має файл дозволене розширення.
    Захищає від завантаження довільних файлів.
    """
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(filepath: Path) -> tuple[str, float]:
    """
    Завантажує зображення, готує його для моделі і повертає
    передбачений клас + впевненість у відсотках.
    """
    # Завантажуємо зображення і одразу масштабуємо до 224x224
    # (розмір, на якому навчалася MobileNetV2)
    # https://www.tensorflow.org/api_docs/python/tf/keras/utils/load_img
    img = tf.keras.utils.load_img(filepath, target_size=(224, 224))
    
    # Перетворюємо PIL Image у numpy-масив форми (224, 224, 3) зі значеннями [0, 255]
    # https://www.tensorflow.org/api_docs/python/tf/keras/utils/img_to_array
    img_array = tf.keras.utils.img_to_array(img)
    
    # Модель очікує батч зображень форми (batch_size, 224, 224, 3)
    # Тому додаємо вимір батчу зліва -> (1, 224, 224, 3)
    # https://www.tensorflow.org/api_docs/python/tf/expand_dims
    img_array = tf.expand_dims(img_array, 0)
    
    # Робимо передбачення. verbose=0 приховує прогрес-бар
    # Модель уже містить preprocess_input всередині, 
    # тому додатково викликати його не потрібно
    # https://www.tensorflow.org/api_docs/python/tf/keras/Model#predict
    predictions = model.predict(img_array, verbose=0)
    
    # Знаходимо індекс класу з максимальною ймовірністю
    idx = int(np.argmax(predictions[0]))
    
    # Перетворюємо максимальну ймовірність у відсотки з двома знаками після коми
    confidence = round(float(np.max(predictions[0])) * 100, 2)
    
    return class_names[idx], confidence


@app.route('/', methods=['GET', 'POST'])
def index_view():
    """
    Головна сторінка: показує форму завантаження (GET)
    або обробляє завантажене зображення і показує результат (POST).
    """
    if request.method == 'POST':
        # Отримуємо файл із multipart/form-data
        # https://flask.palletsprojects.com/en/latest/api/#flask.Request.files
        file = request.files.get('file')
        
        if not file or file.filename == '':
            return render_template('index.html', error='Файл не вибрано!')
        
        # Перевіряємо розширення файлу
        if not allowed_file(file.filename):
            return render_template('index.html', error='Файл недозволеного формату!')
        
        # Очищаємо ім'я файлу від небезпечних символів (шляхів, спецсимволів тощо)
        # https://werkzeug.palletsprojects.com/en/latest/utils/#werkzeug.utils.secure_filename
        filename = secure_filename(file.filename)
        
        # Зберігаємо файл на диск
        save_path = UPLOAD_FOLDER / filename
        file.save(save_path)
        
        # Робимо передбачення за допомогою навченої моделі
        prediction, confidence = predict_image(save_path)
        
        # Генеруємо URL для відображення зображення через статичні файли Flask
        # https://flask.palletsprojects.com/en/latest/api/#flask.url_for
        image_url = url_for('static', filename=f'uploads/{filename}')
        
        # Повертаємо шаблон із результатами
        # https://flask.palletsprojects.com/en/latest/api/#flask.render_template
        return render_template(
            'index.html',
            image_url=image_url,
            prediction=prediction,
            confidence=confidence
        )
    
    # Якщо це GET-запит — просто показуємо порожню форму
    return render_template('index.html')


if __name__ == '__main__':
    # Запускаємо вбудований сервер розробки тільки при прямому запуску файлу
    # use_reloader=False запобігає подвійному завантаженню моделі
    # (інакше Flask перезавантажує процес і модель завантажується двічі)
    # https://flask.palletsprojects.com/en/latest/api/#flask.Flask.run
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)