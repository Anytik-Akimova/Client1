import tensorflow as TF
import streamlit as ST
import numpy as NP
from pathlib import Path

# Шлях до файлу (з кодом)
current_file = Path(__file__).resolve()
# Шлях до папки проекту (де знаходиться цей файл)
project_route = current_file.parent

model_file = 'fruit_veg_mobilenet.keras'
# Шлях до моделі
model_path = str(project_route) + '/' + model_file

model = TF.keras.models.load_model(model_path)
ST.header('Fruit/Vegetables object Classification')

data_cat = ['apple', 'banana', 'beetroot', 'bell pepper', 'cabbage', 'capsicum', 'carrot', 'cauliflower', 
            'chilli pepper', 'corn', 'cucumber', 'eggplant', 'garlic', 'ginger', 'grapes', 'jalepeno', 'kiwi', 
            'lemon', 'lettuce', 'mango', 'onion', 'orange', 'paprika', 'pear', 'peas', 'pineapple', 'pomegranate', 'potato', 
            'raddish', 'soy beans', 'spinach', 'sweetcorn', 'sweetpotato', 'tomato', 'turnip', 'watermelon']

uploaded_files = ST.file_uploader('Оберіть файл(и)', type = ['jpg', 'jpeg', 'png', 'gif', 'ico'], accept_multiple_files=True)

display_text1 = [''] * len(uploaded_files)
display_text2 = [''] * len(uploaded_files)

if uploaded_files is not None:
    for i in range(len(uploaded_files)):
        current_file = uploaded_files[i]
        
        img_width = 224
        img_height = 224

        # Завантаження зображення
        image_load = TF.keras.utils.load_img(current_file, target_size = (img_width, img_height)) # target_size - цільовий розмір
        # Бітове представлення зображення
        img_array = TF.keras.utils.img_to_array(image_load) / 255.0   # Нормалізація пікселів (ділення на 255 для отримання значень від 0 до 1)
        # Робоча версія байтового масиву
        img_bat = TF.expand_dims(img_array,0)

        predict = model.predict(img_bat)
        # result = TF.nn.softmax(predict)  # nn - вбудована мережа, яка була знайдена в моделі
        result = predict
       

        accuracy = round(NP.max(result)*100, 2)
        display_text1[i] = data_cat[NP.argmax(result)]    #  Так само через np.argmax() ми отримуємо індекс найбільшого елемента в масиві результатів, який відповідає категорії з найбільшою ймовірністю
        display_text2[i] = str(accuracy) + '%'


    cols = ST.columns(len(uploaded_files))
    for i in range(len(uploaded_files)):
        with cols[i]:
            ST.image(uploaded_files[i], width=200)
            ST.markdown(
                f'''<div style="padding-right: {i+20}px; display: flex; flex-direction: row; align-items: center; justify-content: center; gap: 10px; margin-bottom: 20px;">
                        <div>
                            <div style="font-size: 32px; color: lightgreen; ">
                                {display_text1[i]}
                            </div> 
                            <div style="font-size: 32px; color: lightskyblue;">
                                {display_text2[i]}
                            </div>
                        </div>
                    </div>            
                ''',
                unsafe_allow_html=True   # Атрибут, іменований аргумент - попередження, що ми дозволяємо міняти html стандартних елементів
            )