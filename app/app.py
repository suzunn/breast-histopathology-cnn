import cv2
import numpy as np
import streamlit as st
from tensorflow import keras

# Modeli yükle
model = keras.models.load_model("kanser.h5")

# Streamlit uygulamasını yapılandır
st.title("Hastalık Tahmini Uygulaması")
st.write("Yüklediğiniz fotoğraflardaki hastalığı tahmin eden bir model kullanarak tahmin yapar.")

# Dosya yükleme arayüzünü oluştur
uploaded_files = st.file_uploader("Fotoğrafları yükleyin", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

# Fotoğrafları tahmin etme işlemini yap
for i, uploaded_file in enumerate(uploaded_files):
    # Fotoğrafı yükle
    image = cv2.imdecode(np.frombuffer(uploaded_file.read(), np.uint8), 1)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # model RGB görüntülerle eğitildi

    # Fotoğrafı 50x50 boyutuna yeniden boyutlandır
    resized_image = cv2.resize(image, (50, 50))

    # Resmi kanal başına normalleştir
    normalized_image = resized_image / 255.0

    # Boyutu genişlet
    input_image = np.expand_dims(normalized_image, axis=0)

    # Tahmin yap
    prediction = model.predict(input_image)
    predicted_class = np.argmax(prediction)

    # Tahmin sonucunu yorumla
    if predicted_class == 0:
        result = "Hastalık yok"
    else:
        result = "Hastalık var"

    # Sonucu göster
    st.image(image, caption='Yüklenen Fotoğraf', use_column_width=True)
    st.write("Tahmin sonucu:", result)

    # Doğru veya yanlış işaretleyin
    correct_label = st.radio(f"Tahmin doğru mu? (Fotoğraf {i+1})", ("Evet", "Hayır"), key=f"radio_{i}")

    # Modeli eğitmek için kullanıcı geri bildirimini kaydedin
    # Burada gerçek etiketi ve kullanıcının doğru/yanlış geri bildirimini modeli eğitmek için kullanabilirsiniz
    # ...

    # Doğru veya yanlış işaretleme için işaretleri göster
    if correct_label == "Evet":
        st.write("Doğru ✅")
    else:
        st.write("Yanlış ❌")
