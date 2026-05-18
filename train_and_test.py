
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.utils import load_img, img_to_array

# Step 1: Initialize CNN
MesinKlasifikasi = Sequential()

# Step 2: Convolution
MesinKlasifikasi.add(Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))

# Step 3: Pooling
MesinKlasifikasi.add(MaxPooling2D(pool_size=(2, 2)))

# Step 4: Flattening
MesinKlasifikasi.add(Flatten())

# Step 5: Full connection
MesinKlasifikasi.add(Dense(units=128, activation='relu'))
MesinKlasifikasi.add(Dense(units=1, activation='sigmoid'))

# Compiling the CNN
MesinKlasifikasi.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Data Preprocessing
train_datagen = ImageDataGenerator(rescale=1./255,
                                   shear_range=0.2,
                                   zoom_range=0.2,
                                   horizontal_flip=True)

test_datagen = ImageDataGenerator(rescale=1./255)

# Loading the dataset
training_set = train_datagen.flow_from_directory('training_set',
                                                 target_size=(128, 128),
                                                 batch_size=32,
                                                 class_mode='binary')

test_set = test_datagen.flow_from_directory('test_set',
                                            target_size=(128, 128),
                                            batch_size=32,
                                            class_mode='binary')

# Training the model
MesinKlasifikasi.fit(training_set,
                    steps_per_epoch=len(training_set),
                    epochs=5,
                    validation_data=test_set,
                    validation_steps=len(test_set))

# Save the model
MesinKlasifikasi.save('cat_dog_model.keras')
print("Model saved as cat_dog_model.keras")

# Testing functionality
def test_on_folder(folder_path, prefix, start_idx, end_idx):
    count_dog = 0
    count_cat = 0
    print(f"\nTesting on {folder_path}...")
    for i in range(start_idx, end_idx + 1):
        img_path = os.path.join(folder_path, f"{prefix}.{i}.jpg")
        if not os.path.exists(img_path):
            continue
            
        test_image = load_img(img_path, target_size=(128, 128))
        test_image = img_to_array(test_image)
        test_image = np.expand_dims(test_image, axis=0)
        result = MesinKlasifikasi.predict(test_image, verbose=0)
        
        if result[0][0] <= 0.5:
            prediction = 'cat'
            count_cat += 1
        else:
            prediction = 'dog'
            count_dog += 1
        
        if (i - start_idx) % 20 == 0:
            print(f"Image {i}: Predicted {prediction}")

    print(f"Results for {prefix}: Dogs={count_dog}, Cats={count_cat}")

# Run a sample test
test_on_folder('test_set/dogs', 'dog', 4001, 4100)
test_on_folder('test_set/cats', 'cat', 4001, 4100)
