# -*- coding: utf-8 -*-
"""
Created on Sun Aug 20 23:24:48 2023

@author: sthef
"""

from keras.models import Sequential

from keras.layers import Conv2D, MaxPooling2D, Flatten,Dense,Dropout

from keras.layers.normalization.batch_normalization import BatchNormalization

from keras.preprocessing.image import ImageDataGenerator

import numpy as np

#from keras.preprocessing import image

from tensorflow.keras.preprocessing import image

 

#Construção da rede neural convolucional(preprocessamento)

classificador = Sequential()


#1ª etapa: operador de convolução

classificador.add(Conv2D(32,(3,3),input_shape=(64,64,3),activation='relu'))

classificador.add(BatchNormalization())

 

#2ª etapa: fazerndo o pooling

classificador.add(MaxPooling2D(pool_size=(2,2)))

classificador.add(Conv2D(32,(3,3),input_shape=(64,64,3),activation='relu'))

classificador.add(BatchNormalization())

classificador.add(MaxPooling2D(pool_size=(2,2)))

 

#3ª etapa: Fazendo o flattening

classificador.add(Flatten())

 

#Construção da rede neural densa (4ª Etapa)

classificador.add(Dense(units=128, activation='relu'))

classificador.add(Dropout(0.2))

classificador.add(Dense(units=128, activation='relu'))

classificador.add(Dropout(0.2))

classificador.add(Dense(units=1, activation='sigmoid'))

 

classificador.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

 

#Processo de augumentation

gerador_treinamento = ImageDataGenerator(rescale = 1./255,

                                         rotation_range = 7,

                                         horizontal_flip = True,

                                         shear_range = 0.2,

                                         height_shift_range = 0.07,

                                         zoom_range = 0.2)

gerador_teste = ImageDataGenerator(rescale = 1./255)

 

#Fazendo o treinamento com as imagens

base_treinamento = gerador_treinamento.flow_from_directory('./training',

                                                           target_size = (64, 64),

                                                           batch_size = 67,

                                                           class_mode = 'binary')

 

base_teste = gerador_teste.flow_from_directory('./test',

                                               target_size = (64, 64),

                                               batch_size = 32,

                                               class_mode = 'binary')

classificador.fit_generator(base_treinamento, steps_per_epoch=5233/67,
                            epochs=55, validation_data=base_teste,
                            validation_steps=624/32)

# Salvando os resultados em um arquivo CSV e criando um gráfico de dispersão
previsoes = classificador.predict_generator(base_teste, steps=len(base_teste), verbose=1)
previsoes_binarias = (previsoes > 0.5).astype(int)

# Obtendo as verdadeiras classes do conjunto de teste
y_true = base_teste.classes

# Criando um DataFrame do pandas com os resultados
resultados_df = pd.DataFrame({'Previsao': previsoes.flatten(), 'Real': y_true})

# Salvando os resultados em um arquivo CSV
resultados_df.to_csv('resultados.csv', index=False)

# Geração do gráfico de dispersão
plt.figure(figsize=(10, 6))
plt.scatter(resultados_df.index, resultados_df['Real'], label='Real', marker='o')
plt.scatter(resultados_df.index, resultados_df['Previsao'], label='Previsao', marker='x')
plt.xlabel('Amostra')
plt.ylabel('Classe (0 - Normal, 1 - Pneumonia)')
plt.title('Resultados da Previsão vs. Realidade')
plt.legend()
plt.show()

print(classificador.summary())
classificador.save('saved_model/my_model.h5') 

# Previsão de uma imagem
imagem_teste = image.load_img('./test/normal/IM-0001-0001.jpeg',
                              target_size=(64, 64))

imagem_teste = image.img_to_array(imagem_teste)
imagem_teste /= 255
imagem_teste = np.expand_dims(imagem_teste, axis=0)

previsao = classificador.predict(imagem_teste)
previsao = (previsao > 0.5)

# Resultados da previsão
if previsao == True:
    print("A imagem desse raio x mostra um pulmão com pneumonia")
else:
    print("A imagem desse raio x mostra um pulmão normal")

base_treinamento.class_indices