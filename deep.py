import os
import numpy as np
from model import CAP

def keras_module(backend):
    os.environ['KERAS_BACKEND']=backend
    import keras
    if keras.backend.backend()!=backend: raise RuntimeError('Use a fresh process for backend selection')
    return keras

def fit_lstm(z,y,epochs,seed,backend):
    k=keras_module(backend);k.utils.set_random_seed(seed)
    m=k.Sequential([k.Input(shape=z.shape[1:]),k.layers.LSTM(32),k.layers.Dense(16,activation='relu'),k.layers.Dense(1)])
    m.compile(optimizer=k.optimizers.Adam(.003),loss='mse')
    m.fit(z,y.astype('float32')/CAP,batch_size=128,epochs=epochs,verbose=0)
    return m

def predict_lstm(m,z): return np.clip(m.predict(z,verbose=0).reshape(-1)*CAP,0,CAP)
