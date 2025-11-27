import tensorflow as tf
from tensorflow import keras
from keras import backend as K
import mlflow
import numpy as np

# ----------------------------

# Dice & IoU Metrics

# ----------------------------

def dice_coeff(y_true, y_pred, smooth=1.0):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def iou_metric(y_true, y_pred, smooth=1.0):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

# ----------------------------

# U-Net Blocks

# ----------------------------

def conv_block(input_tensor, num_filters):
    x = keras.layers.Conv2D(num_filters, (3,3), padding='same')(input_tensor)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    x = keras.layers.Conv2D(num_filters, (3,3), padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation('relu')(x)
    return x

def build_unet(input_shape=(128,128,1)):
    inputs = keras.Input(input_shape)


    # Encoder
    c1 = conv_block(inputs, 32)
    p1 = keras.layers.MaxPooling2D((2,2))(c1)

    c2 = conv_block(p1, 64)
    p2 = keras.layers.MaxPooling2D((2,2))(c2)

    c3 = conv_block(p2, 128)
    p3 = keras.layers.MaxPooling2D((2,2))(c3)

    # Bottleneck
    b = conv_block(p3, 256)

    # Decoder
    u1 = keras.layers.Conv2DTranspose(128, (2,2), strides=(2,2), padding='same')(b)
    u1 = keras.layers.Concatenate()([u1, c3])
    d1 = conv_block(u1, 128)

    u2 = keras.layers.Conv2DTranspose(64, (2,2), strides=(2,2), padding='same')(d1)
    u2 = keras.layers.Concatenate()([u2, c2])
    d2 = conv_block(u2, 64)

    u3 = keras.layers.Conv2DTranspose(32, (2,2), strides=(2,2), padding='same')(d2)
    u3 = keras.layers.Concatenate()([u3, c1])
    d3 = conv_block(u3, 32)

    outputs = keras.layers.Conv2D(1, (1,1), activation='sigmoid')(d3)

    model = keras.Model(inputs=[inputs], outputs=[outputs])
    return model


# ----------------------------

# Example Training (dummy data)

# ----------------------------

if __name__ == "__main__":
    # Dummy data for demonstration
    X = np.random.rand(10, 128, 128, 1).astype(np.float32)
    Y = np.random.randint(0,2,(10,128,128,1)).astype(np.float32)

    model = build_unet()
    model.compile(optimizer='adam', loss='binary_crossentropy', 
                metrics=[dice_coeff, iou_metric])

    # ----------------------------
    # MLflow Tracking
    # ----------------------------
    mlflow.set_experiment("U-Net_Segmentation")
    with mlflow.start_run(run_name="UNet_Baseline"):
        model_config = model.to_json()
        mlflow.log_dict({"model_config": model_config}, "artifacts/model_architecture.json")
        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("loss", "binary_crossentropy")
        mlflow.log_param("input_shape", (128,128,1))
        
        history = model.fit(X, Y, epochs=2, batch_size=2, verbose=1)
        mlflow.log_metric("final_dice", history.history['dice_coeff'][-1])
        mlflow.log_metric("final_iou", history.history['iou_metric'][-1])

    print("Training complete and MLflow metrics logged.")


# ----------------------------

# Simple Conv3D Block

# ----------------------------

def simple_conv3d_block(input_shape=(32,32,32,1)):
    inputs = keras.Input(input_shape)
    x = keras.layers.Conv3D(16, (3,3,3), activation='relu', padding='same')(inputs)
    x = keras.layers.MaxPool3D((2,2,2))(x)
    x = keras.layers.Conv3D(32, (3,3,3), activation='relu', padding='same')(x)
    x = keras.layers.MaxPool3D((2,2,2))(x)
    x = keras.layers.Flatten()(x)
    outputs = keras.layers.Dense(1, activation='sigmoid')(x)
    return keras.Model(inputs, outputs)

# Example MLflow logging for Conv3D block

if __name__ == "**main**":
    mlflow.set_experiment("3D_Volumetric_Analysis")
    with mlflow.start_run(run_name="Conv3D_Baseline"):
        model_3d = simple_conv3d_block()
        model_config = model_3d.to_json()
        mlflow.log_dict({"model_config": model_config}, "artifacts/model_architecture.json")
        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("filters_start", 16)
        # Simulated metric
        mlflow.log_metric("dummy_val_loss", 0.5)
    print("MLflow tracking complete for 3D block experiment.")
