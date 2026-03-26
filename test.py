# paste this in a separate python file and run it
# to debug what grad_model actually outputs
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("model/best_model_phase2.keras")

last_conv_layer = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

print("Last conv layer:", last_conv_layer)

grad_model = tf.keras.models.Model(
    inputs  = model.inputs,
    outputs = [model.get_layer(last_conv_layer).output, model.output]
)

dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
outputs = grad_model(dummy)

print("Type of outputs:",      type(outputs))
print("Type of outputs[0]:",   type(outputs[0]))
print("Type of outputs[1]:",   type(outputs[1]))
print("outputs[1] value:",     outputs[1])