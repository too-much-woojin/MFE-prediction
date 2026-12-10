"""Training loss and the two metrics logged during training.

custom_loss = 3 (1 - R^2_batch) + 3 Huber(delta = 1) + 3 RMSE(asinh y, asinh y_hat)
The R^2 term is computed within the batch, the Huber term is robust to the few very stable strands, and the asinh
term plays the role of a log-scale error that is safe for negative energies.
"""
import tensorflow as tf
from tensorflow.keras import backend as K


def r2(y_true, y_pred):
    ss_res = K.sum(K.square(y_true - y_pred)); ss_tot = K.sum(K.square(y_true - K.mean(y_true)))
    return 1 - ss_res / (ss_tot + K.epsilon())


def mre(y_true, y_pred, epsilon=1e-5):
    y_true = tf.cast(y_true, tf.float32); y_pred = tf.cast(y_pred, tf.float32)
    rel = tf.abs(y_true - y_pred) / (tf.abs(y_true) + epsilon)
    mask = tf.cast(tf.not_equal(y_true, 0.0), tf.float32); count = tf.reduce_sum(mask)
    return tf.cond(tf.equal(count, 0.0), lambda: 0.0, lambda: tf.reduce_sum(rel * mask) / count)


def custom_loss(y_true, y_pred):
    ss_res = tf.reduce_sum(tf.square(y_true - y_pred)); ss_tot = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    r2_score = 1.0 - ss_res / (ss_tot + K.epsilon())
    huber = tf.reduce_mean(tf.keras.losses.Huber(delta=1.0, reduction=tf.keras.losses.Reduction.NONE)(y_true, y_pred))
    asinh_rmse = tf.sqrt(tf.reduce_mean(tf.square(tf.asinh(y_true) - tf.asinh(y_pred))))
    return 3.0 * (1.0 - r2_score) + 3.0 * huber + 3.0 * asinh_rmse
