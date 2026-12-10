"""Model definitions.

Three sequence-to-scalar regressors that map a DNA strand (one-hot, zero-padded to a fixed length) to its
minimum free energy (kcal/mol):

  conformer            3 Conformer blocks, convolution module with one depthwise kernel (127)
  conformer_inception  3 Conformer blocks, convolution module with four parallel depthwise kernels (15/31/63/127)
  bilstm_transformer   BiLSTM -> Transformer block -> attention pooling (Lin et al. 2023 layout, one-hot input)

Both Conformer variants take the input through a 5-token embedding (A, C, G, T, PAD) and finish with an attention
pooling that ignores padded positions, so a strand shorter than the padded length is not contaminated by the padding.
All hyper-parameters below are the ones used for the reported results.
"""
import math
import tensorflow as tf
from tensorflow.keras import layers, Model

PAD_ID = 4           # index of the padding token in the Conformer embedding
N_TOKENS = 5         # A, C, G, T, PAD


# --------------------------------------------------------------------------- input / pooling
@tf.keras.utils.register_keras_serializable(package="mfe")
class OneHotToIndex(layers.Layer):
    """(B, L, 4) one-hot -> (B, L) int32 token index; an all-zero row (padding) becomes PAD_ID."""
    def __init__(self, pad_id=PAD_ID, **kw):
        super().__init__(**kw); self.pad_id = int(pad_id)

    def call(self, onehot):
        is_pad = tf.reduce_sum(tf.cast(onehot, tf.int32), axis=-1) == 0
        idx = tf.argmax(onehot, axis=-1, output_type=tf.int32)
        return tf.where(is_pad, tf.fill(tf.shape(idx), self.pad_id), idx)

    def get_config(self):
        return {**super().get_config(), "pad_id": self.pad_id}


@tf.keras.utils.register_keras_serializable(package="mfe")
class MaskedAttentionPooling(layers.Layer):
    """Single-head attention pooling over positions: softmax(QK^T / sqrt(d)) V summed over positions.
    Padded positions (idx == pad_id) are removed from the keys and from the final sum."""
    def __init__(self, d_model, pad_id=PAD_ID, **kw):
        super().__init__(**kw); self.d_model = int(d_model); self.pad_id = int(pad_id)
        self.q = layers.Dense(self.d_model); self.k = layers.Dense(self.d_model); self.v = layers.Dense(self.d_model)

    def call(self, inputs):
        x, idx = inputs
        valid = tf.cast(tf.not_equal(idx, self.pad_id), x.dtype)                 # (B, L)
        Q, K, V = self.q(x), self.k(x), self.v(x)
        scores = tf.matmul(Q, K, transpose_b=True) / math.sqrt(self.d_model)      # (B, L, L)
        scores = scores + (1.0 - valid)[:, None, :] * tf.cast(-1e9, x.dtype)
        alpha = tf.nn.softmax(scores, axis=-1)
        context = tf.matmul(alpha, V) * valid[:, :, None]
        return tf.reduce_sum(context, axis=1)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "pad_id": self.pad_id}


def attention_pooling(x, d_model):
    """Unmasked attention pooling used by the BiLSTM-Transformer (its Masking layer handles the padding)."""
    Q = layers.Dense(d_model)(x); K = layers.Dense(d_model)(x); V = layers.Dense(d_model)(x)
    scores = tf.matmul(Q, layers.Permute((2, 1))(K)) / math.sqrt(d_model)
    return tf.reduce_sum(tf.matmul(tf.nn.softmax(scores), V), axis=1)


# --------------------------------------------------------------------------- Conformer pieces
@tf.keras.utils.register_keras_serializable(package="mfe")
class GLU(layers.Layer):
    def __init__(self, units, **kw):
        super().__init__(**kw); self.units = int(units)
        self.linear1 = layers.Dense(self.units); self.linear2 = layers.Dense(self.units)

    def call(self, x):
        return self.linear1(x) * tf.nn.sigmoid(self.linear2(x))

    def get_config(self):
        return {**super().get_config(), "units": self.units}


@tf.keras.utils.register_keras_serializable(package="mfe")
class RelPosMultiHeadAttention(layers.Layer):
    """Multi-head self-attention with a learned relative-position term: score_ij = (q_i k_j + q_i r_{i-j}) / sqrt(d_k).
    The relative-position table has 2 * max_len - 1 rows, so max_len must cover the padded input length."""
    def __init__(self, num_heads, d_model, d_q, d_k, d_v, max_len, dropout=0.1, **kw):
        super().__init__(**kw)
        self.num_heads, self.d_model, self.max_len, self.dropout_rate = num_heads, d_model, max_len, dropout
        self.d_q_full, self.d_k_full, self.d_v_full = d_q, d_k, d_v
        self.d_q, self.d_k, self.d_v = d_q // num_heads, d_k // num_heads, d_v // num_heads
        self.Wq = layers.Dense(d_q); self.Wk = layers.Dense(d_k); self.Wv = layers.Dense(d_v); self.dense = layers.Dense(d_model)
        self.dropout = layers.Dropout(dropout)
        self.rel_emb = layers.Embedding(input_dim=2 * max_len - 1, output_dim=self.d_k)

    def split_heads(self, x, batch, head_dim):
        return tf.transpose(tf.reshape(x, (batch, -1, self.num_heads, head_dim)), [0, 2, 1, 3])

    def call(self, x, mask=None, training=False):
        batch, seq_len = tf.shape(x)[0], tf.shape(x)[1]
        Q = self.split_heads(self.Wq(x), batch, self.d_q); K = self.split_heads(self.Wk(x), batch, self.d_k); V = self.split_heads(self.Wv(x), batch, self.d_v)
        scale = tf.math.sqrt(tf.cast(self.d_k, tf.float32))
        scores = tf.matmul(Q, K, transpose_b=True) / scale
        distances = tf.range(seq_len)[:, None] - tf.range(seq_len)[None, :] + (seq_len - 1)
        rel = self.rel_emb(distances)                                                  # (L, L, d_k)
        scores += tf.einsum("bhid,jid->bhij", Q, rel) / scale
        if mask is not None:
            scores += (1.0 - tf.cast(mask, tf.float32))[:, None, None, :] * -1e9
        w = self.dropout(tf.nn.softmax(scores, axis=-1), training=training)
        ctx = tf.transpose(tf.matmul(w, V), [0, 2, 1, 3])
        return self.dense(tf.reshape(ctx, (batch, -1, self.num_heads * self.d_v)))

    def get_config(self):
        return {**super().get_config(), "num_heads": self.num_heads, "d_model": self.d_model, "d_q": self.d_q_full, "d_k": self.d_k_full,
                "d_v": self.d_v_full, "max_len": self.max_len, "dropout": self.dropout_rate}


@tf.keras.utils.register_keras_serializable(package="mfe")
class ConvModule(layers.Layer):
    """Conformer convolution module with one depthwise kernel:
    LayerNorm -> pointwise Conv1D -> GLU -> depthwise Conv1D(k) -> BatchNorm -> swish -> pointwise Conv1D -> dropout."""
    def __init__(self, d_model, kernel_size=127, dropout=0.1, **kw):
        super().__init__(**kw); self.d_model, self.kernel_size, self.dropout_rate = d_model, kernel_size, dropout
        self.layernorm = layers.LayerNormalization(epsilon=1e-6)
        self.pointwise_conv1 = layers.Conv1D(d_model, 1, padding="same")
        self.glu = GLU(d_model)
        self.dwconv = layers.DepthwiseConv1D(kernel_size=kernel_size, padding="same")
        self.bn = layers.BatchNormalization()
        self.swish = layers.Activation("swish")
        self.pointwise_conv2 = layers.Conv1D(d_model, 1, padding="same")
        self.dropout = layers.Dropout(dropout)

    def call(self, x, training=False):
        out = self.glu(self.pointwise_conv1(self.layernorm(x)))
        out = self.swish(self.bn(self.dwconv(out), training=training))
        return self.dropout(self.pointwise_conv2(out), training=training)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "kernel_size": self.kernel_size, "dropout": self.dropout_rate}


@tf.keras.utils.register_keras_serializable(package="mfe")
class InceptionConvModule(layers.Layer):
    """Conformer convolution module with parallel depthwise kernels (Inception style):
    LayerNorm -> [pointwise Conv1D -> depthwise Conv1D(k) -> BatchNorm -> swish] for each k -> concat -> pointwise Conv1D -> dropout."""
    def __init__(self, d_model, kernels=(15, 31, 63, 127), dropout=0.1, **kw):
        super().__init__(**kw); self.d_model, self.kernels, self.dropout_rate = d_model, list(kernels), dropout
        self.layernorm = layers.LayerNormalization(epsilon=1e-6)
        self.pw = [layers.Conv1D(d_model, 1, padding="same") for _ in self.kernels]
        self.dw = [layers.DepthwiseConv1D(kernel_size=k, padding="same") for k in self.kernels]
        self.bn = [layers.BatchNormalization() for _ in self.kernels]
        self.swish = layers.Activation("swish")
        self.concat_pw = layers.Conv1D(d_model, 1, padding="same")
        self.dropout = layers.Dropout(dropout)

    def call(self, x, training=False):
        out = self.layernorm(x)
        branches = [self.swish(bn(dw(pw(out)), training=training)) for pw, dw, bn in zip(self.pw, self.dw, self.bn)]
        return self.dropout(self.concat_pw(tf.concat(branches, axis=-1)), training=training)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "kernels": self.kernels, "dropout": self.dropout_rate}


@tf.keras.utils.register_keras_serializable(package="mfe")
class ConformerBlock(layers.Layer):
    """x + 0.5 FFN1(x) -> x + MHSA(LN(x)) -> x + Conv(x) -> x + 0.5 FFN2(x) -> LN."""
    def __init__(self, d_model, num_heads, d_ff, max_len, kernels=(127,), dropout=0.1, **kw):
        super().__init__(**kw)
        self.d_model, self.num_heads, self.d_ff, self.max_len, self.kernels, self.dropout_rate = d_model, num_heads, d_ff, max_len, list(kernels), dropout
        def ffn():
            return tf.keras.Sequential([layers.LayerNormalization(epsilon=1e-6), layers.Dense(d_ff), layers.Activation("swish"),
                                        layers.Dropout(dropout), layers.Dense(d_model), layers.Dropout(dropout)])
        self.ffn1 = ffn(); self.ffn2 = ffn()
        self.mha = RelPosMultiHeadAttention(num_heads, d_model, d_q=2 * d_model, d_k=2 * d_model, d_v=d_model, max_len=max_len, dropout=dropout)
        self.dropout = layers.Dropout(dropout)
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm4 = layers.LayerNormalization(epsilon=1e-6)
        self.conv_module = ConvModule(d_model, self.kernels[0], dropout) if len(self.kernels) == 1 else InceptionConvModule(d_model, self.kernels, dropout)

    def call(self, x, mask=None, training=False):
        x = x + 0.5 * self.ffn1(x, training=training)
        x = x + self.dropout(self.mha(self.layernorm1(x), mask=mask, training=training), training=training)
        x = x + self.conv_module(x, training=training)
        x = x + 0.5 * self.ffn2(x, training=training)
        return self.layernorm4(x)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "num_heads": self.num_heads, "d_ff": self.d_ff, "max_len": self.max_len,
                "kernels": self.kernels, "dropout": self.dropout_rate}


# --------------------------------------------------------------------------- BiLSTM-Transformer pieces
@tf.keras.utils.register_keras_serializable(package="mfe")
class TransformerBlock(layers.Layer):
    """Post-norm Transformer encoder block applied twice with shared weights (as in the original BiLSTM-Transformer)."""
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kw):
        super().__init__(**kw); self.embed_dim, self.num_heads, self.ff_dim, self.rate = embed_dim, num_heads, ff_dim, rate
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6); self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate); self.dropout2 = layers.Dropout(rate)

    def _pass(self, x, training):
        out1 = self.layernorm1(x + self.dropout1(self.att(x, x), training=training))
        return self.layernorm2(out1 + self.dropout2(self.ffn(out1), training=training))

    def call(self, x, training=False):
        return self._pass(self._pass(x, training), training)

    def get_config(self):
        return {**super().get_config(), "embed_dim": self.embed_dim, "num_heads": self.num_heads, "ff_dim": self.ff_dim, "rate": self.rate}


# --------------------------------------------------------------------------- builders
ARCHITECTURES = {
    "conformer": dict(kernels=(127,)),
    "conformer_inception": dict(kernels=(15, 31, 63, 127)),
    "bilstm_transformer": dict(),
}


def build_conformer(seq_len=250, kernels=(127,), d_model=64, num_heads=8, d_ff=1024, n_blocks=3, dropout=0.1):
    inp = layers.Input(shape=(seq_len, 4), dtype="int32")
    idx = OneHotToIndex(name="to_index")(inp)
    x = layers.Embedding(N_TOKENS, d_model)(idx)
    for i in range(n_blocks):
        x = ConformerBlock(d_model, num_heads, d_ff, max_len=seq_len, kernels=kernels, dropout=dropout, name=f"conformer_block_{i}")(x)
    x = MaskedAttentionPooling(32, name="attention_pooling")([x, idx])
    x = layers.Dropout(0.2)(x); x = layers.Dense(32, activation="relu")(x); x = layers.Dropout(0.2)(x)
    return Model(inp, layers.Dense(1, dtype="float32")(x))


def build_bilstm_transformer(seq_len=250, hidden=64, num_heads=8, ff_dim=1024):
    inp = layers.Input(shape=(seq_len, 4))
    x = layers.Masking(0.0)(inp)
    x = layers.Bidirectional(layers.LSTM(hidden, return_sequences=True), name="bilstm")(x)
    x = TransformerBlock(2 * hidden, num_heads, ff_dim, name="transformer_block")(x)
    x = attention_pooling(x, hidden)
    x = layers.Dropout(0.2)(x); x = layers.Dense(32)(x); x = layers.LeakyReLU(alpha=0.1)(x); x = layers.Dropout(0.2)(x)
    return Model(inp, layers.Dense(1, dtype="float32")(x))


def build_model(arch, seq_len=250):
    if arch == "bilstm_transformer":
        return build_bilstm_transformer(seq_len)
    if arch in ARCHITECTURES:
        return build_conformer(seq_len, kernels=ARCHITECTURES[arch]["kernels"])
    raise ValueError(f"unknown architecture {arch!r}; choose from {list(ARCHITECTURES)}")


def input_dtype(arch):
    return tf.float32 if arch == "bilstm_transformer" else tf.int32


CUSTOM_OBJECTS = {c.__name__: c for c in [OneHotToIndex, MaskedAttentionPooling, GLU, RelPosMultiHeadAttention, ConvModule, InceptionConvModule, ConformerBlock, TransformerBlock]}


def load_model(path, compile=False):
    from .losses import custom_loss, r2, mre
    with tf.keras.utils.custom_object_scope({**CUSTOM_OBJECTS, "custom_loss": custom_loss, "r2": r2, "mre": mre}):
        return tf.keras.models.load_model(str(path), compile=compile)
