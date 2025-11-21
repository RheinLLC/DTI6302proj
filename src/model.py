# src/model.py
from typing import Dict, List

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers


def build_tabular_model(
    num_cols: List[str],
    cat_cols: List[str],
    X_train_df: pd.DataFrame,
) -> tf.keras.Model:
    """
    构建用于 online_shoppers_intention 的 Tabular 模型：
    - 数值特征：Normalization 层（基于训练集 adapt）
    - 类别特征：StringLookup + Embedding
    - 拼接后经过 MLP + Dropout
    """

    # === 1. 数值输入 + Normalization ===
    num_inp = layers.Input(
        shape=(len(num_cols),), name="num_inputs"
    )

    normalizer = layers.Normalization(
        axis=-1, name="num_normalizer"
    )
    # 只用训练集来 adapt，避免数据泄漏
    normalizer.adapt(
        X_train_df[num_cols].to_numpy(dtype=np.float32)
    )
    x_num = normalizer(num_inp)

    # === 2. 类别输入：StringLookup + Embedding ===
    cat_inputs: Dict[str, tf.keras.Input] = {}
    cat_embs: List[tf.Tensor] = []

    for col in cat_cols:
        inp = layers.Input(
            shape=(1,),
            dtype=tf.string,
            name=f"{col}_inp",
        )

        # 对该列构建 StringLookup，并基于训练集 adapt
        lookup = layers.StringLookup(
            output_mode="int",
            name=f"{col}_lookup",
        )
        lookup.adapt(
            X_train_df[col]
            .astype("string")
            .fillna("NA")
            .to_numpy()
        )
        vocab_size = lookup.vocabulary_size()

        # 简单的 Embedding 维度规则
        emb_dim = min(16, max(2, vocab_size // 2))

        idx = lookup(inp)
        emb = layers.Embedding(
            vocab_size,
            emb_dim,
            name=f"{col}_emb",
        )(idx)
        # (batch, 1, emb_dim) -> (batch, emb_dim)
        emb = layers.Reshape(
            (emb_dim,),
            name=f"{col}_flat",
        )(emb)

        cat_inputs[col] = inp
        cat_embs.append(emb)

    # === 3. 拼接所有特征 ===
    x = layers.Concatenate(name="concat_all")(
        [x_num] + cat_embs
    )
    x = layers.BatchNormalization(name="bn_concat")(x)

    # === 4. MLP Head ===
    x = layers.Dense(
        128, activation="relu", name="dense_1"
    )(x)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    x = layers.Dense(
        64, activation="relu", name="dense_2"
    )(x)
    out = layers.Dense(
        1,
        activation="sigmoid",
        name="output",
    )(x)

    # === 5. 构建模型对象并 compile ===
    model = tf.keras.Model(
        inputs=[num_inp] + list(cat_inputs.values()),
        outputs=out,
        name="online_shoppers_tabular",
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(
                name="AUC"
            ),
        ],
    )

    return model