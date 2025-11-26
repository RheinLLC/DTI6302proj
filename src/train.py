# src/train.py
import os
import datetime

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    TensorBoard,
    EarlyStopping,
    ReduceLROnPlateau,
)

from src.preprocessing import prepare_data
from src.model import build_tabular_model


def main():
    # === 1. 通过自动化预处理管道获取数据 ===
    data = prepare_data()

    train_inputs = data["train_inputs"]
    val_inputs = data["val_inputs"]
    test_inputs = data["test_inputs"]

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    num_cols = data["num_cols"]
    cat_cols = data["cat_cols"]
    X_train_df = data["X_train_df"]
    class_weight = data["class_weight"]

    # 转成 Tensor（标签）
    y_train_tf = tf.convert_to_tensor(
        y_train, dtype=tf.float32
    )
    y_val_tf = tf.convert_to_tensor(
        y_val, dtype=tf.float32
    )

    # === 2. 构建模型 ===
    model = build_tabular_model(
        num_cols=num_cols,
        cat_cols=cat_cols,
        X_train_df=X_train_df,
    )
    model.summary()

    # === 3. 定义回调（TensorBoard, EarlyStopping, ReduceLROnPlateau） ===
    log_dir = os.path.join(
        "logs",
        "fit",
        "exp_online_shoppers_"
        + datetime.datetime.now().strftime(
            "%Y%m%d-%H%M%S"
        ),
    )
    os.makedirs(log_dir, exist_ok=True)

    tb_cb = TensorBoard(
        log_dir=log_dir,
        histogram_freq=1,
    )
    es_cb = EarlyStopping(
        monitor="val_AUC",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )
    rlr_cb = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1,
    )

    # === 4. 训练模型 ===
    history = model.fit(
        train_inputs,
        y_train_tf,
        epochs=30,
        batch_size=64,
        validation_data=(val_inputs, y_val_tf),
        callbacks=[tb_cb, es_cb, rlr_cb],
        class_weight=class_weight,
        verbose=1,
    )

    # === 5. 在测试集上评估 ===
    eval_results = model.evaluate(
        test_inputs, y_test, verbose=0
    )
    test_loss, test_acc, test_auc = eval_results
    print(
        f"[Test] Loss: {test_loss:.4f} | "
        f"Acc: {test_acc:.4f} | AUC: {test_auc:.4f}"
    )

    # === 6. 保存 SavedModel ===
    save_dir = os.path.join(
        "models",
        "saved_model",
        "online_shoppers_emb.keras",
    )
    os.makedirs(
        os.path.dirname(save_dir),
        exist_ok=True,
    )
    model.save(save_dir)
    print(f"SavedModel saved to: {save_dir}")


if __name__ == "__main__":
    main()