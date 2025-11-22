# import numpy as np
# import tensorflow as tf
# from src.preprocessing import compute_derived_features

# model = tf.keras.models.load_model("models/saved_model/online_shoppers_emb")

# raw = {
#     "Administrative": 5,
#     "Administrative_Duration": 10.0,
#     "Informational": 0,
#     "Informational_Duration": 0.0,
#     "ProductRelated": 15,
#     "ProductRelated_Duration": 100.0,
#     "BounceRates": 0.02,
#     "ExitRates": 0.035,
#     "PageValues": 20.9,
#     "SpecialDay": 0.0,
#     "Browser": "Chrome",
#     "OperatingSystems": "2",
#     "Region": "3",
#     "TrafficType": "2",
#     "Month": "Nov",
#     "VisitorType": "Returning_Visitor",
#     "Weekend": "False",
# }

# # 计算派生特征
# tp, td, dpp = compute_derived_features(raw)

# # 与训练阶段 num_cols 顺序保持一致
# num_values = [
#     raw["Administrative"],
#     raw["Administrative_Duration"],
#     raw["Informational"],
#     raw["Informational_Duration"],
#     raw["ProductRelated"],
#     raw["ProductRelated_Duration"],
#     raw["BounceRates"],
#     raw["ExitRates"],
#     raw["PageValues"],
#     raw["SpecialDay"],
#     tp,     # TotalPages
#     td,     # TotalDuration
#     dpp,    # DurationPerPage
# ]

# inputs = {
#     "num_inputs": np.array([num_values], dtype=np.float32),

#     "Browser_inp":          np.array([[raw["Browser"]]], dtype=object),
#     "OperatingSystems_inp": np.array([[raw["OperatingSystems"]]], dtype=object),
#     "Region_inp":           np.array([[raw["Region"]]], dtype=object),
#     "TrafficType_inp":      np.array([[raw["TrafficType"]]], dtype=object),
#     "Month_inp":            np.array([[raw["Month"]]], dtype=object),
#     "VisitorType_inp":      np.array([[raw["VisitorType"]]], dtype=object),
#     "Weekend_inp":          np.array([[raw["Weekend"]]], dtype=object),
# }

# y_prob = model.predict(inputs)
# print("Prediction:", float(y_prob[0, 0]))
