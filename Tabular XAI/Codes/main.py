
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torch import nn

from data import Data
from model import NeuralNetwork
from training import Trainer
from plots import LossPlotter
from XAI.PFI import PermutationFeatureImportance
from XAI.Others.DCI import DropColumnImportance
from XAI.LIME import LIME
from XAI.SHAP import SHAP
from XAI.DICE import DICE


# ------------------ Reproducibility --------------------------------

seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

torch.use_deterministic_algorithms(True)


# ------------------ Load Dataset -----------------------------------

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
feature_names = X.columns.tolist()

# ------------------ Split Dataset ----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=seed,
    stratify=y
)


# ------------------ Standardize Features --------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ------------------ DataLoader -------------------------------------

batch_size = 32

train_data = Data(X_train, y_train)
test_data = Data(X_test, y_test)

generator = torch.Generator()
generator.manual_seed(seed)

train_dataloader = DataLoader(
    dataset=train_data,
    batch_size=batch_size,
    shuffle=True,
    generator=generator
)


# ------------------ Define Model -----------------------------------

input_dim = X_train.shape[1]
hidden_dim = 10
output_dim = 1

model = NeuralNetwork(input_dim, hidden_dim, output_dim)


# ------------------ Loss Function and Optimizer -------------------

learning_rate = 0.01
epochs = 20

loss_fn = nn.BCEWithLogitsLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=learning_rate
)


# ------------------ Train Model ------------------------------------

trainer = Trainer(
    model=model,
    train_dataloader=train_dataloader,
    loss_fn=loss_fn,
    optimizer=optimizer
)

loss_values = trainer.train(num_epochs=epochs)


# ------------------ Plot Training Loss -----------------------------

#loss_plotter = LossPlotter(loss_values)
#loss_plotter.plot_loss()


# ------------------ Prediction Function ----------------------------

def predict_fn(X):
    """
    Generate class probabilities for the input samples.

    Parameters
    ----------
    X : array-like
        Input feature matrix.

    Returns
    -------
    numpy.ndarray
        Predicted class probabilities, with one column per class.
        The first column corresponds to class 0 and the second
        column corresponds to class 1.
    """

    model.eval()

    X = torch.tensor(X, dtype=torch.float32)

    with torch.no_grad():

        outputs = model(X)

        probabilities = torch.sigmoid(outputs)

    probabilities = probabilities.numpy()

    return np.concatenate(
        [1 - probabilities, probabilities],
        axis=1
    )


# ------------------ Permutation Feature Importance (PFI) -----------

#pfi = PermutationFeatureImportance(
#    model=model,
#    X_test=test_data.X,
#    y_test=test_data.y,
#    feature_names=feature_names,
#    n_repeats=30,
#    random_state=seed
#)

#aseline_accuracy, importances = pfi.calculate_importance()

#print(f"Baseline Accuracy: {baseline_accuracy:.4f}")

# Plot Feature Importance
#pfi.plot_importance(importances)


# ------------------ End of PFI -------------------------------------


# ------------------ Drop Column Importance (DCI) ----------------------


#dci = DropColumnImportance(
#    X_train=X_train,
#    y_train=y_train,
#    X_test=X_test,
#    y_test=y_test,
#    feature_names=feature_names,
#    hidden_dim=hidden_dim,
#    learning_rate=learning_rate,
#    epochs=epochs,
#    batch_size=batch_size,
#    random_state=42
#)

#baseline_accuracy_dci, dci_importances = dci.calculate_importance()

#print(f"\nDCI Baseline Accuracy: {baseline_accuracy_dci:.4f}")

#dci.plot_importance(dci_importances)

# ------------------ End of DCI -------------------------------------

# ------------------ LIME (Local Interpretable Model-agnostic Explanations) ----------------------

# Malignant = 0, Benign = 1

# lime = LIME(
#    X_train=X_train,
#    X_test=X_test,
#    feature_names=feature_names,
#    classes=["Malignant", "Benign"],
#    mode="classification",
#    discretize_continuous=True,
#    random_state=seed
# )

# instance_index = 1

# explanation = lime.explain(
#    predict_fn=predict_fn,
#    instance_index=instance_index,
#    num_features=20,
#    num_samples=5000
# )

# fig = lime.plot(
#    explanation,
#    label=1
# )

# plt.show()

# plt.close(fig)

# ------------------ End of LIME -------------------------------------



# ------------------ SHAP (SHapley Additive exPlanations) ----------------------

# shap = SHAP(
#     predict_fn=predict_fn,
#     X_train=X_train,
#     X_test=X_test,
#     random_state=seed,
#     feature_names=feature_names
# )

# shap_local = shap.explain(
#     instance_index=0,
#     num_samples=5000,
#     class_index=1
# )

# shap.plot(shap_local, plot_type="waterfall")


# shap_global = shap.explain(
#     num_samples=5000,
#     class_index=1
# )

# shap.plot(shap_global, plot_type="summary")

# -------------------------- End of SHAP -------------------------------------

# ------------------ DiCE (Diverse Counterfactual Explanations) ----------------------

dice = DICE(
    model=model,
    X_train=X_train,
    y_train=y_train,
    feature_names=feature_names,
    random_state=seed
)

instance_index = 0

explanation = dice.explain(
    X_test=X_test,
    instance_index=instance_index,
    total_CFs=4
)

cf = explanation.cf_examples_list[0]

original = cf.test_instance_df.drop(columns="target").iloc[0]
original_class = int(cf.test_instance_df["target"].iloc[0])
cfs = cf.final_cfs_df

print(f"Instância {instance_index} | classe original: {original_class}")
print(f"Contrafactuais gerados: {len(cfs)}\n")

for i, row in cfs.iterrows():
    values = row.drop("target")
    changed = values[~np.isclose(values.values.astype(float), original.values.astype(float))]

    print(f"Contrafactual {i} | classe {original_class} -> {int(row['target'])}")
    for feat, new_val in changed.items():
        print(f"  {feat}: {original[feat]:.3f} -> {new_val:.3f} (delta {new_val - original[feat]:+.3f})")
    print()

# -------------------------- End of DiCE -------------------------------------