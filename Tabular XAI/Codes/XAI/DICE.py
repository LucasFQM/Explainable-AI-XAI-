import numpy as np
import pandas as pd
import dice_ml
import torch


class _BinaryProbWrapper(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x = x.float()  
        p = torch.sigmoid(self.model(x)).reshape(-1, 1)  
        return torch.cat([1 - p, p], dim=1)           


class DICE:

    def __init__(
        self,
        model,
        X_train,
        y_train,
        feature_names,
        random_state=42
    ):
        """
        Initialize the DiCE explainer.

        Parameters
        ----------
        model : torch.nn.Module
            Trained PyTorch model.
        X_train : array-like
            Training feature matrix.
        y_train : array-like
            Training target labels.
        feature_names : list of str
            Names of the input features.
        random_state : int, default=42
            Random seed used for reproducibility.
        """

        self.model = model
        self.X_train = self._to_numpy(X_train).astype(np.float64)
        self.y_train = self._to_numpy(y_train).reshape(-1).astype(int)
        self.feature_names = feature_names
        self.random_state = random_state

        data = pd.DataFrame(
            self.X_train,
            columns=self.feature_names
        )

        data["target"] = self.y_train

        self.data = dice_ml.Data(
            dataframe=data,
            continuous_features=self.feature_names,
            outcome_name="target"
        )

        self.model.eval()

        self.dice_model = dice_ml.Model(
            model=_BinaryProbWrapper(self.model),
            backend="PYT",
            model_type="classifier"
        )

        self.explainer = dice_ml.Dice(
            self.data,
            self.dice_model,
            method="genetic"
        )

    @staticmethod
    def _to_numpy(X):

        if hasattr(X, "to_numpy"):
            return X.to_numpy()

        if torch.is_tensor(X):
            return X.detach().cpu().numpy()

        return np.asarray(X)

    def explain(
        self,
        X_test,
        instance_index,
        total_CFs=4,
        desired_class="opposite"
    ):
        """
        Generate counterfactual explanations.

        Parameters
        ----------
        X_test : array-like
            Test feature matrix.
        instance_index : int
            Index of the instance to explain.
        total_CFs : int, default=4
            Number of counterfactual explanations.
        desired_class : str, default="opposite"
            Desired target class.

        Returns
        -------
        CounterfactualExplanations
            Generated counterfactual explanations.
        """

        X_test = self._to_numpy(X_test).astype(np.float64)

        query_instance = pd.DataFrame(
            [X_test[instance_index]],
            columns=self.feature_names
        )

        explanation = self.explainer.generate_counterfactuals(
            query_instance,
            total_CFs=total_CFs,
            desired_class=desired_class
        )

        return explanation