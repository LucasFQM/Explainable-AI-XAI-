
from turtle import lt

import shap
import numpy as np
import matplotlib.pyplot as plt


class SHAP:
    """
    Generate and visualize explanations using SHAP.
    """

    def __init__(
        self,
        predict_fn,
        X_train,
        X_test,
        random_state=42,
        feature_names=None
    ):
        """
        Initialize the SHAP explainer.

        Parameters
        ----------
        predict_fn : callable
            Function that receives a data matrix and returns
            model predictions or class probabilities.
        X_train : array-like
            Training feature matrix used as background data.
        X_test : array-like
            Test feature matrix containing the instances to explain.
        random_state : int, default=42
            Random seed used for reproducibility.
        feature_names : list, optional
            Names of the input features.
        """

        self.predict_fn = predict_fn
        self.X_train = self._to_numpy(X_train)
        self.X_test = self._to_numpy(X_test)
        self.random_state = random_state
        self.feature_names = feature_names

        self.explainer = shap.KernelExplainer(
            self.predict_fn,
            self.X_train
        )

    @staticmethod
    def _to_numpy(data):
        """
        Convert input data into a NumPy array.
        """

        if hasattr(data, "detach"):
            return data.detach().cpu().numpy()

        return np.asarray(data)

    def explain(
        self,
        instance_index=None,
        num_samples=5000,
        class_index=1
    ):
        """
        Generate SHAP explanations for test instances.

        Parameters
        ----------
        instance_index : int, optional
            Index of the test instance to explain.
            If None, all test instances are explained.
        num_samples : int, default=5000
            Number of samples used to estimate SHAP values.
        class_index : int, default=1
            Index of the class to explain.

        Returns
        -------
        shap.Explanation
            SHAP explanation containing feature contributions.
        """

        if instance_index is None:
            instances = self.X_test
        else:
            instances = self.X_test[
                instance_index:instance_index + 1
            ]

        shap_values = self.explainer.shap_values(
            instances,
            nsamples=num_samples
        )

        if isinstance(shap_values, list):
            shap_values = shap_values[class_index]
            expected_value = self.explainer.expected_value[class_index]

        else:
            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, class_index]
                expected_value = self.explainer.expected_value[class_index]
            else:
                expected_value = self.explainer.expected_value

        if instance_index is not None:
            shap_values = shap_values[0]
            instances = instances[0]

        explanation = shap.Explanation(
            values=shap_values,
            base_values=expected_value,
            data=instances,
            feature_names=self.feature_names
        )

        return explanation



    def plot(
        self,
        explanation,
        plot_type="waterfall"
    ):
        """
        Visualize a SHAP explanation.
        """

        if plot_type == "waterfall":
            shap.plots.waterfall(
                explanation,
                show=False
            )

        elif plot_type == "bar":
            shap.plots.bar(
                explanation,
                show=False
            )

        elif plot_type == "force":
            shap.force_plot(
                explanation.base_values,
                explanation.values,
                explanation.data,
                feature_names=self.feature_names,
                matplotlib=True,
                show=False
            )

        elif plot_type == "summary":
            shap.summary_plot(
                np.atleast_2d(explanation.values),
                np.atleast_2d(explanation.data),
                feature_names=self.feature_names,
                show=False
            )

        else:
            raise ValueError(
                "plot_type must be 'waterfall', 'bar', 'force' or 'summary'."
            )

        plt.tight_layout()
        plt.show()
