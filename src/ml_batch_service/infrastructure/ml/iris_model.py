import logging
from typing import override

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from ml_batch_service.domain.models import IrisFeatures
from ml_batch_service.domain.protocols import MLModel

logger = logging.getLogger(__name__)


class IrisClassifier(MLModel):
    """Class for iris ml model."""

    def __init__(self) -> None:
        """Load dataset for iris."""
        dataset = load_iris()
        self._model = LogisticRegression(max_iter=200, random_state=42)
        self._model.fit(dataset.data, dataset.target)
        self._target_names: list[str] = [str(name) for name in dataset.target_names]
        logger.info("Iris classifier trained on %d samples", len(dataset.data))

    @override
    def predict(self, items: list[IrisFeatures]) -> list[str]:
        """Predict the result for a job."""
        if not items:
            return []
        matrix = [
            [item.sepal_length, item.sepal_width, item.petal_length, item.petal_width]
            for item in items
        ]
        indices = self._model.predict(matrix)
        return [self._target_names[int(idx)] for idx in indices]
