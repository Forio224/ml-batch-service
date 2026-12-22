from ml_batch_service.domain.models import IrisFeatures
from ml_batch_service.infrastructure.ml.iris_model import IrisClassifier


def test_iris_classifier_predicts_expected_classes_and_preserves_order() -> None:
    classifier = IrisClassifier()
    items = [
        IrisFeatures(5.1, 3.5, 1.4, 0.2),  # setosa
        IrisFeatures(6.0, 2.9, 4.5, 1.5),  # versicolor
        IrisFeatures(6.9, 3.1, 5.4, 2.1),  # virginica
        IrisFeatures(4.9, 3.0, 1.4, 0.2),  # setosa
    ]

    predictions = classifier.predict(items)

    assert predictions == ["setosa", "versicolor", "virginica", "setosa"]


def test_iris_classifier_empty_input_returns_empty_list() -> None:
    classifier = IrisClassifier()
    assert classifier.predict([]) == []
