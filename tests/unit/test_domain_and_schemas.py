from collections.abc import Callable

import pytest
from pydantic import ValidationError

from ml_batch_service.api.schemas import CreateJobRequest, IrisItemSchema
from ml_batch_service.domain.models import IrisFeatures


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("sepal_length", 0.0),
        ("sepal_length", -1.2),
        ("sepal_width", 0.0),
        ("petal_length", -0.1),
        ("petal_width", 0.0),
    ],
)
def test_iris_features_rejects_non_positive_values(
    field: str,
    bad_value: float,
) -> None:
    kwargs = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    kwargs[field] = bad_value

    with pytest.raises(ValueError, match=field):
        IrisFeatures(**kwargs)


@pytest.mark.parametrize("batch_size", [1, 1000])
def test_create_job_request_accepts_boundary_sizes(
    batch_size: int,
    iris_payload_factory: Callable[[int], dict[str, list[dict[str, float]]]],
) -> None:
    payload = iris_payload_factory(batch_size)
    request = CreateJobRequest.model_validate(payload)
    assert len(request.items) == batch_size


@pytest.mark.parametrize("batch_size", [0, 1001])
def test_create_job_request_rejects_out_of_range_sizes(
    batch_size: int,
    iris_payload_factory: Callable[[int], dict[str, list[dict[str, float]]]],
) -> None:
    payload = iris_payload_factory(batch_size)
    with pytest.raises(ValidationError):
        CreateJobRequest.model_validate(payload)


def test_iris_item_schema_to_domain() -> None:
    schema = IrisItemSchema(
        sepal_length=6.0,
        sepal_width=2.9,
        petal_length=4.5,
        petal_width=1.5,
    )
    domain_item = schema.to_domain()
    assert domain_item == IrisFeatures(6.0, 2.9, 4.5, 1.5)
