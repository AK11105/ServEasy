from typing import Any

from serveasy.domain.models.base import BaseModel
from serveasy.domain.processing.pre import BasePreprocessor
from serveasy.domain.processing.post import BasePostprocessor
from serveasy.domain.validation.base import BaseValidator, NoOpValidator
from serveasy.core.binary import decode_bytes, encode_bytes


class InferencePipeline:
    """
    Explicit Inference Pipeline:
        Preprocess → Validate → Model → Postprocess

    The validator runs on the preprocessed (model-ready) input so it can
    check shape, dtype, and value ranges in the model's native format.
    Validation is optional; omitting it defaults to NoOpValidator.
    """

    def __init__(
        self,
        preprocessor: BasePreprocessor,
        model: BaseModel,
        postprocessor: BasePostprocessor,
        validator: BaseValidator | None = None,
    ):
        self.preprocessor = preprocessor
        self.model = model
        self.postprocessor = postprocessor
        self.validator = validator or NoOpValidator()

    def run(self, raw_input: Any) -> Any:
        # {"_bytes": base64} in, bytes out as the same envelope (see serveasy.core.binary)
        raw_input = decode_bytes(raw_input)
        model_input = self.preprocessor.transform(raw_input)
        self.validator.validate(model_input)
        model_output = self.model.predict(model_input)
        return encode_bytes(self.postprocessor.transform(model_output))

    def run_batch(self, raw_inputs) -> list:
        """Default batch: sequential run. Override for optimised batching."""
        return [self.run(raw_input) for raw_input in raw_inputs]
