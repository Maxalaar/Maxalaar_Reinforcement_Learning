"""An error message, and a curve, when a gradient is not finite (NaN or infinite).

RLlib clips such a gradient, sets it to zero and trains on, with a warning that prints the whole parameter each time:
900 MB of log in a night, which nobody read (2026-12-25), while a part of the network no longer learned. Here the same
gradients are set to zero and the training goes on, but each update that has some says it in one error, with the names
of the parameters, and the result carries their number (learning/invalid_gradients in the monitoring; 0 is healthy).
"""

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

INVALID_GRADIENTS_KEY = "minibatches_with_invalid_gradients"


class InvalidGradientsReported:
    """For a TorchLearner, before it in the class's bases."""

    _update_reported: Any = None

    def postprocess_gradients_for_module(self, *, module_id, config, module_gradients_dict):
        given = [(parameter, gradient) for parameter, gradient in module_gradients_dict.items() if gradient is not None]
        # One exchange with the GPU for all of them.
        finite = torch.stack([torch.isfinite(gradient).all() for _, gradient in given]).tolist() if given else []
        invalid = [parameter for (parameter, _), is_finite in zip(given, finite) if not is_finite]
        self.metrics.log_value((module_id, INVALID_GRADIENTS_KEY), int(bool(invalid)), reduce="sum")
        if invalid:
            if self._update_reported != self._weights_seq_no:
                self._update_reported = self._weights_seq_no
                names = {id(value): name for name, value in self.module[module_id].unwrapped().named_parameters()}
                logger.error(
                    "INVALID GRADIENTS (NaN or infinite) at update %s, module %s: %d of its %d parameters, set to zero; "
                    "they do not learn from these minibatches (their number: %s in the results). Parameters: %s",
                    self._weights_seq_no,
                    module_id,
                    len(invalid),
                    len(given),
                    INVALID_GRADIENTS_KEY,
                    ", ".join(names.get(id(parameter), "?") for parameter in invalid),
                )
            for parameter in invalid:
                module_gradients_dict[parameter] = torch.nan_to_num(
                    module_gradients_dict[parameter], nan=0.0, posinf=0.0, neginf=0.0
                )
        return super().postprocess_gradients_for_module(
            module_id=module_id, config=config, module_gradients_dict=module_gradients_dict
        )
