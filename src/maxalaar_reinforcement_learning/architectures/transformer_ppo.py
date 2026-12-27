"""A PPO network for observations made of entities (tokens), in any number and without order: self-attention between
them, the decision read from the token of the agent itself."""

from typing import Any, Dict, List, Optional, Type

import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.catalog import Catalog
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.models.torch.torch_distributions import TorchDistribution
from ray.rllib.utils.annotations import override
from torch import TensorType, nn
from torch.utils.checkpoint import checkpoint

# Imported for its side effect: clamps `TorchDiagGaussian.from_logits` log-std (see dense_ppo.py).
import maxalaar_reinforcement_learning.architectures.dense_ppo  # noqa: F401
from maxalaar_reinforcement_learning.neural_network.create_dense_architecture import create_dense_architecture
from maxalaar_reinforcement_learning.training.is_env_runner_process import is_env_runner_process

MASK_SUFFIX = '_mask'
# Added to the attention scores of the empty slots: their weight is 0 after the softmax (e^-10000), and it fits in
# half precision.
EMPTY_SLOT_SCORE = -1e4
# compute_values: the most steps in one forward pass. Above the minibatches, which are not cut.
VALUES_CHUNK_SIZE = 4096

# Example `model_config` (these are the defaults, `decision_token_key` excepted, which has none):
# {
#     'decision_token_key': 'self',
#     'dimension_token': 64,
#     'token_projector_hidden_layers': [64],
#     'number_transformer_layers': 2,
#     'number_heads': 4,
#     'dimension_feedforward': 128,
#     'action_hidden_layers': [64],
#     'critic_hidden_layers': [64],
#     'activation_function_class': nn.GELU,
# }


class SelfAttention(nn.Module):
    """Multi-head self-attention, in elementary operations: nn.MultiheadAttention with a padding mask has no ncnn
    equivalent (masked_fill), an addition to the scores has."""

    def __init__(self, dimension_token: int, number_heads: int):
        super().__init__()
        self.number_heads = number_heads
        self.dimension_head = dimension_token // number_heads
        self.query = nn.Linear(dimension_token, dimension_token)
        self.key = nn.Linear(dimension_token, dimension_token)
        self.value = nn.Linear(dimension_token, dimension_token)
        self.output = nn.Linear(dimension_token, dimension_token)

    def _split_heads(self, tokens: TensorType) -> TensorType:
        # -1 for the number of tokens, here and below: the exported graph takes any number of entities.
        return tokens.reshape(tokens.shape[0], -1, self.number_heads, self.dimension_head).permute(0, 2, 1, 3)

    def forward(self, tokens: TensorType, mask_scores: TensorType) -> TensorType:
        batch_size, _, dimension_token = tokens.shape
        queries, keys, values = (
            self._split_heads(projection(tokens)) for projection in (self.query, self.key, self.value)
        )
        scores = torch.matmul(queries, keys.permute(0, 1, 3, 2)) * self.dimension_head**-0.5
        weights = torch.softmax(scores + mask_scores, dim=-1)
        attended = torch.matmul(weights, values).permute(0, 2, 1, 3)
        return self.output(attended.reshape(batch_size, -1, dimension_token))


class TransformerLayer(nn.Module):
    """Normalization before each block (pre-norm): the training is stable without a warm-up of the learning rate."""

    def __init__(self, dimension_token: int, number_heads: int, dimension_feedforward: int, activation_function_class):
        super().__init__()
        self.attention_normalization = nn.LayerNorm(dimension_token)
        self.attention = SelfAttention(dimension_token, number_heads)
        self.feedforward_normalization = nn.LayerNorm(dimension_token)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension_token, dimension_feedforward),
            activation_function_class(),
            nn.Linear(dimension_feedforward, dimension_token),
        )

    def forward(self, tokens: TensorType, mask_scores: TensorType) -> TensorType:
        tokens = tokens + self.attention(self.attention_normalization(tokens), mask_scores)
        return tokens + self.feedforward(self.feedforward_normalization(tokens))


class EntityEncoder(nn.Module):
    """The entities' features -> the token of the agent after it looked at the others."""

    def __init__(
        self,
        token_input_dimensions: Dict[str, int],
        group_keys: List[str],
        decision_token_key: str,
        dimension_token: int,
        token_projector_hidden_layers: List[int],
        number_transformer_layers: int,
        number_heads: int,
        dimension_feedforward: int,
        activation_function_class,
    ):
        super().__init__()
        self.group_keys = group_keys
        # The decision token first.
        self.token_keys = [decision_token_key] + [key for key in token_input_dimensions if key != decision_token_key]
        # One projector per kind of entity. Its last bias tells the kinds apart (a kind embedding).
        self.projectors = nn.ModuleDict()
        for key in self.token_keys:
            layers: List[nn.Module] = []
            dimension = token_input_dimensions[key]
            for hidden_dimension in token_projector_hidden_layers:
                layers += [nn.Linear(dimension, hidden_dimension), activation_function_class()]
                dimension = hidden_dimension
            layers.append(nn.Linear(dimension, dimension_token))
            self.projectors[key] = nn.Sequential(*layers)
        self.layers = nn.ModuleList(
            TransformerLayer(dimension_token, number_heads, dimension_feedforward, activation_function_class)
            for _ in range(number_transformer_layers)
        )
        self.normalization = nn.LayerNorm(dimension_token)

    def forward(self, observation: Dict[str, TensorType]) -> TensorType:
        tokens, masks = [], []
        for key in self.token_keys:
            features = observation[key].float()
            if key in self.group_keys:
                masks.append(observation[key + MASK_SUFFIX].float())
            else:
                features = features.unsqueeze(1)
                masks.append(torch.ones_like(features[:, :, 0]))
            tokens.append(self.projectors[key](features))
        tokens = torch.cat(tokens, dim=1)
        # The entities are a set: no positional encoding.
        mask_scores = ((1.0 - torch.cat(masks, dim=1)) * EMPTY_SLOT_SCORE).reshape(tokens.shape[0], 1, 1, -1)
        for layer in self.layers:
            tokens = layer(tokens, mask_scores)
        return self.normalization(tokens[:, 0])


class TransformerPPO(TorchRLModule, ValueFunctionAPI):
    """Expects a Dict observation space (flatten_observations = False) whose keys are either one token (1D Box) or a
    group of tokens of one kind (2D Box, slots x features) with its companion "<key>_mask" (MultiBinary: 1 for an
    entity, 0 for an empty slot). ``decision_token_key``: the token of the agent, from which the action is decided.

    The weights do not depend on the number of slots: a policy trained with few entities goes on with more (the same
    keys and features). The actor and the critic share nothing."""

    def variable_size_inputs(self) -> List[tuple[str, ...]]:
        """The keys of the observation whose first dimension can change from one call to the next (the ncnn export keeps
        it free), those that change together in the same tuple: each group of tokens and its mask."""
        _, group_keys = self._classify_observation_space()
        return [(key, key + MASK_SUFFIX) for key in group_keys]

    @override(TorchRLModule)
    def get_inference_action_dist_cls(self) -> Type[TorchDistribution]:
        # Ray's default only resolves `Discrete`/`Box` action spaces, its Catalog also composite ones (`Dict`/`Tuple`).
        return Catalog._get_dist_cls_from_action_space(action_space=self.action_space, framework='torch')

    @property
    def device(self) -> torch.device:
        """Where the weights are now (RLlib moves them after setup)."""
        return next(self.parameters()).device

    @override(TorchRLModule)
    def setup(self):
        activation_function_class = self.model_config.get('activation_function_class', nn.GELU)
        dimension_token = self.model_config.get('dimension_token', 64)
        number_heads = self.model_config.get('number_heads', 4)
        decision_token_key = self.model_config['decision_token_key']
        if dimension_token % number_heads != 0:
            raise ValueError(f'dimension_token ({dimension_token}) must be a multiple of number_heads ({number_heads})')

        token_input_dimensions, group_keys = self._classify_observation_space()
        if decision_token_key not in token_input_dimensions or decision_token_key in group_keys:
            raise ValueError(f'decision_token_key: no single token "{decision_token_key}" in {self.observation_space}')

        def create_encoder() -> EntityEncoder:
            return EntityEncoder(
                token_input_dimensions=token_input_dimensions,
                group_keys=group_keys,
                decision_token_key=decision_token_key,
                dimension_token=dimension_token,
                token_projector_hidden_layers=self.model_config.get('token_projector_hidden_layers', [64]),
                number_transformer_layers=self.model_config.get('number_transformer_layers', 2),
                number_heads=number_heads,
                dimension_feedforward=self.model_config.get('dimension_feedforward', 128),
                activation_function_class=activation_function_class,
            )

        self.actor_encoder = create_encoder()
        self.critic_encoder = create_encoder()
        self.actor_layers = create_dense_architecture(
            input_dimension=dimension_token,
            configuration_hidden_layers=self.model_config.get('action_hidden_layers', [64]),
            output_dimension=self.get_inference_action_dist_cls().required_input_dim(space=self.action_space),
            activation_function_class=activation_function_class,
        )
        self.critic_layers = create_dense_architecture(
            input_dimension=dimension_token,
            configuration_hidden_layers=self.model_config.get('critic_hidden_layers', [64]),
            output_dimension=1,
            activation_function_class=activation_function_class,
        )
        # The first policy is nearly the same whatever the observation (usual for PPO): it explores evenly.
        with torch.no_grad():
            [module for module in self.actor_layers.modules() if isinstance(module, nn.Linear)][-1].weight.mul_(0.01)

        if not is_env_runner_process():
            print(self)

    def _classify_observation_space(self) -> tuple[Dict[str, int], List[str]]:
        """The features' number of each key, and the keys that are groups."""
        token_input_dimensions: Dict[str, int] = {}
        group_keys: List[str] = []
        for key, space in self.observation_space.spaces.items():
            if key.endswith(MASK_SUFFIX):
                continue
            if len(space.shape) not in (1, 2):
                raise ValueError(f'Unsupported observation shape for key "{key}": {space.shape}')
            token_input_dimensions[key] = space.shape[-1]
            if len(space.shape) == 2:
                if key + MASK_SUFFIX not in self.observation_space.spaces:
                    raise ValueError(f'The group of tokens "{key}" has no "{key + MASK_SUFFIX}"')
                group_keys.append(key)
        return token_input_dimensions, group_keys

    def _observation(self, batch: Dict[str, Any]) -> Dict[str, TensorType]:
        return {key: value.to(self.device) for key, value in batch[Columns.OBS].items()}

    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        return {Columns.ACTION_DIST_INPUTS: self.actor_layers(self.actor_encoder(self._observation(batch)))}

    @override(ValueFunctionAPI)
    def compute_values(self, batch: Dict[str, Any], embeddings: Optional[Any] = None) -> TensorType:
        observation = self._observation(batch)
        batch_size = len(next(iter(observation.values())))
        if batch_size <= VALUES_CHUNK_SIZE:
            return self._values(observation)
        # RLlib asks for the values of the whole training batch at once (GeneralAdvantageEstimation), gradients on
        # though it uses none: 88 000 steps of 10 tokens did not fit in 6 GB. By chunks, whose activations are not kept
        # (computed again if a gradient is asked for).
        return torch.cat(
            [
                checkpoint(
                    self._values,
                    {key: value[start : start + VALUES_CHUNK_SIZE] for key, value in observation.items()},
                    use_reentrant=False,
                )
                for start in range(0, batch_size, VALUES_CHUNK_SIZE)
            ]
        )

    def _values(self, observation: Dict[str, TensorType]) -> TensorType:
        return self.critic_layers(self.critic_encoder(observation)).squeeze(-1)
