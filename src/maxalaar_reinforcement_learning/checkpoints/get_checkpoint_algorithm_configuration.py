from pathlib import Path
import pickle


def get_checkpoint_algorithm_configuration(checkpoint_path: Path):
    """The algorithm configuration of a checkpoint, of its algorithm's own configuration class (PPO, APPO, DQN, the
    group critic's, ...)."""
    with open(checkpoint_path / 'class_and_ctor_args.pkl', 'rb') as file:
        ctor_info = pickle.load(file)
        algorithm_class = ctor_info['class']
        algorithm_configuration_dictionary = ctor_info['ctor_args_and_kwargs'][0][0]

    algorithm_configuration = algorithm_class.get_default_config().update_from_dict(algorithm_configuration_dictionary)
    algorithm_configuration.algo_class = algorithm_class

    return algorithm_configuration
