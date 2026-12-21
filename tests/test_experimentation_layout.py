from pathlib import Path

import pytest

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration


def test_the_default_layout_is_unchanged(tmp_path):
    configuration = ExperimentationConfiguration('cartpole')
    configuration.experimentation_storage_path = tmp_path / 'cartpole'
    assert configuration.reinforcement_learning_storage_path == tmp_path / 'cartpole' / 'reinforcement_learning'
    assert configuration.training_storage_path == tmp_path / 'cartpole' / 'reinforcement_learning' / 'base'
    assert configuration.videos_path == tmp_path / 'cartpole' / 'videos'
    assert configuration.video_episodes_storage_path == tmp_path / 'cartpole' / 'videos' / 'episodes'


def test_a_project_can_lay_out_its_experimentation_otherwise(tmp_path):
    """The folders follow experimentation_storage_path, even when it changes after them."""
    configuration = ExperimentationConfiguration('cartpole')
    configuration.reinforcement_learning_directory = Path('training')
    configuration.reinforcement_learning_configuration.training_name = ''
    configuration.video_episodes_directory = Path('.')
    configuration.experimentation_storage_path = tmp_path / 'cartpole'
    assert configuration.training_storage_path == tmp_path / 'cartpole' / 'training'
    assert configuration.video_episodes_storage_path == tmp_path / 'cartpole' / 'videos'


def test_assigning_an_absolute_path_places_the_folder_there(tmp_path):
    configuration = ExperimentationConfiguration('cartpole')
    configuration.reinforcement_learning_storage_path = tmp_path / 'elsewhere'
    assert configuration.reinforcement_learning_storage_path == tmp_path / 'elsewhere'


def test_the_training_version_path(tmp_path):
    configuration = ExperimentationConfiguration('cartpole')
    configuration.experimentation_storage_path = tmp_path
    with pytest.raises(FileNotFoundError):
        configuration.training_version_path()
    for version in (0, 2, 10):
        (configuration.training_storage_path / f'version_{version}').mkdir(parents=True)
    assert configuration.training_version_path().name == 'version_10'  # the last one
    configuration.training_version = 2
    assert configuration.training_version_path() == configuration.training_storage_path / 'version_2'
