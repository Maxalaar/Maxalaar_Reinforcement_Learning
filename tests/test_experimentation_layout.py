from pathlib import Path

import pytest

from maxalaar_reinforcement_learning.configuration.experimentation_configuration import ExperimentationConfiguration


def layout(tmp_path: Path) -> ExperimentationConfiguration:
    configuration = ExperimentationConfiguration('cartpole')
    configuration.experimentation_storage_path = tmp_path
    return configuration


def test_a_version_holds_its_training_and_videos(tmp_path):
    configuration = layout(tmp_path)
    training = configuration.training_path(3)
    assert configuration.version_path(3) == tmp_path / 'base' / 'version_3'
    assert training == tmp_path / 'base' / 'version_3' / 'training'
    assert configuration.training_videos_path(training) == tmp_path / 'base' / 'version_3' / 'videos'


def test_the_next_version_follows_the_last_folder_version_n(tmp_path):
    configuration = layout(tmp_path)
    assert configuration.training_versions() == []
    assert configuration.next_training_version() == 0
    for name in ('version_0', 'version_4', 'version_x', 'datasets'):
        (tmp_path / 'base' / name).mkdir(parents=True)
    assert configuration.training_versions() == [0, 4]
    assert configuration.next_training_version() == 5


def test_the_training_version_path(tmp_path):
    configuration = layout(tmp_path)
    with pytest.raises(FileNotFoundError):
        configuration.training_version_path()
    for version in (0, 2, 10):
        (tmp_path / 'base' / f'version_{version}').mkdir(parents=True)
    assert configuration.training_version_path() == tmp_path / 'base' / 'version_10' / 'training'  # the last one
    configuration.training_version = 2
    assert configuration.training_version_path() == tmp_path / 'base' / 'version_2' / 'training'


def test_a_family_of_trainings_has_its_own_versions(tmp_path):
    configuration = layout(tmp_path)
    (tmp_path / 'base' / 'version_3').mkdir(parents=True)
    configuration.reinforcement_learning_configuration.training_name = 'long'
    assert configuration.next_training_version() == 0
    assert configuration.training_path(0) == tmp_path / 'long' / 'version_0' / 'training'


def test_the_folders_names_can_change(tmp_path):
    configuration = layout(tmp_path)
    configuration.training_directory = Path('reinforcement_learning')
    configuration.videos_directory = Path('episodes')
    training = configuration.training_path(0)
    assert training == tmp_path / 'base' / 'version_0' / 'reinforcement_learning'
    assert configuration.training_videos_path(training) == tmp_path / 'base' / 'version_0' / 'episodes'


def test_the_videos_of_a_training_of_the_older_layout_go_inside_it(tmp_path):
    """reinforcement_learning/base/version_N (before 2026-12-21): its videos in it."""
    training = tmp_path / 'reinforcement_learning' / 'base' / 'version_1'
    assert layout(tmp_path).training_videos_path(training) == training / 'videos'
