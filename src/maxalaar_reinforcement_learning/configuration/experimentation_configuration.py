from pathlib import Path
from typing import Optional

import yaml

from maxalaar_reinforcement_learning.configuration.display_episodes_configuration import DisplayEpisodesConfiguration
from maxalaar_reinforcement_learning.configuration.reinforcement_learning_configuration import ReinforcementLearningConfiguration
from maxalaar_reinforcement_learning.configuration.video_episodes_generation_configuration import VideoEpisodesGenerationConfiguration
from maxalaar_reinforcement_learning.utilities.machine import experiments_path


class ExperimentationConfiguration:
    """One experiment: an environment, how to train on it, and how to look at the trained agent.

    Projects that do more with the trained agents (analysis, datasets...) can subclass it and add their own
    fields; this package only reads the ones below.
    """

    def __init__(self, experimentation_name: str, environment_name: str = 'CartPole', environment_configuration=None):
        if environment_configuration is None:
            environment_configuration = {}

        self.wandb_api_key_file_path: Path = Path('./secrets/wandb_api_key.txt')

        self.experimentation_name: str = experimentation_name
        # experiments/<machine>/<experimentation>: the machines' experiments side by side (utilities/machine.py).
        self.experimentation_storage_path: Path = experiments_path() / self.experimentation_name
        # The layout of the experimentation: its folders, relative to experimentation_storage_path (an absolute path
        # places one elsewhere). By default, the version inside the training's folder:
        #     reinforcement_learning/<training_name>/version_N/     the trainings
        #     videos/episodes/<training_name>/version_N/            their videos (scripts/record_videos.py)
        # with versions_at_root, the version at the root, holding everything made from its training:
        #     version_N/reinforcement_learning/<training_name>/
        #     version_N/videos/episodes/<training_name>/
        # A project can lay it out otherwise by changing them (and training_name, '' for no folder).
        self.reinforcement_learning_directory: Path = Path('reinforcement_learning')
        self.videos_directory: Path = Path('videos')
        self.video_episodes_directory: Path = Path('episodes')  # relative to videos_directory
        self.versions_at_root: bool = False
        # The training the scripts that look at a trained agent use (record_videos, display_episodes,
        # continue_training) when they are given no path: its version number; None: the last version.
        self.training_version: Optional[int] = None

        self.environment_name: str = environment_name
        self.environment_configuration: dict = environment_configuration

        self.ray_local_mode: bool = False
        # mkdir -p /mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/tmp/ray
        # ln -s /mnt/873a422e-1bf1-4c0b-b123-e47e6872b379/tmp/ray ~/ray_my_link
        self.ray_temporary_directory: Optional[Path | str] = None
        self.ray_bind_to_localhost: bool = True
        # Size of Ray's object store (bytes, in /dev/shm); None: Ray's default, 30 % of the RAM. It grows up to it.
        self.ray_object_store_memory: Optional[int] = None
        # Fraction of the machine's memory (the desktop included) beyond which Ray's memory monitor kills a worker
        # (RAY_memory_usage_threshold); None: Ray's default, 0.95. A killed environment runner is restarted by RLlib
        # (fresh environments); a killed trial is resumed from its last checkpoint by maximum_trial_failures.
        self.ray_memory_usage_threshold: Optional[float] = None
        self.ray_health_check_period_ms: int = 5000
        self.ray_health_check_failure_threshold: int = 60
        self.ray_environment_variables: dict = {
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'MALLOC_ARENA_MAX': '1',
        }

        # Reinforcement Learning
        self.reinforcement_learning_configuration: Optional[ReinforcementLearningConfiguration] = ReinforcementLearningConfiguration()

        # Video Episodes
        self.video_episodes_generation_configuration: Optional[VideoEpisodesGenerationConfiguration] = VideoEpisodesGenerationConfiguration()

        # Display Episodes
        self.display_episodes_configuration: Optional[DisplayEpisodesConfiguration] = DisplayEpisodesConfiguration()

    # The paths of the layout, from experimentation_storage_path (assigning one sets its folder).
    @property
    def reinforcement_learning_storage_path(self) -> Path:
        return self.experimentation_storage_path / self.reinforcement_learning_directory

    @reinforcement_learning_storage_path.setter
    def reinforcement_learning_storage_path(self, path: Path) -> None:
        self.reinforcement_learning_directory = Path(path)

    @property
    def videos_path(self) -> Path:
        return self.experimentation_storage_path / self.videos_directory

    @videos_path.setter
    def videos_path(self, path: Path) -> None:
        self.videos_directory = Path(path)

    @property
    def video_episodes_storage_path(self) -> Path:
        return self.videos_path / self.video_episodes_directory

    @video_episodes_storage_path.setter
    def video_episodes_storage_path(self, path: Path) -> None:
        self.video_episodes_directory = Path(path)

    @property
    def training_storage_path(self) -> Path:
        """The folder of the versions of the configuration's training (the default layout)."""
        return self.reinforcement_learning_storage_path / self.reinforcement_learning_configuration.training_name

    # The versions of the training.
    def version_path(self, version: int) -> Path:
        """The folder version_N: at the root with versions_at_root, else in the training's folder."""
        folder = self.experimentation_storage_path if self.versions_at_root else self.training_storage_path
        return folder / f'version_{version}'

    def training_versions(self) -> list[int]:
        """The numbers of the existing versions, in order."""
        folder = self.version_path(0).parent
        if not folder.is_dir():
            return []
        return sorted(
            int(path.name.removeprefix('version_')) for path in folder.glob('version_*')
            if path.is_dir() and path.name.removeprefix('version_').isdigit()
        )

    def next_training_version(self) -> int:
        versions = self.training_versions()
        return versions[-1] + 1 if versions else 0

    def training_path(self, version: int) -> Path:
        """The training of a version (Tune's experiment folder)."""
        if self.versions_at_root:
            return (
                self.version_path(version) / self.reinforcement_learning_directory
                / self.reinforcement_learning_configuration.training_name
            )
        return self.version_path(version)

    def training_version_path(self) -> Path:
        """The training of version training_version (the last one when None)."""
        if self.training_version is not None:
            return self.training_path(self.training_version)
        versions = self.training_versions()
        if not versions:
            raise FileNotFoundError(f'No training in {self.version_path(0).parent}: train first.')
        return self.training_path(versions[-1])

    def training_videos_path(self, training_path: Path) -> Path:
        """Where the videos of a training go (scripts/record_videos.py)."""
        training_path = Path(training_path).resolve()
        if self.versions_at_root:
            version = training_path.relative_to(self.experimentation_storage_path.resolve()).parts[0]
            return (
                self.experimentation_storage_path / version / self.videos_directory / self.video_episodes_directory
                / self.reinforcement_learning_configuration.training_name
            )
        return self.video_episodes_storage_path / training_path.relative_to(self.reinforcement_learning_storage_path.resolve())

    def environment_to_yaml_file(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        file_path = directory / 'environment_configuration.yaml'
        environment_dictionary = {
            'environment_name': self.environment_name,
            'environment_configuration': self.environment_configuration,
        }
        with open(file_path, 'w') as file:
            yaml.dump(environment_dictionary, file, default_flow_style=False, allow_unicode=True)
