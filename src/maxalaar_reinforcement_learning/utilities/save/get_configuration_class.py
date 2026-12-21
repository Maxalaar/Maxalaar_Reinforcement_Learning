import importlib.util
import sys
from pathlib import Path


def get_configuration_class(configuration_file_path: str):
    configuration_file_path = Path(configuration_file_path).resolve()
    class_name = configuration_file_path.stem

    print('Configuration load : ' + str(configuration_file_path))

    # A configuration can import the files beside it (the settings shared by an application's configurations), as
    # the scripts run with their own folder, not the configuration's, at the front of the path.
    configuration_directory = str(configuration_file_path.parent)
    if configuration_directory not in sys.path:
        sys.path.insert(0, configuration_directory)

    spec = importlib.util.spec_from_file_location(class_name, configuration_file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    configuration_class = getattr(module, class_name)

    return configuration_class
