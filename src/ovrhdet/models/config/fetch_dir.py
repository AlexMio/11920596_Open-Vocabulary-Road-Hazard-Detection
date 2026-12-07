from importlib.resources import as_file, files


def fetch_dir(rel_path):
    local_dir = files(__package__).joinpath(rel_path)
    return as_file(local_dir)
