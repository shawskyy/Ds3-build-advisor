from ds3_build_advisor import config


def test_project_root_points_to_repository():
    # If the package layout changes, PROJECT_ROOT silently breaks;
    # pyproject.toml only exists at the real root.
    assert (config.PROJECT_ROOT / "pyproject.toml").is_file()


def test_data_dirs_are_inside_data_folder():
    for path in (config.RAW_DATA_DIR, config.INTERIM_DATA_DIR, config.PROCESSED_DATA_DIR):
        assert path.parent == config.DATA_DIR
