import os
import shutil
import contextlib

def _require_env(name: str) -> str:
    """Return the environment variable `name`, or raise if it is missing or empty (see env.sh)."""
    value = os.environ.get(name)
    if not value:
        raise EnvironmentError(f"{name} is not set: run through pixi or source env.sh")
    return value


# ROOT OF THE REPOSITORY
ROOT_DIR = _require_env("POSE_ESTIMATION_PATH")
POSE_ESTIMATION_DIR = ROOT_DIR

# CONFIGURATION
SETUP_NAME = _require_env("SETUP_NAME")
DEFAULT_CONFIG_DIR = os.path.join(ROOT_DIR, "config", "Default")
CONFIG_DIR = os.path.join(ROOT_DIR, "config", SETUP_NAME)

if not os.path.exists(CONFIG_DIR):
    print(f"The configuration directory for setup: {SETUP_NAME} "
          f"does not exist. Creating a copy from default!")
    try: shutil.copytree(DEFAULT_CONFIG_DIR, CONFIG_DIR)
    except FileExistsError: print("Copying default config folder failed.")

# ASSETS (object models, grasp archives, example images)
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")
CAD_DIR = _require_env("CAD_DIR")
QD_ARCHIVE_DIR = os.path.join(ASSETS_DIR, "qd_archives")
RGBD_DIR = os.path.join(ASSETS_DIR, "rgbd")

# MODULES
SAM6D_DIR = _require_env("SAM6D_DIR")
OPE_DIR = _require_env("OPE_DIR")


@contextlib.contextmanager
def fake_cwd(x):
    d = os.getcwd()
    os.chdir(x)
    try:
        yield
    finally:
        os.chdir(d)
