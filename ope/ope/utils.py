class Color:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    NONE = ""

    @classmethod
    def from_str(cls, name: str) -> str:
        mapping = {
            "header": cls.HEADER,
            "blue": cls.BLUE,
            "cyan": cls.CYAN,
            "green": cls.GREEN,
            "yellow": cls.WARNING,
            "warning": cls.WARNING,
            "red": cls.FAIL,
            "fail": cls.FAIL,
            "endc": cls.ENDC,
            "bold": cls.BOLD,
            "underline": cls.UNDERLINE,
            "none": cls.NONE,
        }
        return mapping.get(name.lower(), cls.NONE)  # default to NONE if unknown

class Emoji:
    INFO = "💡"
    SUCCESS = "✅"
    WARNING = "⚠️"
    ERROR = "❌"
    NONE = ""

    @classmethod
    def from_str(cls, name: str) -> str:
        mapping = {
            "info": cls.INFO,
            "success": cls.SUCCESS,
            "warning": cls.WARNING,
            "error": cls.ERROR,
            "none": cls.NONE,
        }
        return mapping.get(name.lower(), cls.NONE)  # default to NONE if unknown


message_map = {
    "error": f"{Color.FAIL}❌ ERROR❌ {Color.ENDC}",
    "success": f"{Color.GREEN}✅ SUCCESS✅ {Color.ENDC}",
    "warning": f"{Color.WARNING}⚠️ WARNING⚠️ {Color.ENDC}",
    "info": f"{Color.CYAN}💡 INFO💡 {Color.ENDC}",
}


def mkcool(msg: str, color: str = "", emoji: str = "") -> str:

    if msg.lower() in message_map:
        return message_map[msg.lower()]
    
    if color == "" and emoji == "":
        return msg
    if color == "":
        return f"{Emoji.from_str(emoji)} {msg}"
    if emoji == "":
        return f"{Color.from_str(color)}{msg}{Color.ENDC}"
    return f"{Color.from_str(color)}{Emoji.from_str(emoji)} {msg}{Color.ENDC}"

# EXAMPLE
# mkcool("Hello, World!", color="green", emoji="success")

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    def __getattr__(self, name):
        value = self.get(name)
        if isinstance(value, dict) and not isinstance(value, dotdict):
            value = dotdict(value)   # wrap nested dicts
            self[name] = value       # cache the conversion
        return value
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

import numpy as np
from scipy.spatial.transform import Rotation


def R_to_quat(R: np.ndarray, scalar_first: bool = True) -> np.ndarray:
    """Convert rotation matrix to quaternion (order: [w,x,y,z])."""
    assert R.shape == (3, 3), "The input matrix must be a 3x3 rotation matrix."
    return Rotation.from_matrix(R).as_quat(scalar_first=scalar_first)

def quat_to_R(quaternion, scalar_first: bool = True) -> np.ndarray:
    """Convert quaternion to rotation matrix."""
    return np.array(Rotation.from_quat(np.array(quaternion), scalar_first=scalar_first).as_matrix())

def H_from_Rt(R: np.ndarray = np.ones((3, 3)), t: np.ndarray = np.zeros(3)) -> np.ndarray:
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = np.array(t).reshape(3)  # Ensure t is a column vector
    return H
