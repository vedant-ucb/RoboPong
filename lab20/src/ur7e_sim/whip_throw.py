"""Sim-side import of the swing the robot package owns."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ur7e_throw'))

from ur7e_throw.whip import WhipThrow, load_whip  # noqa: E402

__all__ = ['WhipThrow', 'load_whip']
