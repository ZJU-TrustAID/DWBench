from .watermarks import *
from .models import *
from .pipeline import *
from .evaders import *
from .utils import *


from importlib import import_module as _import_module

watermarks = _import_module(".watermarks", __name__)
models = _import_module(".models", __name__)
pipeline = _import_module(".pipeline", __name__)
evaders = _import_module(".evaders", __name__)
utils = _import_module(".utils", __name__)

__version__ = "1.0.0"

del _import_module
