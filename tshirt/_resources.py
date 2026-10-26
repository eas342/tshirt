"""
Locate package data files across Python / setuptools versions.

pkg_resources is deprecated and removed from recent setuptools, so it is only
used if it can be imported (legacy environments). Otherwise importlib.resources
is used.
"""
import os

try:
    import pkg_resources
except ImportError:
    pkg_resources = None


def resource_filename(package, resource):
    """Return the filesystem path of a data file inside a package"""
    if pkg_resources is not None:
        return pkg_resources.resource_filename(package, resource)
    try:
        from importlib.resources import files
    except ImportError:  # Python < 3.9 without pkg_resources
        import importlib
        pkg_dir = os.path.dirname(importlib.import_module(package).__file__)
        return os.path.join(pkg_dir, resource)
    return str(files(package).joinpath(resource))
