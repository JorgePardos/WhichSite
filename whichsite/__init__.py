"""WhichSite - a graded chemistry environment for language models.

Task: given an aromatic substrate with several halogen-bearing carbons and a
reaction partner, name the site that is substituted. Items come from granted US
patents through the Open Reaction Database; the answer comes from the published
atom mapping, so nothing is graded by another model.
"""

from .items import Item, Site, read_items, write_items  # noqa: F401

__version__ = "0.1.0"
__all__ = ["Item", "Site", "read_items", "write_items", "__version__"]
