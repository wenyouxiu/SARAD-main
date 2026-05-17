from __future__ import annotations

from src.models.components.sar76_bg_value import SAR76BGValue


class SAR76BGValueGate(SAR76BGValue):
    """Dualstruct + value branch; score gating is handled in the LightningModule."""

    pass
