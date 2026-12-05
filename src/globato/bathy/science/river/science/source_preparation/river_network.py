"""Domain outcomes and the prepared NHD reach-support field."""

NHD_AREA_SUPPORTED_COLUMN = "nhdarea_supported"


class RiverProviderNotApplicableError(RuntimeError):
    """Evidence-based absence of a usable river domain, not an execution failure."""

    def __init__(self, reason_code: str, detail: str):
        self.reason_code = str(reason_code)
        self.detail = str(detail)
        super().__init__(f"{self.reason_code}:{self.detail}")
